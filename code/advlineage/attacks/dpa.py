"""Lineage drift prior for the Drift-Prior Attack (FEASIBILITY section 3.2).

The prior is estimated from the known descendants of the source, never from the descendant under evaluation
(leave-one-descendant-out):

  siblings   low-rank compressions of the known descendants' real drifts            (drift/svd.py)
  simulated  gradient-shaped simulated drifts, rescaled group by group to the
             median drift norm of the known descendants                             (drift/finetune.py --simulate)
  bounds     trust region of the worst-case branch: kappa x median group norm
  subspace   A factors (orthonormal rows) spanning the worst-case branch
"""
from __future__ import annotations

import csv
import json
import os
import statistics

import torch

from .. import config
from ..drift import keys
from ..models.adapters import AdapterHost, Delta


def group_map(host: AdapterHost, n_llm: int, n_vis: int) -> dict[str, str]:
    return {k: keys.group(k, n_llm, n_vis) for k in host.mods}


def model_depth(host: AdapterHost) -> tuple[int, int]:
    n_llm = n_vis = 0
    for k in host.mods:
        li = keys.layer_index(k)
        if li is None:
            continue
        if keys.component(k) == "llm":
            n_llm = max(n_llm, li + 1)
        elif keys.component(k) == "vision":
            n_vis = max(n_vis, li + 1)
    return n_llm, n_vis


def _results_file(name: str) -> str:
    for d in (os.path.join(config.ROOT, "results", "raw"), os.path.join(config.ROOT, "results", "raw_a100"),
              os.path.join(config.ROOT, "results", "raw_t4")):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"{name}: run `python -m advlineage.drift.profile` first")


def controlled_file(base_key: str, name: str) -> str | None:
    p = os.path.join(config.ROOT, "ckpt", "controlled", base_key, name + ".safetensors")
    return p if os.path.isfile(p) else None


def drift_group_norms(base_key: str, desc_key: str, gmap: dict[str, str]) -> dict[str, float]:
    """Frobenius norm of the real drift per group, restricted to the layers the adapters can represent."""
    cp = controlled_file(base_key, desc_key)
    if cp:                                   # self-trained descendant: its drift is the stored delta itself
        return delta_group_norms(Delta.load(cp), gmap)
    sq: dict[str, float] = {}
    with open(_results_file(f"drift_tensors__{base_key}__{desc_key}.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["name"] in gmap:
                g = gmap[r["name"]]
                sq[g] = sq.get(g, 0.0) + float(r["sq_diff"])
    return {g: v ** 0.5 for g, v in sq.items()}


def median_profile(base_key: str, known: list[str], gmap: dict[str, str]) -> dict[str, float]:
    per = [drift_group_norms(base_key, k, gmap) for k in known]
    groups = sorted({g for p in per for g in p})
    return {g: statistics.median([p.get(g, 0.0) for p in per]) for g in groups}


def delta_group_norms(delta: Delta, gmap: dict[str, str]) -> dict[str, float]:
    sq: dict[str, float] = {}
    for n in delta.names():
        if n in gmap:
            sq[gmap[n]] = sq.get(gmap[n], 0.0) + float(delta.sq_norm(n))
    return {g: v ** 0.5 for g, v in sq.items()}


@torch.no_grad()
def calibrate_(delta: Delta, gmap: dict[str, str], target: dict[str, float]) -> Delta:
    """Rescale every group of the delta to the target Frobenius norm (groups without a target are zeroed)."""
    cur = delta_group_norms(delta, gmap)
    for n in delta.names():
        g = gmap.get(n)
        tgt = target.get(g, 0.0) if g is not None else 0.0
        factor = tgt / cur[g] if g in cur and cur[g] > 0 else 0.0
        a, b = delta.t[n]
        b.mul_(factor)                       # canonical form: A has orthonormal rows, the norm lives in B
    return delta


def adapter_path(kind: str, base_key: str, tag: str, rank: int) -> str:
    return os.path.join(config.ROOT, "ckpt", "adapters", f"{kind}__{base_key}__{tag}__r{rank}.safetensors")


def build_prior(host: AdapterHost, source_key: str, known: list[str], rank: int = 16, kappa: float = 1.0,
                n_simulated: int = 8, device="cuda", dtype=torch.bfloat16, profile_match: bool = True,
                random_directions: bool = False, components=("llm", "connector", "vision"), seed: int = 0) -> dict:
    """known: descendant keys the attacker may use (the evaluated descendant must not be in this list)."""
    n_llm, n_vis = model_depth(host)
    gmap = {k: g for k, g in group_map(host, n_llm, n_vis).items() if keys.component(k) in components}
    target = median_profile(source_key, known, gmap)
    if not profile_match:                    # ablation: same total norm, spread uniformly over the parameters
        counts = {}
        for k, g in gmap.items():
            counts[g] = counts.get(g, 0) + host.mods[k].out_features * host.mods[k].in_features
        total = sum(v ** 2 for v in target.values()) ** 0.5
        n_all = sum(counts.values())
        target = {g: total * (c / n_all) ** 0.5 for g, c in counts.items()}
    siblings = []
    for k in known:
        p = controlled_file(source_key, k) or adapter_path("sib", source_key, k, rank)
        if os.path.isfile(p):
            d = Delta.load(p)
            d.t = {n: v for n, v in d.t.items() if n in gmap and v[0] is not None}     # low-rank deltas only
            if d.t:
                siblings.append(d.to(device=device, dtype=dtype))
    simulated = []
    for i in range(n_simulated):
        p = adapter_path("sim", source_key, f"s{i}", rank)
        if not os.path.isfile(p):
            break
        d = Delta.load(p)
        d.t = {n: v for n, v in d.t.items() if n in gmap}
        simulated.append(d)
    if random_directions:                    # ablation: random LoRA directions instead of gradient-shaped ones
        g = torch.Generator().manual_seed(seed)
        simulated = []
        for i in range(n_simulated):
            t = {}
            for n in gmap:
                m = host.mods[n]
                q, _ = torch.linalg.qr(torch.randn(m.in_features, rank, generator=g))
                t[n] = (q.T.contiguous(), torch.randn(m.out_features, rank, generator=g))
            simulated.append(Delta(t, dict(kind="random")))
    simulated = [calibrate_(d, gmap, {g: kappa * v for g, v in target.items()}).to(device=device, dtype=dtype) for d in simulated]
    subspace = siblings[0] if siblings else (simulated[0] if simulated else None)
    if subspace is not None:
        subspace = Delta({n: (a.to(torch.float32), b) for n, (a, b) in subspace.t.items()}, dict(kind="subspace"))
    return dict(siblings=siblings, simulated=simulated, bounds={g: kappa * v for g, v in target.items()}, gmap=gmap,
                subspace=subspace, kappa=kappa, rank=rank, known=list(known), profile_match=profile_match,
                random_directions=random_directions)


def describe(prior: dict) -> str:
    return json.dumps(dict(known=prior["known"], kappa=prior["kappa"], rank=prior["rank"],
                           n_siblings=len(prior["siblings"]), n_simulated=len(prior["simulated"]),
                           bounds={g: round(v, 4) for g, v in sorted(prior["bounds"].items())}))
