"""Drift sensitivity S and the first-order predicted inheritance rate (FEASIBILITY section 2).

For an adversarial image x' generated on the base model and a drift Delta (given as a functional delta on the
linear layers), the directional derivatives

    <grad_theta L_adv(x'; theta0), Delta>   and   <grad_theta M(x'; theta0), Delta>

are obtained exactly, group by group, as the gradient w.r.t. a scalar gate s_g that multiplies the delta of
group g and is evaluated at s_g = 0 (the base model itself is never changed).

    python -m advlineage.drift.sensitivity --exp E1 --source S --descendant D --objective O1 --eps 4 [--rank 16 | --exact]

Output: results/raw/sensitivity__{exp}__{source}__{descendant}__{objective}_e{eps}.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from .. import config
from ..attacks import dpa, objectives
from ..data import datasets, index
from ..eval import records
from ..models import adapters, vlm
from . import keys, svd


def directional(wb, host: adapters.AdapterHost, delta: adapters.Delta, gmap: dict[str, str], obj, x01: torch.Tensor) -> dict:
    """Per-group directional derivatives of the attack loss and of the margin along `delta`, at the base weights."""
    groups = sorted({gmap[n] for n in delta.names() if n in gmap})
    gates = {g: torch.zeros((), device=x01.device, dtype=torch.float32, requires_grad=True) for g in groups}
    host.group_of = {n: gmap[n] for n in delta.names() if n in gmap}
    host.group_scale = gates
    host.set(delta, 1.0)
    try:
        loss, margin = obj.compute(x01)
        gl = torch.autograd.grad(loss, [gates[g] for g in groups], retain_graph=True, allow_unused=True)
        gm = torch.autograd.grad(margin, [gates[g] for g in groups], allow_unused=True)
    finally:
        host.set(None)
        host.group_scale = None
    f = lambda v: 0.0 if v is None else float(v)
    return dict(margin=float(margin), loss=float(loss),
                dloss={g: f(v) for g, v in zip(groups, gl)}, dmargin={g: f(v) for g, v in zip(groups, gm)})


def aggregate(rows: list[dict]) -> dict:
    """rows: per-item outputs of `directional` (only items whose margin on the base is positive are used)."""
    use = [r for r in rows if r["margin"] > 0]
    if not use:
        return dict(n=0)
    dl = np.array([sum(r["dloss"].values()) for r in use])
    dm = np.array([sum(r["dmargin"].values()) for r in use])
    m0 = np.array([r["margin"] for r in use])
    c = -dm / m0                                        # signed normalised sensitivity; c >= 1 predicts loss of inheritance
    groups = sorted(use[0]["dmargin"])
    return dict(n=len(use), S=float(np.mean(np.abs(dl) / m0)), ir1_hat=float(np.mean(c < 1)), c_mean=float(c.mean()),
                c_median=float(np.median(c)),
                group_share={g: float(np.mean([abs(r["dmargin"][g]) for r in use]) / max(1e-30, np.mean(np.abs(dm)))) for g in groups})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--descendant", required=True)
    ap.add_argument("--objective", default="O1")
    ap.add_argument("--eps", type=int, default=4)
    ap.add_argument("--method", default="pgd")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--exact", action="store_true", help="full-rank delta (needs memory for a second copy of the weights)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    wb = vlm.load(a.source, a.device, whitebox=True)
    host = adapters.AdapterHost(wb.model)
    n_llm, n_vis = dpa.model_depth(host)
    gmap = dpa.group_map(host, n_llm, n_vis)
    mp = config.paths()["models"]
    cp = dpa.controlled_file(wb.key, a.descendant)
    if cp:                       # self-trained descendant: the stored delta is its exact drift
        delta = adapters.Delta.load(cp).to(device=a.device, dtype=wb.model_dtype)
        info = dict(controlled=cp)
        a.exact = True
    elif a.exact:
        delta, info = svd.full_delta(mp[wb.key], mp[a.descendant], host, a.device, wb.model_dtype)
    else:
        p = dpa.adapter_path("sib", wb.key, a.descendant, a.rank)
        if not os.path.isfile(p):
            raise SystemExit(f"{p} not found: run `python -m advlineage.drift.svd {wb.key} {a.descendant} --rank {a.rank}`")
        delta = adapters.Delta.load(p).to(device=a.device, dtype=wb.model_dtype)
        info = json.load(open(p[:-len('.safetensors')] + ".json")).get("energy_captured")
    adv = records.adv_dir(a.exp, a.method, a.source, a.objective, a.eps)
    src = records.by_item(records.items_path(a.exp, a.method, a.source, a.objective, a.eps, a.source))
    items = {it["item_id"]: it for ds in datasets.READERS for it in index.load(ds, a.split)}
    rows = []
    for iid in sorted(src):
        path = os.path.join(adv, iid + ".png")
        if iid not in items or not os.path.isfile(path) or not src[iid].get("success"):
            continue                                            # only images that succeed on the source at file level
        obj = objectives.build(a.objective, wb, items[iid])
        r = directional(wb, host, delta, gmap, obj, wb.from_png(path))
        r["item_id"] = iid
        rows.append(r)
        if a.limit and len(rows) >= a.limit:
            break
    out = dict(exp_id=a.exp, source_model=a.source, descendant=a.descendant, objective=a.objective, epsilon=a.eps,
               method=a.method, delta="exact" if a.exact else f"rank{a.rank}", delta_info=info, summary=aggregate(rows),
               items=rows, **records.stamp())
    p = os.path.join(config.out_dir("results", "raw"),
                     f"sensitivity__{a.exp}__{records.safe(a.source)}__{a.descendant}__{records.cell(a.objective, a.eps)}.json")
    json.dump(out, open(p, "w"), indent=1)
    print(json.dumps(out["summary"], indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
