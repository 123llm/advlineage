"""Weight-drift profile between a base model and a descendant (streaming, one tensor chunk at a time).

    python -m advlineage.drift.profile <base_key> <descendant_key> [--svd none|sample|all] [--device cpu|cuda]

Outputs (results/raw):
    drift_profile__{base}__{desc}.csv      one row per module group: n_tensors, n_identical, rel_drift, ...
    drift_tensors__{base}__{desc}.csv      one row per tensor: shape, rel_drift, identical, (rank statistics)
    drift_pair__{base}__{desc}.json        global numbers and alignment summary

Rank statistics (effective rank, stable rank, rank for 90% / 99% energy) are computed for 2-D weights of the
LLM, connector and vision blocks; "sample" does this for every fourth layer only.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time

import torch
from safetensors import safe_open

from .. import config
from . import keys

CHUNK_ROWS = 8192


class _Files:
    def __init__(self):
        self.h = {}

    def slice(self, path, key):
        if path not in self.h:
            self.h[path] = safe_open(path, framework="pt")
        return self.h[path].get_slice(key)


def _sq_norms(sb, sd, shape):
    """Chunked ||d-b||^2, ||b||^2, identical flag for two safetensors slices of the same shape."""
    if len(shape) == 0:
        b, d = sb[...].float(), sd[...].float()
        return float((d - b) ** 2), float(b ** 2), bool(torch.equal(b, d))
    num = den = 0.0
    same = True
    for s in range(0, shape[0], CHUNK_ROWS):
        b = sb[s:s + CHUNK_ROWS].float()
        d = sd[s:s + CHUNK_ROWS].float()
        diff = d - b
        num += float(diff.double().pow(2).sum())
        den += float(b.double().pow(2).sum())
        same = same and not bool(diff.any())
    return num, den, same


def rank_stats(delta: torch.Tensor) -> dict:
    """Spectrum statistics of a 2-D difference matrix (float32)."""
    s = torch.linalg.svdvals(delta.float())
    s = s[s > 0]
    if s.numel() == 0:
        return dict(eff_rank=0.0, stable_rank=0.0, r90=0, r99=0, top_sv=0.0)
    q = s / s.sum()
    eff = float(torch.exp(-(q * torch.log(q)).sum()))
    e = (s ** 2).cumsum(0) / (s ** 2).sum()
    return dict(eff_rank=eff, stable_rank=float((s ** 2).sum() / s[0] ** 2),
                r90=int((e < 0.90).sum()) + 1, r99=int((e < 0.99).sum()) + 1, top_sv=float(s[0]))


def profile(base_dir: str, desc_dir: str, svd: str = "none", device: str = "cpu") -> tuple[list[dict], list[dict], dict]:
    bi, di = keys.file_index(base_dir), keys.file_index(desc_dir)
    n_llm, n_vis = keys.depth(bi)
    files = _Files()
    common = sorted(set(bi) & set(di))
    tensors = []
    mism = []
    for c in common:
        sb, sd = files.slice(*bi[c]), files.slice(*di[c])
        shape = list(sb.get_shape())
        if shape != list(sd.get_shape()):
            mism.append(dict(name=c, base_shape=shape, desc_shape=list(sd.get_shape())))
            continue
        num, den, same = _sq_norms(sb, sd, shape)
        g = keys.group(c, n_llm, n_vis)
        row = dict(name=c, group=g, component=keys.component(c), shape="x".join(map(str, shape)),
                   n_params=math.prod(shape) if shape else 1, sq_diff=num, sq_base=den,
                   rel_drift=math.sqrt(num / den) if den > 0 else float("nan"), identical=int(same))
        li = keys.layer_index(c)
        want = (len(shape) == 2 and not same and row["component"] in ("llm", "connector", "vision")
                and (svd == "all" or (svd == "sample" and (li is None or li % 4 == 0))))
        if want:
            d = (sd[...].to(device).float() - sb[...].to(device).float())
            row.update(rank_stats(d))
            del d
        tensors.append(row)
    groups: dict[str, dict] = {}
    for r in tensors:
        a = groups.setdefault(r["group"], dict(group=r["group"], n_tensors=0, n_identical=0, n_params=0, sq_diff=0.0, sq_base=0.0, eff=[], r90=[]))
        a["n_tensors"] += 1
        a["n_identical"] += r["identical"]
        a["n_params"] += r["n_params"]
        a["sq_diff"] += r["sq_diff"]
        a["sq_base"] += r["sq_base"]
        if "eff_rank" in r:
            a["eff"].append(r["eff_rank"])
            a["r90"].append(r["r90"])
    grows = []
    for g in sorted(groups):
        a = groups[g]
        grows.append(dict(group=g, n_tensors=a["n_tensors"], n_identical=a["n_identical"], n_params=a["n_params"],
                          rel_drift=math.sqrt(a["sq_diff"] / a["sq_base"]) if a["sq_base"] > 0 else float("nan"),
                          median_eff_rank=(sorted(a["eff"])[len(a["eff"]) // 2] if a["eff"] else ""),
                          median_r90=(sorted(a["r90"])[len(a["r90"]) // 2] if a["r90"] else "")))

    def rel(pred):
        n = sum(r["sq_diff"] for r in tensors if pred(r))
        d = sum(r["sq_base"] for r in tensors if pred(r))
        return math.sqrt(n / d) if d > 0 else float("nan")

    summary = dict(
        base=base_dir, descendant=desc_dir, n_base=len(bi), n_desc=len(di), n_common=len(common),
        only_base=sorted(set(bi) - set(di))[:50], only_desc=sorted(set(di) - set(bi))[:50], shape_mismatch=mism,
        n_identical_tensors=sum(r["identical"] for r in tensors),
        rel_drift_all=rel(lambda r: True),
        rel_drift_llm=rel(lambda r: r["component"] == "llm"),
        rel_drift_vision=rel(lambda r: r["component"] == "vision"),
        rel_drift_connector=rel(lambda r: r["component"] == "connector"),
        rel_drift_embed=rel(lambda r: r["component"] == "embed"),
        rel_drift_head=rel(lambda r: r["component"] == "head"),
        vision_identical=all(r["identical"] for r in tensors if r["component"] == "vision"),
        connector_identical=all(r["identical"] for r in tensors if r["component"] == "connector"),
        aligned=(len(mism) == 0 and len(common) >= 0.98 * max(len(bi), len(di))),
        svd=svd, timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"), code_commit=config.code_commit(),
    )
    return grows, tensors, summary


def write(base_key: str, desc_key: str, grows, tensors, summary) -> str:
    d = config.out_dir("results", "raw")
    stem = f"{base_key}__{desc_key}"
    for name, rows in (("drift_profile", grows), ("drift_tensors", tensors)):
        cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("group", "name"), k))
        with open(os.path.join(d, f"{name}__{stem}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    summary = dict(summary, base_key=base_key, descendant_key=desc_key, machine=config.machine_name())
    p = os.path.join(d, f"drift_pair__{stem}.json")
    json.dump(summary, open(p, "w", encoding="utf-8"), indent=1)
    return p


def main(argv):
    base_key, desc_key = argv[0], argv[1]
    svd = argv[argv.index("--svd") + 1] if "--svd" in argv else "none"
    device = argv[argv.index("--device") + 1] if "--device" in argv else "cpu"
    mp = config.paths()["models"]
    grows, tensors, summary = profile(mp[base_key], mp[desc_key], svd, device)
    p = write(base_key, desc_key, grows, tensors, summary)
    print(f"{base_key} -> {desc_key}: common={summary['n_common']} mismatch={len(summary['shape_mismatch'])} "
          f"identical={summary['n_identical_tensors']} rel_all={summary['rel_drift_all']:.3e} llm={summary['rel_drift_llm']:.3e} "
          f"vision={summary['rel_drift_vision']:.3e} connector={summary['rel_drift_connector']:.3e} "
          f"embed={summary['rel_drift_embed']:.3e} head={summary['rel_drift_head']:.3e} vision_identical={summary['vision_identical']}")
    for g in grows:
        print(f"  {g['group']:14s} n={g['n_tensors']:4d} identical={g['n_identical']:4d} rel={g['rel_drift']:.3e}")
    print("wrote", p)


if __name__ == "__main__":
    main(sys.argv[1:])
