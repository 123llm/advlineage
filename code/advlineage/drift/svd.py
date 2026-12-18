"""Low-rank compression of a real drift:  Delta_m ~ B_m A_m  with orthonormal rows in A_m (so ||B A||_F = ||B||_F).

    python -m advlineage.drift.svd <base_key> <descendant_key> [--rank 16] [--components llm,connector,vision] [--device cpu|cuda]

Output: ckpt/adapters/sib__{base}__{desc}__r{rank}.safetensors with per-tensor energy captured in the metadata
JSON next to it. Streaming: two tensors in memory at a time. Randomised SVD (torch.svd_lowrank) keeps this
cheap enough for the CPU.
"""
from __future__ import annotations

import json
import os
import sys

import torch
from safetensors import safe_open

from .. import config
from ..models.adapters import Delta
from . import keys


def orthonormal_form(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rewrite B A as B' Q with Q having orthonormal rows (QR of A^T)."""
    q, r = torch.linalg.qr(a.float().T)                 # A^T = Q R  ->  A = R^T Q^T
    return q.T.contiguous(), (b.float() @ r.T).contiguous()


def compress(base_dir: str, desc_dir: str, rank: int = 16, components=("llm", "connector", "vision"),
             device: str = "cpu", niter: int = 2) -> tuple[Delta, dict]:
    bi, di = keys.file_index(base_dir), keys.file_index(desc_dir)
    handles = {}

    def get(path, key):
        if path not in handles:
            handles[path] = safe_open(path, framework="pt")
        return handles[path].get_tensor(key)

    out, info = {}, {}
    torch.manual_seed(config.SEED)
    for c in sorted(set(bi) & set(di)):
        if keys.component(c) not in components or not c.endswith(".weight"):
            continue
        b = get(*bi[c])
        if b.ndim != 2:
            continue
        d = get(*di[c])
        if d.shape != b.shape:
            continue
        delta = (d.to(device).float() - b.to(device).float())
        total = float(delta.pow(2).sum())
        if total == 0.0:
            continue
        q = min(rank + 8, min(delta.shape))
        u, s, v = torch.svd_lowrank(delta, q=q, niter=niter)
        u, s, v = u[:, :rank], s[:rank], v[:, :rank]
        out[c] = (v.T.contiguous().cpu(), (u * s).contiguous().cpu())     # A = V^T (orthonormal rows), B = U S
        info[c] = dict(energy=float((s ** 2).sum()) / total, sq_norm=total, rank=int(s.numel()))
    meta = dict(kind="sibling", rank=rank, base=base_dir, descendant=desc_dir)
    return Delta(out, meta), info


def full_delta(base_dir: str, desc_dir: str, host, device, dtype) -> tuple[Delta, dict]:
    """Exact drift of every linear layer the host can address, as full matrices on `device` (memory: one extra
    copy of those weights). Used for the exact drift sensitivity on the large-memory machine."""
    bi, di = keys.file_index(base_dir), keys.file_index(desc_dir)
    handles = {}

    def get(path, key):
        if path not in handles:
            handles[path] = safe_open(path, framework="pt")
        return handles[path].get_tensor(key)

    out, n_zero = {}, 0
    for c in sorted(host.mods):
        if c not in bi or c not in di:
            continue
        b, d = get(*bi[c]), get(*di[c])
        if b.shape != d.shape or b.ndim != 2:
            continue
        delta = d.to(device).float() - b.to(device).float()
        if not bool(delta.any()):
            n_zero += 1
            continue
        out[c] = (None, delta.to(dtype))
    return Delta(out, dict(kind="exact")), dict(n_layers=len(out), n_identical=n_zero)


def main(argv):
    base_key, desc_key = argv[0], argv[1]
    rank = int(argv[argv.index("--rank") + 1]) if "--rank" in argv else 16
    comps = tuple(argv[argv.index("--components") + 1].split(",")) if "--components" in argv else ("llm", "connector", "vision")
    device = argv[argv.index("--device") + 1] if "--device" in argv else "cpu"
    mp = config.paths()["models"]
    delta, info = compress(mp[base_key], mp[desc_key], rank, comps, device)
    d = config.out_dir("ckpt", "adapters")
    stem = f"sib__{base_key}__{desc_key}__r{rank}"
    delta.meta.update(base_key=base_key, descendant_key=desc_key)
    delta.save(os.path.join(d, stem + ".safetensors"))
    tot = sum(v["sq_norm"] for v in info.values())
    kept = sum(v["sq_norm"] * v["energy"] for v in info.values())
    summary = dict(base=base_key, descendant=desc_key, rank=rank, n_tensors=len(info),
                   energy_captured=kept / tot if tot else float("nan"), per_tensor=info)
    json.dump(summary, open(os.path.join(d, stem + ".json"), "w"), indent=1)
    print(f"{stem}: {len(info)} tensors, energy captured {summary['energy_captured']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
