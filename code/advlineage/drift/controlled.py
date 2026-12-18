"""Controlled descendants built in memory from a loaded base model (FEASIBILITY section 1.5).

Spec strings (the part after "@" in a target id):
    interp:<desc_key>:<alpha>                 theta0 + alpha * Delta                  (real direction)
    randA:<desc_key>:<alpha>[:seed]           Gaussian direction, per-tensor norm matched to alpha * Delta
    randB:<desc_key>:<alpha>[:seed]           same singular values as Delta, Haar-random singular vectors
    only-<part>:<desc_key>:<alpha>            drift restricted to part in {llm, vision, embhead}
    C<k>                                      self-trained descendant stored in ckpt/controlled/<base_key>/C<k>.safetensors
    file:<path>                               any Delta file (models/adapters.py format) merged into the weights

Everything is computed tensor by tensor in float32 on the model's device and written back in the model dtype.
"""
from __future__ import annotations

import os

import torch
from safetensors import safe_open

from .. import config
from ..models.adapters import Delta, merge_into
from . import keys

BIG = 60_000_000          # elements; larger tensors are handled on the CPU
PARTS = {"llm": ("llm",), "vision": ("vision", "connector"), "embhead": ("embed", "head")}


class _Reader:
    def __init__(self, model_dir: str):
        self.index = keys.file_index(model_dir)
        self.h = {}

    def get(self, cname: str) -> torch.Tensor | None:
        if cname not in self.index:
            return None
        path, key = self.index[cname]
        if path not in self.h:
            self.h[path] = safe_open(path, framework="pt")
        return self.h[path].get_tensor(key)


def _haar(n: int, r: int, gen: torch.Generator, device) -> torch.Tensor:
    q, rr = torch.linalg.qr(torch.randn(n, r, generator=gen).to(device))
    return q * torch.sign(torch.diagonal(rr)).unsqueeze(0)


@torch.no_grad()
def apply_direction(model, base_key: str, desc_key: str, alpha: float, mode: str = "interp", part: str | None = None,
                    seed: int = 0) -> dict:
    """In-place: theta <- theta0 + alpha * D, where D is the real drift or one of its random controls."""
    mp = config.paths()["models"]
    base, desc = _Reader(mp[base_key]), _Reader(mp[desc_key])
    gen = torch.Generator().manual_seed(config.SEED + seed)
    sq_real = sq_applied = 0.0
    n_changed = n_skipped = 0
    for name, p in model.named_parameters():
        c = keys.canonical(name)
        if part is not None and keys.component(c) not in PARTS[part]:
            continue
        b, d = base.get(c), desc.get(c)
        if b is None or d is None or b.shape != d.shape or tuple(b.shape) != tuple(p.shape):
            n_skipped += 1
            continue
        # large tensors (token embeddings: 150k x 2560) are processed on the CPU so that the GPU never holds
        # several float32 copies of them next to the model
        dev = p.device if b.numel() <= BIG else torch.device("cpu")
        b32 = b.to(dev).float()
        delta = d.to(dev).float() - b32
        nrm = float(delta.pow(2).sum())
        if nrm == 0.0:
            continue
        if mode == "randA" or (mode == "randB" and (delta.ndim != 2 or b.numel() > BIG)):
            # Gaussian direction with the same norm (also for vectors, conv kernels and the token-embedding
            # matrix, where a spectrum-matched direction is not computed)
            z = torch.randn(delta.shape, generator=gen).to(dev)
            delta = z * (nrm ** 0.5 / z.norm())
        elif mode == "randB":
            s = torch.linalg.svdvals(delta)
            e = (s ** 2).cumsum(0) / (s ** 2).sum()
            r = int((e < 0.99).sum()) + 1
            u, v = _haar(delta.shape[0], r, gen, dev), _haar(delta.shape[1], r, gen, dev)
            rnd = (u * s[:r]) @ v.T
            delta = rnd * (nrm ** 0.5 / rnd.norm())
            del s, e, u, v, rnd
        p.copy_((b32 + alpha * delta).to(device=p.device, dtype=p.dtype))
        sq_real += nrm
        sq_applied += float((alpha * delta).pow(2).sum())
        n_changed += 1
        del b32, delta, b, d
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return dict(mode=mode, base=base_key, descendant=desc_key, alpha=alpha, part=part, seed=seed, n_changed=n_changed,
                n_skipped=n_skipped, drift_norm=sq_real ** 0.5, applied_norm=sq_applied ** 0.5)


def controlled_path(base_key: str, name: str) -> str:
    return os.path.join(config.ROOT, "ckpt", "controlled", base_key, name + ".safetensors")


def apply(model, base_key: str, spec: str) -> dict:
    """Apply a controlled-descendant spec to a freshly loaded base model (in place)."""
    f = spec.split(":")
    kind = f[0]
    if kind in ("interp", "randA", "randB"):
        return apply_direction(model, base_key, f[1], float(f[2]), kind, None, int(f[3]) if len(f) > 3 else 0)
    if kind.startswith("only-"):
        return apply_direction(model, base_key, f[1], float(f[2]), "interp", kind[5:])
    path = f[1] if kind == "file" else controlled_path(base_key, kind)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"controlled descendant '{spec}' of {base_key}: {path} not found")
    delta = Delta.load(path)
    n = merge_into(model, delta, 1.0)
    return dict(mode="merged", file=path, n_changed=n, meta=delta.meta)
