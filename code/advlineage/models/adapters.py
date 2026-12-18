"""Functional weight deltas attached to nn.Linear modules through forward hooks.

A `Delta` holds, per linear layer, either a low-rank pair (A [r, in], B [out, r]) or a full matrix D [out, in];
the layer then computes  W x + s * (B (A x))  or  W x + s * (D x).  The base weights are never modified, so
switching between simulated descendants costs nothing and the base model is restored by detaching.

Uses: simulated descendants of the Drift-Prior Attack, LoRA training of controlled descendants, the PLA
baseline (trainable full-rank deltas), the drift-sensitivity gates, weight-noise baselines.

Layers are addressed by the canonical name of their weight tensor (drift/keys.py), e.g.
"layers.3.mlp.up_proj.weight", so that deltas computed from checkpoint files match in-memory modules.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from ..drift import keys


class Delta:
    """One weight delta: {canonical weight name: (A, B)} for low rank or {name: (None, D)} for full rank."""

    def __init__(self, tensors: dict | None = None, meta: dict | None = None):
        self.t: dict[str, tuple] = tensors or {}
        self.meta = meta or {}

    def names(self):
        return list(self.t)

    def parameters(self):
        for a, b in self.t.values():
            if a is not None:
                yield a
            yield b

    def to(self, device=None, dtype=None):
        self.t = {k: (None if a is None else a.to(device=device, dtype=dtype), b.to(device=device, dtype=dtype))
                  for k, (a, b) in self.t.items()}
        return self

    def requires_grad_(self, flag: bool = True):
        for p in self.parameters():
            p.requires_grad_(flag)
        return self

    def matrix(self, name: str) -> torch.Tensor:
        a, b = self.t[name]
        return b if a is None else b @ a

    def sq_norm(self, name: str) -> torch.Tensor:
        a, b = self.t[name]
        if a is None:
            return b.float().pow(2).sum()
        return ((b.float().T @ b.float()) * (a.float() @ a.float().T)).sum()      # ||B A||_F^2 = tr(B^T B A A^T)

    def scale_(self, name: str, factor: float):
        a, b = self.t[name]
        with torch.no_grad():
            if a is None:
                b.mul_(factor)
            else:
                s = math.sqrt(abs(factor))
                a.mul_(s)
                b.mul_(s if factor >= 0 else -s)

    def save(self, path: str):
        flat = {}
        for k, (a, b) in self.t.items():
            if a is None:
                flat[k + "::D"] = b.detach().cpu().contiguous()
            else:
                flat[k + "::A"] = a.detach().cpu().contiguous()
                flat[k + "::B"] = b.detach().cpu().contiguous()
        save_file(flat, path, metadata={k: str(v) for k, v in self.meta.items()})

    @classmethod
    def load(cls, path: str, device="cpu", dtype=None):
        from safetensors import safe_open
        flat = load_file(path, device=str(device))
        with safe_open(path, framework="pt") as h:
            meta = dict(h.metadata() or {})
        t = {}
        for k in {k.rsplit("::", 1)[0] for k in flat}:
            if k + "::D" in flat:
                t[k] = (None, flat[k + "::D"])
            else:
                t[k] = (flat[k + "::A"], flat[k + "::B"])
        d = cls(t, meta)
        return d.to(dtype=dtype) if dtype is not None else d


def linear_modules(model: nn.Module) -> dict[str, nn.Module]:
    """canonical weight name -> nn.Linear (or bitsandbytes linear) module."""
    out = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) or type(mod).__name__ in ("Linear4bit", "Linear8bitLt"):
            out[keys.canonical(name + ".weight")] = mod
    return out


class AdapterHost:
    """Registers one forward hook per linear layer; `active` selects the delta applied in the next forward."""

    def __init__(self, model: nn.Module, components=("llm", "connector", "vision")):
        self.model = model
        self.mods = {k: m for k, m in linear_modules(model).items() if keys.component(k) in components}
        self.active: Delta | None = None
        self.scale: float | torch.Tensor = 1.0
        self.group_scale: dict[str, torch.Tensor] | None = None     # per-group gates (drift sensitivity)
        self.group_of: dict[str, str] = {}
        self.noise = None                                           # optional callable(name, module, x) -> extra output
        self._handles = [m.register_forward_hook(self._make_hook(k)) for k, m in self.mods.items()]

    def _make_hook(self, name: str):
        def hook(module, inputs, output):
            extra = None
            d = self.active
            if d is not None and name in d.t:
                a, b = d.t[name]
                x = inputs[0]
                y = F.linear(x, b.to(x.dtype)) if a is None else F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype))
                s = self.scale
                if self.group_scale is not None:
                    s = self.group_scale[self.group_of[name]] * s
                extra = y * s
            if self.noise is not None:
                n = self.noise(name, module, inputs[0])
                if n is not None:
                    extra = n if extra is None else extra + n
            return output if extra is None else output + extra.to(output.dtype)
        return hook

    def set(self, delta: Delta | None, scale: float | torch.Tensor = 1.0):
        self.active, self.scale = delta, scale

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def shapes(self) -> dict[str, tuple[int, int]]:
        return {k: (m.out_features, m.in_features) for k, m in self.mods.items()}

    def new_lora(self, names, rank: int, device, dtype=torch.float32, init_b_zero: bool = True, seed: int = 0) -> Delta:
        g = torch.Generator(device="cpu").manual_seed(seed)
        t = {}
        for k in names:
            out_f, in_f = self.mods[k].out_features, self.mods[k].in_features
            a = torch.randn(rank, in_f, generator=g) / math.sqrt(in_f)
            b = torch.zeros(out_f, rank) if init_b_zero else torch.randn(out_f, rank, generator=g) / math.sqrt(rank)
            t[k] = (a.to(device=device, dtype=dtype), b.to(device=device, dtype=dtype))
        return Delta(t, dict(kind="lora", rank=rank))

    def new_full(self, names, device, dtype=torch.bfloat16) -> Delta:
        t = {k: (None, torch.zeros(self.mods[k].out_features, self.mods[k].in_features, device=device, dtype=dtype)) for k in names}
        return Delta(t, dict(kind="full"))


def select_names(host: AdapterHost, components=("llm",), sublayers=("attn", "mlp"), layers=None) -> list[str]:
    """Names of host layers in the given components / sublayer types / layer indices."""
    out = []
    for k in host.mods:
        if keys.component(k) not in components:
            continue
        if keys.component(k) == "llm" and keys.sublayer(k) not in sublayers:
            continue
        if layers is not None and keys.layer_index(k) not in layers:
            continue
        out.append(k)
    return sorted(out)


@torch.no_grad()
def merge_into(model: nn.Module, delta: Delta, scale: float = 1.0) -> int:
    """Permanently add a delta to the base weights (W <- W + scale * delta), computed in float32."""
    mods = linear_modules(model)
    n = 0
    for k in delta.names():
        w = mods[k].weight
        upd = delta.matrix(k).to(device=w.device, dtype=torch.float32) * scale
        w.copy_((w.float() + upd).to(w.dtype))
        n += 1
    return n
