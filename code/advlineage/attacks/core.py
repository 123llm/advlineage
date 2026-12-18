"""PGD loop on the uint8 grid with pluggable weight contexts.

One gradient computation per iteration for every method (N_grad = steps). A weight context decides which
(simulated) model the surrogate is at each step: nothing (PGD), a simulated descendant (Drift-Prior Attack,
LGV-style), weight noise (SEA-FTS, RNA), an adversarially updated delta (PLA, DPA worst case), or another
real model (known-descendant ensemble).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class AttackConfig:
    eps: int = 4                    # L-infinity budget in grey levels (4 = 4/255)
    steps: int = 300
    step_size: float = 0.5          # grey levels per step (sign gradient)
    seed: int = 0
    random_start: bool = True
    momentum: float = 0.0           # MI-FGSM decay (0 = off)
    diversity_prob: float = 0.0     # DI: probability of a random resize-and-pad per step (0 = off)
    diversity_min_scale: float = 0.9
    trace_every: int = 25

    def to_dict(self) -> dict:
        return asdict(self)


class WeightContext:
    """Base context = plain PGD on the unmodified surrogate."""

    name = "pgd"

    def start(self, wb, objective, cfg: AttackConfig):          # once per image
        pass

    def objective_for_step(self, t: int):                       # another model's objective, or None
        return None

    def before_step(self, t: int):
        pass

    def extra_params(self) -> list[torch.Tensor]:               # tensors whose gradients the context needs
        return []

    def after_step(self, t: int, grads: list[torch.Tensor]):
        pass

    def finish(self):
        pass

    def describe(self) -> dict:
        return dict(context=self.name)


def _diversify(x01: torch.Tensor, min_scale: float, gen: torch.Generator) -> torch.Tensor:
    """Input diversity on a fixed canvas: random down-scale, random placement, zero padding back to the canvas."""
    _, h, w = x01.shape
    s = float(torch.empty(1).uniform_(min_scale, 1.0, generator=gen))
    nh, nw = max(8, int(round(h * s))), max(8, int(round(w * s)))
    small = F.interpolate(x01.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False, antialias=True).squeeze(0)
    top = int(torch.randint(0, h - nh + 1, (1,), generator=gen))
    left = int(torch.randint(0, w - nw + 1, (1,), generator=gen))
    return F.pad(small, (left, w - nw - left, top, h - nh - top))


def attack(wb, clean: np.ndarray, objective, cfg: AttackConfig, ctx: WeightContext | None = None) -> tuple[np.ndarray, dict]:
    """clean: uint8 (H, W, 3). Returns (adversarial uint8 image, trace)."""
    ctx = ctx or WeightContext()
    dev = wb.device
    x0 = torch.from_numpy(clean).permute(2, 0, 1).to(dev).float()
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    if cfg.random_start:
        delta = ((torch.rand(x0.shape, generator=gen) * 2 - 1) * cfg.eps).to(dev)
    else:
        delta = torch.zeros_like(x0)
    delta = (x0 + delta).clamp(0, 255) - x0
    mom = torch.zeros_like(x0)
    trace = dict(loss=[], margin=[], step=[])
    ctx.start(wb, objective, cfg)
    try:
        for t in range(cfg.steps):
            ctx.before_step(t)
            obj = ctx.objective_for_step(t) or objective
            x = ((x0 + delta) / 255.0).requires_grad_(True)
            xin = x
            if cfg.diversity_prob > 0 and float(torch.rand(1, generator=gen)) < cfg.diversity_prob:
                xin = _diversify(x, cfg.diversity_min_scale, gen)
            loss, margin = obj.loss(xin)
            params = ctx.extra_params()
            grads = torch.autograd.grad(loss, [x] + params, allow_unused=True)
            gx = grads[0]
            ctx.after_step(t, list(grads[1:]))
            if cfg.momentum > 0:
                mom = cfg.momentum * mom + gx / gx.abs().mean().clamp_min(1e-20)
                direction = mom.sign()
            else:
                direction = gx.sign()
            delta = (delta - cfg.step_size * direction).clamp(-cfg.eps, cfg.eps)
            delta = (x0 + delta).clamp(0, 255) - x0
            if t % cfg.trace_every == 0 or t == cfg.steps - 1:
                trace["step"].append(t)
                trace["loss"].append(float(loss.detach()))
                trace["margin"].append(float(margin))
    finally:
        ctx.finish()
    adv = (x0 + delta).round().clamp(0, 255)
    assert float((adv - x0).abs().max()) <= cfg.eps + 1e-6
    with torch.no_grad():                                  # surrogate value on the image that is saved (tensor level;
        loss, margin = objective.loss(adv / 255.0)         # analysis only, never used as attack success)
    trace.update(final_loss=float(loss), final_margin=float(margin), pv_maxerr=float(getattr(wb, "last_pv_maxerr", 0.0)))
    return adv.permute(1, 2, 0).to(torch.uint8).cpu().numpy(), trace
