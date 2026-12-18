"""Weight contexts: the Drift-Prior Attack and the weight-space baselines (protocol section 5).

All contexts keep the base weights untouched; simulated models are functional deltas (models/adapters.py).

DriftPrior        DPA: mixture of sibling drifts (K), gradient-shaped simulated drifts (R) and a low-rank
                  worst-case drift inside the lineage trust region (W).
AdapterEnsemble   one stored delta per step (LGV-style baseline; also DPA-K-only / DPA-R-only ablations).
WeightNoise       Gaussian weight noise per step: SEA-FTS (vision encoder, sigma x per-layer std) and RNA (all layers).
PLA               parameter-learning attack: accumulated gradient ascent on full-rank deltas of all linear layers.
KnownEnsemble     oracle-style reference: cycle through other real descendants (full models).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..drift import keys
from ..models.adapters import AdapterHost, Delta
from .core import AttackConfig, WeightContext


# ----------------------------------------------------------------------------- stored deltas
class AdapterEnsemble(WeightContext):
    def __init__(self, host: AdapterHost, deltas: list[Delta], name: str = "lgv", alpha=(1.0, 1.0), seed: int = 0):
        assert deltas, "no deltas"
        self.host, self.deltas, self.name, self.alpha = host, deltas, name, alpha
        self.gen = torch.Generator().manual_seed(seed)

    def start(self, wb, objective, cfg):
        self.gen.manual_seed(cfg.seed)

    def before_step(self, t):
        lo, hi = self.alpha
        a = lo if hi == lo else float(torch.empty(1).uniform_(lo, hi, generator=self.gen))
        self.host.set(self.deltas[t % len(self.deltas)], a)

    def finish(self):
        self.host.set(None)

    def describe(self):
        return dict(context=self.name, n_deltas=len(self.deltas), alpha=list(self.alpha))


# ----------------------------------------------------------------------------- Drift-Prior Attack
class DriftPrior(WeightContext):
    """prior: dict(siblings=[Delta], simulated=[Delta], bounds={group: Frobenius bound}, gmap={layer name: group},
                   subspace=Delta giving the A factors of the worst-case branch)."""

    name = "dpa"

    def __init__(self, host: AdapterHost, prior: dict, mix=(1, 1, 1), alpha_max: float = 1.5, eta: float = 0.25):
        self.host, self.prior, self.alpha_max, self.eta = host, prior, alpha_max, eta
        k, r, w = mix
        pattern = ["K"] * (k if prior.get("siblings") else 0) + ["R"] * (r if prior.get("simulated") else 0) \
            + ["W"] * (w if prior.get("subspace") is not None else 0)
        assert pattern, "empty prior"
        self.pattern = pattern
        self.mix = mix
        self.gen = torch.Generator()
        self.w: Delta | None = None
        self.branch = None
        self.count = dict(K=0, R=0, W=0)

    def start(self, wb, objective, cfg):
        self.gen.manual_seed(cfg.seed)
        self.count = dict(K=0, R=0, W=0)
        sub = self.prior.get("subspace")
        if sub is not None:                     # worst-case state: fixed orthonormal A, trainable B starting at zero
            self.w = Delta({k: (a, torch.zeros(self.host.mods[k].out_features, a.shape[0],
                                               device=a.device, dtype=torch.float32, requires_grad=True))
                            for k, (a, _) in sub.t.items()}, dict(kind="worst_case"))

    def before_step(self, t):
        self.branch = self.pattern[t % len(self.pattern)]
        i = self.count[self.branch]
        self.count[self.branch] += 1
        if self.branch == "W":
            self.host.set(self.w, 1.0)
            return
        pool = self.prior["siblings"] if self.branch == "K" else self.prior["simulated"]
        a = float(torch.empty(1).uniform_(0.0, self.alpha_max, generator=self.gen))
        self.host.set(pool[i % len(pool)], a)

    def extra_params(self):
        return [b for _, b in self.w.t.values()] if self.branch == "W" else []

    @torch.no_grad()
    def after_step(self, t, grads):
        if self.branch != "W":
            return
        names = list(self.w.t)
        gmap, bounds = self.prior["gmap"], self.prior["bounds"]
        gsq: dict[str, float] = {}
        for n, g in zip(names, grads):
            if g is not None:
                gsq[gmap[n]] = gsq.get(gmap[n], 0.0) + float(g.float().pow(2).sum())
        for n, g in zip(names, grads):          # group-normalised ascent on the adversarial loss
            grp = gmap[n]
            if g is None or gsq.get(grp, 0.0) <= 0 or bounds.get(grp, 0.0) <= 0:
                continue
            self.w.t[n][1].add_(self.eta * bounds[grp] * g.float() / gsq[grp] ** 0.5)
        bsq: dict[str, float] = {}
        for n in names:
            bsq[gmap[n]] = bsq.get(gmap[n], 0.0) + float(self.w.t[n][1].pow(2).sum())
        for n in names:                         # projection onto the lineage trust region (A has orthonormal rows)
            grp = gmap[n]
            norm = bsq[grp] ** 0.5
            if norm > bounds.get(grp, 0.0):
                self.w.t[n][1].mul_(bounds.get(grp, 0.0) / max(norm, 1e-30))

    def finish(self):
        self.host.set(None)
        self.w = None

    def describe(self):
        return dict(context="dpa", mix=list(self.mix), alpha_max=self.alpha_max, eta=self.eta,
                    n_siblings=len(self.prior.get("siblings") or []), n_simulated=len(self.prior.get("simulated") or []),
                    kappa=self.prior.get("kappa"), rank=self.prior.get("rank"), known=self.prior.get("known"))


# ----------------------------------------------------------------------------- Gaussian weight noise
class _SeededNoiseLinear(torch.autograd.Function):
    """y = x N^T with N ~ N(0, std^2) regenerated from the seed in the backward pass (no noise matrix is stored)."""

    @staticmethod
    def _noise(seed, std, out_f, in_f, device, dtype):
        g = torch.Generator(device=device).manual_seed(seed)
        return (torch.randn(out_f, in_f, generator=g, device=device, dtype=torch.float32) * std).to(dtype)

    @staticmethod
    def forward(ctx, x, seed, std, out_f):
        ctx.args = (seed, std, out_f, x.shape[-1], x.device, x.dtype)
        return F.linear(x, _SeededNoiseLinear._noise(*ctx.args))

    @staticmethod
    def backward(ctx, gy):
        return gy @ _SeededNoiseLinear._noise(*ctx.args), None, None, None


class WeightNoise(WeightContext):
    def __init__(self, host: AdapterHost, sigma: float, components=("vision", "connector"), name: str = "sea_fts"):
        self.host, self.sigma, self.components, self.name = host, sigma, tuple(components), name
        self.std = {}
        for i, (k, m) in enumerate(sorted(host.mods.items())):
            if keys.component(k) in self.components and m.weight.is_floating_point():
                self.std[k] = (i, float(m.weight.detach().float().std()))
        self.step, self.seed = 0, 0

    def start(self, wb, objective, cfg):
        self.seed = cfg.seed

        def noise(name, module, x):
            if name not in self.std:
                return None
            idx, std = self.std[name]
            seed = (self.seed * 1_000_003 + self.step * 10_007 + idx) % (2 ** 31 - 1)
            return _SeededNoiseLinear.apply(x, seed, self.sigma * std, module.out_features)
        self.host.noise = noise

    def before_step(self, t):
        self.step = t

    def finish(self):
        self.host.noise = None

    def describe(self):
        return dict(context=self.name, sigma=self.sigma, components=list(self.components), n_layers=len(self.std))


# ----------------------------------------------------------------------------- PLA
class _PLALinear(torch.autograd.Function):
    """y = x D^T for the accumulated delta D of one layer.  The backward pass computes dL/dD = gy^T x, applies the
    ascent step to D at once and returns only dL/dx, so no parameter gradient outlives its own layer."""

    @staticmethod
    def forward(ctx, x, owner, name):
        ctx.owner, ctx.name = owner, name
        ctx.save_for_backward(x)
        return F.linear(x, owner.d[name].to(x.dtype))

    @staticmethod
    def backward(ctx, gy):
        (x,) = ctx.saved_tensors
        owner, name = ctx.owner, ctx.name
        d = owner.d[name]
        gx = gy @ d.to(gy.dtype)                                   # uses D as it was in the forward pass
        g = gy.reshape(-1, gy.shape[-1]).T.float() @ x.reshape(-1, x.shape[-1]).float()
        d.add_(owner.beta * g.clamp_(-owner.clip, owner.clip))     # ascent on the attack loss
        return gx, None, None


class PLA(WeightContext):
    """Parameter Learning Attack (Wang et al., ICLR 2025), functional form: Theta' = Theta + D with D accumulated by
    gradient ascent on the attack loss, D <- D + beta * clip(grad).  D is kept in float32 (a bf16 accumulator
    would drop updates of 1e-7); each layer updates its D inside the backward pass, so parameter gradients of
    different layers never coexist.  `clip` is an element-wise bound (the reading under which the paper's
    setting, beta = 1e-4 and threshold 5e-3, moves the weights at all)."""

    name = "pla"

    def __init__(self, model, beta: float = 1e-4, clip: float = 5e-3, components=("llm", "connector", "vision")):
        from ..models.adapters import linear_modules
        self.beta, self.clip = beta, clip
        self.mods = {k: m for k, m in linear_modules(model).items() if keys.component(k) in components}
        self.d: dict[str, torch.Tensor] = {}
        self.handles = []
        self.components = components

    def start(self, wb, objective, cfg):
        for k, m in self.mods.items():
            self.d[k] = torch.zeros(m.out_features, m.in_features, device=m.weight.device, dtype=torch.float32)
            self.handles.append(m.register_forward_hook(self._hook(k)))

    def _hook(self, name):
        def hook(module, inputs, output):
            return output + _PLALinear.apply(inputs[0], self, name)
        return hook

    def finish(self):
        for h in self.handles:
            h.remove()
        self.handles, self.d = [], {}
        torch.cuda.empty_cache()

    def describe(self):
        return dict(context="pla", beta=self.beta, clip=self.clip, components=list(self.components), n_layers=len(self.mods))


# ----------------------------------------------------------------------------- known-descendant ensemble
class KnownEnsemble(WeightContext):
    """Cycle through other real models (objects with the white-box interface). Reference only, not a baseline of H3."""

    name = "known_ensemble"

    def __init__(self, models: list, build_objective):
        self.models, self.build = models, build_objective
        self.objs = []

    def start(self, wb, objective, cfg):
        self.objs = [objective] + [self.build(m) for m in self.models]

    def objective_for_step(self, t):
        return self.objs[t % len(self.objs)]

    def finish(self):
        self.objs = []

    def describe(self):
        return dict(context="known_ensemble", models=[m.target_id for m in self.models])
