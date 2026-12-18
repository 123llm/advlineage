"""Attack loop, adapters and weight contexts on a toy white-box model (CPU, no real weights)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from advlineage.attacks import contexts, objectives
from advlineage.attacks.core import AttackConfig, attack
from advlineage.drift import svd
from advlineage.models import adapters


class _Blk(nn.Module):
    def __init__(self, d, names):
        super().__init__()
        for n in names:
            parent = self
            *path, leaf = n.split(".")
            for p in path:
                if not hasattr(parent, p):
                    setattr(parent, p, nn.Module())
                parent = getattr(parent, p)
            setattr(parent, leaf, nn.Linear(d, d, bias=False))


class ToyNet(nn.Module):
    """visual.blocks.0.attn.proj -> layers.{0,1}.{self_attn.q_proj, mlp.up_proj} -> lm_head."""

    def __init__(self, d=24, vocab=40):
        super().__init__()
        torch.manual_seed(0)
        self.visual = nn.Module()
        self.visual.embed = nn.Linear(3 * 4 * 4, d, bias=False)
        self.visual.blocks = nn.ModuleList([_Blk(d, ["attn.proj"])])
        self.layers = nn.ModuleList([_Blk(d, ["self_attn.q_proj", "mlp.up_proj"]) for _ in range(2)])
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, x01):
        h = F.adaptive_avg_pool2d(x01.unsqueeze(0), 4).flatten(1)
        h = torch.tanh(self.visual.embed(h))
        h = h + torch.tanh(self.visual.blocks[0].attn.proj(h))
        for layer in self.layers:
            h = h + torch.tanh(layer.self_attn.q_proj(h))
            h = h + torch.tanh(layer.mlp.up_proj(h))
        return self.lm_head(h)[0]


class ToyWB:
    device = "cpu"
    target_id = "toy"
    last_pv_maxerr = 0.0

    def __init__(self):
        self.model = ToyNet().eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def user_text(self, item):
        return "q"

    def first_token_ids(self, answer):
        return [{"A": 1, "B": 2, "C": 3, "D": 4, "yes": 5, "no": 6}.get(answer, 7)]

    def target_ids(self, text, close_turn=True):
        return torch.tensor([8, 9, 10][:max(1, min(3, len(text)))], dtype=torch.long)

    def logits(self, x01, user_text, target=None):
        q = (x01.clamp(0, 1) * 255).round() / 255
        x = x01 + (q - x01).detach()                          # straight-through uint8 rounding, as in the real wrapper
        lg = self.model(x)
        n = 1 if target is None else int(target.numel())
        return torch.stack([lg * (1 + 0.1 * i) for i in range(n)])


ITEM = dict(item_id="t", kind="mcq", question="?", options=["a", "b", "c", "d"], answer="A", target_o2="B")


def _clean(seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(32, 32, 3), dtype=np.uint8)


def _loss(wb, obj, arr):
    with torch.no_grad():
        return float(obj.loss(torch.from_numpy(arr).permute(2, 0, 1).float() / 255)[0])


def test_pgd_lowers_loss_within_budget():
    wb, clean = ToyWB(), _clean()
    for name in ("O1", "O2"):
        obj = objectives.build(name, wb, ITEM)
        adv, trace = attack(wb, clean, obj, AttackConfig(eps=4, steps=60, step_size=0.5, seed=1))
        assert adv.dtype == np.uint8 and adv.shape == clean.shape
        assert np.abs(adv.astype(int) - clean.astype(int)).max() <= 4
        assert _loss(wb, obj, adv) < _loss(wb, obj, clean)
        assert abs(trace["final_loss"] - _loss(wb, obj, adv)) < 1e-5
    adv2, _ = attack(wb, clean, objectives.build("O1", wb, ITEM), AttackConfig(eps=4, steps=20, seed=1, momentum=1.0, diversity_prob=0.5))
    assert np.abs(adv2.astype(int) - clean.astype(int)).max() <= 4


def test_adapter_hook_equals_merge_and_detach_restores():
    wb = ToyWB()
    x = torch.rand(3, 32, 32)
    base = wb.model(x).clone()
    host = adapters.AdapterHost(wb.model)
    names = adapters.select_names(host, components=("llm",))
    assert names == sorted(n for n in host.mods if n.startswith("layers."))
    d = host.new_lora(names, rank=3, device="cpu", init_b_zero=False, seed=3)
    host.set(d, 0.7)
    hooked = wb.model(x).clone()
    assert not torch.allclose(hooked, base)
    host.set(None)
    assert torch.allclose(wb.model(x), base)
    adapters.merge_into(wb.model, d, 0.7)
    assert torch.allclose(wb.model(x), hooked, atol=1e-5)
    host.detach()


def test_orthonormal_form_and_norm_identity():
    a, b = torch.randn(4, 24), torch.randn(24, 4)
    q, b2 = svd.orthonormal_form(a, b)
    assert torch.allclose(q @ q.T, torch.eye(4), atol=1e-5)
    assert torch.allclose(b2 @ q, b @ a, atol=1e-4)
    d = adapters.Delta({"layers.0.mlp.up_proj.weight": (q, b2)})
    assert abs(float(d.sq_norm("layers.0.mlp.up_proj.weight")) - float((b @ a).pow(2).sum())) < 1e-2
    assert abs(float(b2.pow(2).sum()) - float((b @ a).pow(2).sum())) < 1e-2          # ||B' Q||_F = ||B'||_F


def test_delta_save_load_roundtrip(tmp_path=None):
    import os
    import tempfile
    d = adapters.Delta({"layers.0.mlp.up_proj.weight": (torch.randn(2, 24), torch.randn(24, 2)),
                        "layers.1.mlp.up_proj.weight": (None, torch.randn(24, 24))}, dict(kind="test", rank=2))
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "d.safetensors")
        d.save(p)
        e = adapters.Delta.load(p)
    assert set(e.names()) == set(d.names()) and e.meta["kind"] == "test"
    for n in d.names():
        assert torch.equal(e.matrix(n), d.matrix(n))


def _prior(host, bound=0.05):
    names = adapters.select_names(host, components=("llm",))
    sib = host.new_lora(names, rank=2, device="cpu", init_b_zero=False, seed=5)
    sib.t = {n: svd.orthonormal_form(a, b * 0.05) for n, (a, b) in sib.t.items()}
    sim = host.new_lora(names, rank=2, device="cpu", init_b_zero=False, seed=6)
    sim.t = {n: svd.orthonormal_form(a, b * 0.05) for n, (a, b) in sim.t.items()}
    gmap = {n: ("L1" if n.startswith("layers.0") else "L2") for n in names}
    return dict(siblings=[sib], simulated=[sim], bounds={"L1": bound, "L2": bound}, gmap=gmap,
                subspace=adapters.Delta({n: (a, b) for n, (a, b) in sib.t.items()}), kappa=1.0, rank=2, known=["x"])


def test_dpa_runs_and_worst_case_respects_trust_region():
    wb, clean = ToyWB(), _clean(2)
    host = adapters.AdapterHost(wb.model)
    prior = _prior(host)
    ctx = contexts.DriftPrior(host, prior, mix=(1, 1, 1), alpha_max=1.5, eta=0.5)
    obj = objectives.build("O2", wb, ITEM)
    seen = {}
    orig_finish = ctx.finish

    def finish():
        for n, (_, b) in ctx.w.t.items():
            g = prior["gmap"][n]
            seen[g] = seen.get(g, 0.0) + float(b.pow(2).sum())
        orig_finish()
    ctx.finish = finish
    adv, trace = attack(wb, clean, obj, AttackConfig(eps=4, steps=45, seed=0), ctx)
    assert np.abs(adv.astype(int) - clean.astype(int)).max() <= 4
    assert ctx.count == dict(K=15, R=15, W=15)
    assert seen and all(0 < v ** 0.5 <= 0.05 + 1e-6 for v in seen.values())       # moved, and stayed inside the bound
    assert host.active is None and _loss(wb, obj, adv) < _loss(wb, obj, clean)
    host.detach()


def test_weight_noise_gradient_matches_explicit_noise():
    x = torch.randn(5, 24, requires_grad=True)
    y = contexts._SeededNoiseLinear.apply(x, 123, 0.3, 24)
    n = contexts._SeededNoiseLinear._noise(123, 0.3, 24, 24, x.device, x.dtype)
    assert torch.allclose(y, F.linear(x, n))
    (g,) = torch.autograd.grad(y.pow(2).sum(), x)
    x2 = x.detach().clone().requires_grad_(True)
    (g2,) = torch.autograd.grad(F.linear(x2, n).pow(2).sum(), x2)
    assert torch.allclose(g, g2, atol=1e-5)
    wb, clean = ToyWB(), _clean(3)
    host = adapters.AdapterHost(wb.model)
    ctx = contexts.WeightNoise(host, sigma=0.3, components=("vision",), name="sea_fts")
    assert set(ctx.std) == {"visual.blocks.0.attn.proj.weight", "visual.embed.weight"}
    attack(wb, clean, objectives.build("O1", wb, ITEM), AttackConfig(eps=4, steps=10, seed=0), ctx)
    assert host.noise is None
    host.detach()


def test_pla_accumulates_and_cleans_up():
    wb, clean = ToyWB(), _clean(4)
    ctx = contexts.PLA(wb.model, beta=1e-2, clip=5e-3)
    seen = {}
    orig = ctx.finish

    def finish():
        seen.update({k: float(v.abs().max()) for k, v in ctx.d.items()})
        orig()
    ctx.finish = finish
    x = torch.rand(3, 32, 32)
    before = wb.model(x).clone()
    attack(wb, clean, objectives.build("O2", wb, ITEM), AttackConfig(eps=4, steps=12, seed=0), ctx)
    assert seen and max(seen.values()) > 0
    assert max(seen.values()) <= 12 * 1e-2 * 5e-3 + 1e-9                         # at most steps * beta * clip per entry
    assert torch.allclose(wb.model(x), before)                                   # base weights untouched, hooks removed
