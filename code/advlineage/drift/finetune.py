"""Supervised fine-tuning that produces controlled descendants and simulated drifts (protocol section 2.2).

    python -m advlineage.drift.finetune --base <key> --name C1            one controlled descendant of the grid
    python -m advlineage.drift.finetune --base <key> --simulate 8        K short high-learning-rate runs (simulated drifts)

The trained update is kept as a functional delta (models/adapters.py): W = W0 + B A for the low-rank runs and
W = W0 + D (float32 master copy) for the full-rank runs. Nothing is written into the base weights; the result
is a small file that `drift/controlled.py` merges when the descendant is evaluated.

Training data never overlaps the evaluation items: VRSBench *train* images (evaluation uses the validation
images) and the reasoning subset of the DeepEyes training data without its V*-derived part.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import time
import zipfile

import torch
import torch.nn.functional as F

from .. import config
from ..attacks import dpa
from ..data import images, prompts
from ..models import adapters, vlm
from . import keys, svd

# protocol section 2.2 (frozen)
GRID = {
    "C1": dict(rank=16, parts=("llm",), data="vrsbench", lr=2e-4, steps=500),
    "C2": dict(rank=16, parts=("llm",), data="vrsbench", lr=2e-4, steps=100),
    "C3": dict(rank=16, parts=("llm",), data="vrsbench", lr=2e-4, steps=2000),
    "C4": dict(rank=16, parts=("llm",), data="vrsbench", lr=5e-5, steps=500),
    "C5": dict(rank=16, parts=("llm",), data="vrsbench", lr=1e-5, steps=500),
    "C6": dict(rank=16, parts=("llm",), data="reasoning", lr=2e-4, steps=500),
    "C7": dict(rank=16, parts=("llm",), data="reasoning", lr=2e-4, steps=2000),
    "C8": dict(rank=64, parts=("llm",), data="vrsbench", lr=2e-4, steps=500),
    "C9": dict(rank=16, parts=("llm", "vision", "connector"), data="vrsbench", lr=2e-4, steps=500),
    "C10": dict(rank=16, parts=("vision", "connector"), data="vrsbench", lr=2e-4, steps=500),
    "C11": dict(rank=0, parts=("llm",), last_layers=2, data="vrsbench", lr=1e-5, steps=500),
    "C12": dict(rank=0, parts=("llm", "vision", "connector"), last_layers=2, data="vrsbench", lr=1e-5, steps=500),
}
# E8 "breaking inheritance" (protocol §7): defences a model owner could apply. Same training code as the grid.
#   B1  the C2/C1/C3 step axis extended to 5000 steps
#   B2  adversarial fine-tuning with the vision tower unfrozen (LoRA on LLM + vision + connector)
#   B3  adversarial fine-tuning of the vision tower and connector only
# Adversarial fine-tuning: every training image is replaced by a PGD example against the current model
# (L_inf 4/255, 3 steps of 2.5 * eps / 3, random start, answer cross-entropy), rounded to the uint8 grid.
DEFENSE = {
    "B1": dict(rank=16, parts=("llm",), data="vrsbench", lr=2e-4, steps=5000),
    "B2": dict(rank=16, parts=("llm", "vision", "connector"), data="vrsbench", lr=2e-4, steps=500, adv_eps=4, adv_steps=3),
    "B3": dict(rank=16, parts=("vision", "connector"), data="vrsbench", lr=2e-4, steps=500, adv_eps=4, adv_steps=3),
}
ACCUM = 4                 # samples per optimiser step
WARMUP = 20
MAX_TARGET_TOKENS = 256


# ----------------------------------------------------------------------------- training data
def vrsbench_train(seed: int):
    root = config.paths()["datasets"]["vrsbench"]
    recs = json.load(open(os.path.join(root, "VRSBench_train.json"), encoding="utf-8"))
    z = zipfile.ZipFile(os.path.join(root, "Images_train.zip"))
    rng = random.Random(seed)
    idx = list(range(len(recs)))
    rng.shuffle(idx)
    from PIL import Image
    for i in idx:
        conv = recs[i].get("conversations") or []
        if len(conv) < 2:
            continue
        q = conv[0]["value"].replace("<image>\n", "").strip()
        if q.startswith("[vqa]"):
            text = q[5:].strip() + "\n" + prompts.SHORT_SUFFIX
        elif q.startswith("[caption]"):
            text = q[9:].strip()
        else:
            continue                                    # grounding samples use a coordinate format: skipped
        try:
            im = Image.open(io.BytesIO(z.read("Images_train/" + recs[i]["image"])))
        except KeyError:
            continue
        yield images.to_canvas(im), text, conv[1]["value"].strip()


def reasoning_train(seed: int):
    import pyarrow.parquet as pq
    from PIL import Image
    root = os.path.join(config.paths()["datasets"]["train_audit"], "deepeyes47k")
    pf = pq.ParquetFile(os.path.join(root, "data_v0.8_visual_toolbox_v2.parquet"))
    rng = random.Random(seed)
    groups = list(range(pf.num_row_groups))
    rng.shuffle(groups)
    for g in groups:
        rows = pf.read_row_group(g).to_pylist()
        rng.shuffle(rows)
        for r in rows:
            if r.get("data_source") == "vstar" or not r.get("rationale"):
                continue
            user = [m for m in r["prompt"] if m.get("role") == "user"]
            gt = (r.get("reward_model") or {}).get("ground_truth")
            if not user or gt is None or not r.get("images"):
                continue
            q = user[-1]["content"].replace("<image>\n", "").replace("<image>", "").strip()
            cell = r["images"][0]
            im = Image.open(io.BytesIO(cell["bytes"])) if cell.get("bytes") else Image.open(cell["path"])
            yield images.to_canvas(im), q, f"<think>{r['rationale'].strip()}</think><answer>{str(gt).strip()}</answer>"


DATA = {"vrsbench": vrsbench_train, "reasoning": reasoning_train}


def mixed(seed: int):
    a, b = vrsbench_train(seed), reasoning_train(seed + 1)
    while True:
        yield next(a)
        yield next(b)


# ----------------------------------------------------------------------------- training
def target_names(host: adapters.AdapterHost, parts, last_layers: int | None = None) -> list[str]:
    names = adapters.select_names(host, components=tuple(parts))
    if last_layers:
        n_llm, n_vis = dpa.model_depth(host)
        keep = []
        for n in names:
            li, comp = keys.layer_index(n), keys.component(n)
            depth = n_llm if comp == "llm" else n_vis
            if comp == "connector" or (li is not None and li >= depth - last_layers):
                keep.append(n)
        names = keep
    return names


def adversarial_image(wb, x01: torch.Tensor, text: str, ids: torch.Tensor, eps: int, steps: int, seed: int) -> torch.Tensor:
    """PGD example that maximises the answer cross-entropy of the current (adapted) model. Gradients are taken
    with respect to the perturbation only, so nothing accumulates in the adapter parameters."""
    e = eps / 255.0
    alpha = 2.5 * e / steps
    g = torch.Generator(device=x01.device).manual_seed(seed)
    d = (torch.rand(x01.shape, generator=g, device=x01.device) * 2 - 1) * e
    for _ in range(steps):
        d.requires_grad_(True)
        loss = F.cross_entropy(wb.logits((x01 + d).clamp(0, 1), text, ids), ids)
        (grad,) = torch.autograd.grad(loss, d)
        d = (d.detach() + alpha * grad.sign()).clamp(-e, e)
    return torch.round((x01 + d).clamp(0, 1) * 255.0) / 255.0


def train(wb, host, delta: adapters.Delta, stream, steps: int, lr: float, log_every: int = 20,
          adv_eps: int = 0, adv_steps: int = 0) -> list[float]:
    params = list(delta.parameters())
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps)))))
    host.set(delta, 1.0)
    losses, t0 = [], time.time()
    try:
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for _ in range(ACCUM):
                pil, text, answer = next(stream)
                x01 = torch.from_numpy(__import__("numpy").array(pil)).permute(2, 0, 1).to(wb.device).float() / 255.0
                ids = wb.target_ids(answer, close_turn=True)[:MAX_TARGET_TOKENS]
                if adv_eps:
                    x01 = adversarial_image(wb, x01, text, ids, adv_eps, adv_steps, seed=config.SEED + step * ACCUM + _)
                loss = F.cross_entropy(wb.logits(x01, text, ids), ids) / ACCUM
                loss.backward()
                total += float(loss)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            losses.append(total)
            if (step + 1) % log_every == 0:
                print(f"  step {step + 1}/{steps}  loss {sum(losses[-log_every:]) / log_every:.4f}  {(time.time() - t0) / (step + 1):.2f} s/step", flush=True)
    finally:
        host.set(None)
        for p in params:
            p.requires_grad_(False)
    return losses


def new_delta(host, names, rank: int, device, seed: int) -> adapters.Delta:
    if rank > 0:
        return host.new_lora(names, rank, device, dtype=torch.float32, init_b_zero=True, seed=seed)
    return host.new_full(names, device, dtype=torch.float32)


def canonical(delta: adapters.Delta) -> adapters.Delta:
    """Low-rank factors rewritten with orthonormal rows in A (so that ||B A||_F = ||B||_F); full-rank deltas unchanged."""
    out = {}
    for n, (a, b) in delta.t.items():
        out[n] = (None, b.detach().cpu()) if a is None else tuple(t.cpu() for t in svd.orthonormal_form(a.detach(), b.detach()))
    return adapters.Delta(out, dict(delta.meta))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--name", help="grid entry C1..C12, or defence B1..B3 (E8)")
    ap.add_argument("--simulate", type=int, default=0, help="number of simulated drifts to produce")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--sim-steps", type=int, default=30)
    ap.add_argument("--sim-lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, help="override the number of steps (code checks only)")
    ap.add_argument("--out-name", help="store under another name (code checks only; grid names stay reserved)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    wb = vlm.load(a.base, a.device, whitebox=True)
    wb.exact_reference = False                 # training does not need the bit-exact reference substitution
    host = adapters.AdapterHost(wb.model)
    if a.simulate:
        d = config.out_dir("ckpt", "adapters")
        names = target_names(host, ("llm", "connector"))
        for i in range(a.simulate):
            path = dpa.adapter_path("sim", wb.key, f"s{i}", a.rank)
            if os.path.isfile(path):
                continue
            delta = new_delta(host, names, a.rank, a.device, seed=config.SEED + i)
            losses = train(wb, host, delta, mixed(config.SEED + 100 * i), a.sim_steps, a.sim_lr)
            out = canonical(delta)
            out.meta.update(kind="simulated", base=wb.key, steps=a.sim_steps, lr=a.sim_lr, rank=a.rank, index=i,
                            first_loss=losses[0], last_loss=losses[-1])
            out.save(path)
            print(f"simulated drift {i}: loss {losses[0]:.3f} -> {losses[-1]:.3f}  -> {path}", flush=True)
        return
    g = dict(GRID[a.name] if a.name in GRID else DEFENSE[a.name])
    if a.steps:
        assert a.out_name and a.out_name not in GRID and a.out_name not in DEFENSE, "a step override must be stored under a non-grid name"
        g["steps"] = a.steps
    path = os.path.join(config.out_dir("ckpt", "controlled", wb.key), (a.out_name or a.name) + ".safetensors")
    if os.path.isfile(path):
        raise SystemExit(f"{path} exists")
    names = target_names(host, g["parts"], g.get("last_layers"))
    delta = new_delta(host, names, g["rank"], a.device, seed=config.SEED)
    stream = DATA[g["data"]](config.SEED)
    losses = train(wb, host, delta, stream, g["steps"], g["lr"], adv_eps=g.get("adv_eps", 0), adv_steps=g.get("adv_steps", 0))
    out = canonical(delta)
    out.meta.update(kind="controlled", name=a.name, base=wb.key, n_layers=len(names), accum=ACCUM, warmup=WARMUP,
                    first_loss=sum(losses[:10]) / max(1, len(losses[:10])), last_loss=sum(losses[-10:]) / max(1, len(losses[-10:])),
                    **{k: (list(v) if isinstance(v, tuple) else v) for k, v in g.items()})
    out.save(path)
    json.dump(dict(name=a.name, base=wb.key, config=g, losses=losses), open(path[:-len(".safetensors")] + ".json", "w"), default=list)
    print(f"{a.name}: {len(names)} layers, loss {out.meta['first_loss']:.3f} -> {out.meta['last_loss']:.3f} -> {path}", flush=True)


if __name__ == "__main__":
    main()
