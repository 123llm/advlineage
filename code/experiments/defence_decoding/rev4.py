"""Fourth-round (Pattern Recognition) referee experiments that run on the cluster A100s beside the main records.

Nothing here changes the project code (LVLM3/advlineage); every output goes under --root (ADVLIN_RESULTS points there
too, so a stray project write cannot reach LVLM3/results).

  nothink   Decoding control (referee M6). A reasoning-style target is re-read with its thinking switched off:
            no system prompt, the instruct answer-format suffix, an empty reasoning block pre-filled after the
            generation prompt ("<think>\n\n</think>\n\n", or the closing half when the template already opened the
            block), and the 64-token budget of the instruct models. Same weights, processor, files and parser.
              python rev4.py nothink --target qwen3vl_4b_thinking --source qwen3vl_4b_instruct --eps 4,2,8 --root R
            -> R/records/nothink/clean__<target>__for_<source>.jsonl  (the source's frozen test items)
               R/records/nothink/pgd__<source>__O1_e<eps>__<target>.jsonl  (MAIN pgd files, clean-correct items only)

  fare      FARE-style unsupervised adversarial fine-tuning of the vision tower of reference B (referee M5;
            Schlarmann et al., ICML 2024): min_theta E_x max_|d|<=eps || phi_theta(x+d) - phi_0(x) ||^2, where phi is the
            output of the whole visual module (tower + merger, deepstack features included) and phi_0 the frozen
            reference. Full-rank update of the vision tower's linear layers (merger frozen), AdamW, PGD inner loop.
              python rev4.py fare --out R/ckpt/B4_fare.safetensors --steps 2000 --batch 8
            The result is a Delta file; the model is the target id  qwen3vl_4b_instruct@file:<path>.

  attack    White-box attack crafted on a (defended) checkpoint itself: --method pgd (the project's unchanged loop)
            or apgd (APGD, Croce & Hein ICML 2020, adapted to the uint8 grid and the O1 loss).
              python rev4.py attack --target T --tag B4 --method apgd --items items_gm.json --root R --settings 4:100,4:500
  eval      File-level evaluation of attack outputs of one tag on the items that tag answers correctly on the clean image.
  clean     Clean answers of a target on the source's frozen test items (for a model with no project clean record).
  blind     A target read on the MAIN files crafted on the undefended source (inheritance / blind event rate).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from advlineage import config
from advlineage.attacks import objectives
from advlineage.attacks.core import AttackConfig, attack
from advlineage.data import datasets, images, index
from advlineage.eval import parse, records
from advlineage.models import vlm
from advlineage.run import select
from advlineage.run.evaluate import evaluate_items

PX = "/path/to/work"
PROJECT_ITEMS = f"{PX}/LVLM3/results/items"


# ----------------------------------------------------------------------------- helpers
def all_items() -> dict[str, dict]:
    return {it["item_id"]: it for ds in datasets.READERS for it in index.load(ds, "test")}


def source_items(source: str) -> list[dict]:
    sel = select.load_selected(source, "test")
    ids = {i for ids in sel["pools"].values() for i in ids}
    pool = all_items()
    items = [pool[i] for i in ids if i in pool and objectives.applicable("O1", pool[i])]
    return sorted(items, key=lambda r: r["item_id"])


def correct_ids(path: str) -> set[str]:
    return {i for i, r in records.by_item(path).items() if r.get("correct")}


def item_seed(item_id: str) -> int:
    return (config.SEED + int(item_id.rsplit("__", 1)[1], 16)) % (2 ** 31)        # run/attack.py rule


# ----------------------------------------------------------------------------- 1. decoding control
def direct_mode(model) -> str:
    """Switch a reasoning-style model to the instruct protocol with an empty, closed reasoning block."""
    model.style, model.system, model.max_new_tokens = "direct", None, 64
    base = model.chat_text
    probe = base("Q")
    opened = probe.rstrip().endswith("<think>")
    if "[gMASK]" in probe:      # GLM-4.1V-Thinking answers as <think>..</think><answer>..</answer>; an empty
        fill = "<think></think>\n<answer>"   # think block alone is ignored (smoke 338776: 4/4 hit the token cap)
    else:
        fill = "\n</think>\n\n" if opened else "<think>\n\n</think>\n\n"

    def chat_text(user_text: str) -> str:
        return base(user_text) + fill

    model.chat_text = chat_text
    return fill


def cmd_nothink(a):
    out = os.path.join(a.root, "records", "nothink")
    os.makedirs(out, exist_ok=True)
    items = source_items(a.source)
    if a.limit:
        items = items[:a.limit]
    model = vlm.load(a.target, "cuda")
    fill = direct_mode(model)
    print(f"[nothink] {a.target} for {a.source}: {len(items)} items, prefill {fill!r}", flush=True)
    print("[nothink] prompt tail:", repr(model.chat_text("QUESTION")[-120:]), flush=True)
    cpath = os.path.join(out, f"clean__{a.target}__for_{a.source}.jsonl")
    evaluate_items(model, items, cpath, "clean", None)
    ok = correct_ids(cpath)
    for eps in [int(e) for e in a.eps.split(",")]:
        src_dir = records.adv_dir("MAIN", "pgd", a.source, "O1", eps)
        p = os.path.join(out, f"pgd__{a.source}__O1_e{eps}__{a.target}.jsonl")
        skip = {it["item_id"] for it in items if it["item_id"] not in ok}
        print(f"[nothink] eps {eps}: {len(items) - len(skip)} clean-correct items, files {src_dir}", flush=True)
        evaluate_items(model, items, p, "O1", src_dir, skip=skip)


# ----------------------------------------------------------------------------- 2. FARE
def _tensors(o):
    if torch.is_tensor(o):
        return [o]
    if isinstance(o, dict) or hasattr(o, "values") and not isinstance(o, (list, tuple)):
        o = list(o.values())
    out = []
    if isinstance(o, (list, tuple)):
        for v in o:
            out += _tensors(v)
    return out


def visual_module(model):
    for path in ("model.visual", "visual", "model.model.visual"):
        m = model
        try:
            for p in path.split("."):
                m = getattr(m, p)
            return m
        except AttributeError:
            continue
    raise AttributeError("no visual module")


def cmd_fare(a):
    from advlineage.drift import finetune
    from advlineage.models import adapters
    torch.manual_seed(config.SEED)
    wb = vlm.load("qwen3vl_4b_instruct", "cuda", whitebox=True)
    wb.exact_reference = False
    visual = visual_module(wb.model)
    host = adapters.AdapterHost(wb.model, components=("vision",))
    names = finetune.target_names(host, ("vision",))
    delta = host.new_full(names, "cuda", dtype=torch.float32)
    params = list(delta.parameters())
    n_par = sum(p.numel() for p in params)
    print(f"[fare] {len(names)} vision linear layers, {n_par / 1e6:.1f} M trainable parameters", flush=True)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    warm = 20
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, a.steps)))))

    def feats(x01):
        pv, grid = wb.pixel_values(x01)
        return [t.float() for t in _tensors(visual(pv, grid_thw=grid)) if t.is_floating_point()]

    def dist(fa, fb):
        return sum(((u - v) ** 2).sum(-1).mean() for u, v in zip(fa, fb))

    e, alpha = float(a.eps) / 255.0, a.alpha / 255.0
    stream = finetune.mixed(config.SEED + 7)
    g = torch.Generator(device="cuda").manual_seed(config.SEED)
    log, t0 = [], time.time()
    for step in range(a.steps):
        opt.zero_grad(set_to_none=True)
        tot = clean_d = 0.0
        for _ in range(a.batch):
            pil, _text, _ans = next(stream)
            x = torch.from_numpy(np.array(pil)).permute(2, 0, 1).cuda().float() / 255.0
            with torch.no_grad():
                host.set(None)
                f0 = [t.detach() for t in feats(x)]
            host.set(delta, 1.0)
            d = (torch.rand(x.shape, generator=g, device="cuda") * 2 - 1) * e
            for _k in range(a.pgd_steps):
                d.requires_grad_(True)
                lv = dist(feats((x + d).clamp(0, 1)), f0)
                (gd,) = torch.autograd.grad(lv, d)
                d = (d.detach() + alpha * gd.sign()).clamp(-e, e)
            xa = torch.round((x + d).clamp(0, 1) * 255.0) / 255.0
            loss = dist(feats(xa), f0) / a.batch
            loss.backward()
            tot += float(loss)
            if _ == 0 and step % a.log_every == 0:
                with torch.no_grad():
                    clean_d = float(dist(feats(x), f0))
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        log.append(tot)
        if step % a.log_every == 0 or step == a.steps - 1:
            print(f"  step {step + 1}/{a.steps} adv-dist {np.mean(log[-a.log_every:]):.4f} clean-dist {clean_d:.4f} "
                  f"{(time.time() - t0) / (step + 1):.2f} s/step", flush=True)
    host.set(None)
    from advlineage.drift.finetune import canonical
    out = canonical(delta)
    out.meta.update(kind="controlled", name="B4_fare", base=wb.key, n_layers=len(names), method="FARE",
                    eps=a.eps, pgd_steps=a.pgd_steps, alpha=a.alpha, steps=a.steps, batch=a.batch, lr=a.lr, wd=a.wd,
                    first_loss=float(np.mean(log[:10])), last_loss=float(np.mean(log[-10:])))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    out.save(a.out)
    json.dump(dict(config=vars(a), losses=log), open(a.out[:-len(".safetensors")] + ".json", "w"))
    print(f"[fare] saved {a.out}: loss {out.meta['first_loss']:.4f} -> {out.meta['last_loss']:.4f}", flush=True)


# ----------------------------------------------------------------------------- 3. APGD
def apgd(wb, clean: np.ndarray, objective, eps: int, steps: int, seed: int, rho: float = 0.75, mom: float = 0.75):
    """APGD (Croce & Hein 2020) in grey levels, minimising the objective's loss.

    Step size starts at 2*eps and is halved at the checkpoints w_j when (i) fewer than rho of the steps since the
    previous checkpoint decreased the loss, or (ii) neither the step size nor the best loss changed since then;
    after a halving the iterate restarts from the best point. Momentum 0.75 as in the paper. One gradient per
    iteration (same budget as PGD). Returns the best iterate rounded to the uint8 grid."""
    dev = wb.device
    x0 = torch.from_numpy(clean).permute(2, 0, 1).to(dev).float()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    lo, hi = (x0 - eps).clamp(0, 255), (x0 + eps).clamp(0, 255)
    proj = lambda z: torch.max(torch.min(z, hi), lo)
    x = proj(x0 + ((torch.rand(x0.shape, generator=gen) * 2 - 1) * eps).to(dev))

    def lg(z):
        zz = (z / 255.0).requires_grad_(True)
        l, m = objective.loss(zz)
        (g,) = torch.autograd.grad(l, zz)
        return float(l.detach()), float(m), g

    p = [0.0, 0.22]
    while p[-1] < 1:
        p.append(p[-1] + max(p[-1] - p[-2] - 0.03, 0.06))
    checkpoints = sorted({int(math.ceil(q * steps)) for q in p[1:] if q < 1})
    eta = 2.0 * eps
    l_cur, m_cur, g = lg(x)
    best_l, best_x, best_m = l_cur, x.clone(), m_cur
    x_prev = x.clone()
    trace = dict(loss=[l_cur], margin=[m_cur], eta=[eta])
    n_dec, last_cp, eta_cp, best_cp = 0, 0, eta, best_l
    for k in range(1, steps):
        z = proj(x - eta * g.sign())                        # descent on the loss
        a_k = 1.0 if k == 1 else mom
        x_new = proj(x + a_k * (z - x) + (1 - a_k) * (x - x_prev))
        x_prev, x = x, x_new
        l_new, m_new, g = lg(x)
        if l_new < l_cur:
            n_dec += 1
        l_cur = l_new
        if l_new < best_l:
            best_l, best_x, best_m = l_new, x.clone(), m_new
        trace["loss"].append(l_new)
        trace["margin"].append(m_new)
        if k in checkpoints:
            cond1 = n_dec < rho * (k - last_cp)
            cond2 = (eta == eta_cp) and (best_l == best_cp)
            eta_cp, best_cp = eta, best_l
            if cond1 or cond2:
                eta /= 2.0
                x = best_x.clone()
                x_prev = x.clone()
                l_cur, m_cur, g = lg(x)
            n_dec, last_cp = 0, k
        trace["eta"].append(eta)
    adv = best_x.round().clamp(0, 255)
    adv = torch.max(torch.min(adv, (x0 + eps).clamp(0, 255)), (x0 - eps).clamp(0, 255))
    with torch.no_grad():
        l, m = objective.loss(adv / 255.0)
    trace.update(final_loss=float(l), final_margin=float(m), best_loss=best_l, pv_maxerr=float(getattr(wb, "last_pv_maxerr", 0.0)))
    return adv.permute(1, 2, 0).to(torch.uint8).cpu().numpy(), trace


def load_gm_items(path: str, positive_control: bool) -> list[dict]:
    sel = json.load(open(path))
    ids = set(sel["valid_for_B"] if positive_control else sel["item_ids"])
    pool = all_items()
    return sorted((pool[i] for i in ids), key=lambda r: r["item_id"])


def cmd_attack(a):
    items = load_gm_items(a.items, a.tag == "B")
    i, n = map(int, a.shard.split("/"))
    items = items[i::n][: a.limit or None]
    wb = None
    for part in a.settings.split(","):
        eps, steps = map(int, part.split(":"))
        name = f"{a.method}_e{eps}_T{steps}"
        out = os.path.join(a.root, "adv", a.tag, name)
        os.makedirs(out, exist_ok=True)
        os.makedirs(os.path.join(a.root, "meta"), exist_ok=True)
        todo = [it for it in items if not os.path.isfile(os.path.join(out, it["item_id"] + ".png"))]
        print(f"{a.tag} {name}: {len(todo)} of {len(items)} items", flush=True)
        if not todo:
            continue
        if wb is None:
            wb = vlm.load(a.target, "cuda", whitebox=True)
        meta = open(os.path.join(a.root, "meta", f"{a.tag}__{name}__s{i}.jsonl"), "a", encoding="utf-8")
        for k, it in enumerate(todo):
            clean = images.load_png(index.image_path(it))
            obj = objectives.build("O1", wb, it)
            t0 = time.time()
            if a.method == "pgd":
                cfg = AttackConfig(eps=eps, steps=steps, step_size=0.5, seed=item_seed(it["item_id"]), trace_every=1)
                adv, trace = attack(wb, clean, obj, cfg, None)
            else:
                adv, trace = apgd(wb, clean, obj, eps, steps, item_seed(it["item_id"]))
            dt = time.time() - t0
            assert images.linf(adv, clean) <= eps
            path = os.path.join(out, it["item_id"] + ".png")
            images.save_png(adv, path)
            assert np.array_equal(images.load_png(path), adv)
            meta.write(json.dumps(dict(item_id=it["item_id"], target=a.target, method=a.method, eps=eps, steps=steps,
                                       seconds=round(dt, 2), final_loss=trace["final_loss"],
                                       final_margin=trace["final_margin"], pv_maxerr=trace["pv_maxerr"],
                                       loss=[round(v, 5) for v in trace["loss"]],
                                       eta=trace.get("eta", [])[:: max(1, steps // 50)])) + "\n")
            meta.flush()
            print(f"  {name} {k + 1}/{len(todo)} {dt:.1f} s final loss {trace['final_loss']:.3f}", flush=True)
        meta.close()


def clean_record_path(a, target: str) -> str:
    own = os.path.join(a.root, "records", f"clean__{a.tag}.jsonl")
    proj = os.path.join(PROJECT_ITEMS, f"clean__{target}.jsonl")
    return own if os.path.isfile(own) else proj


def cmd_clean(a):
    items = source_items(a.source)[: a.limit or None]
    model = vlm.load(a.target, "cuda")
    os.makedirs(os.path.join(a.root, "records"), exist_ok=True)
    evaluate_items(model, items, os.path.join(a.root, "records", f"clean__{a.tag}.jsonl"), "clean", None)


def cmd_eval(a):
    items = load_gm_items(a.items, a.tag == "B")
    ok = correct_ids(clean_record_path(a, a.target))
    items = [it for it in items if it["item_id"] in ok]
    base = os.path.join(a.root, "adv", a.tag)
    dirs = sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))) if os.path.isdir(base) else []
    model = vlm.load(a.target, "cuda")
    for d in dirs:
        out = os.path.join(a.root, "records", f"{a.tag}__{d}.jsonl")
        print(f">> {a.tag} {d}: {len(items)} valid items", flush=True)
        evaluate_items(model, items, out, "O1", os.path.join(base, d))


def cmd_blind(a):
    items = source_items(a.source)
    ok = correct_ids(clean_record_path(a, a.target))
    model = vlm.load(a.target, "cuda")
    for eps in [int(e) for e in a.eps.split(",")]:
        p = os.path.join(a.root, "records", f"blind__{a.tag}__pgd_e{eps}.jsonl")
        skip = {it["item_id"] for it in items if it["item_id"] not in ok}
        evaluate_items(model, items, p, "O1", records.adv_dir("MAIN", "pgd", a.source, "O1", eps), skip=skip)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("nothink", "fare", "attack", "eval", "clean", "blind"))
    ap.add_argument("--target")
    ap.add_argument("--source", default="qwen3vl_4b_instruct")
    ap.add_argument("--tag")
    ap.add_argument("--method", default="pgd", choices=("pgd", "apgd"))
    ap.add_argument("--items")
    ap.add_argument("--root", required=True)
    ap.add_argument("--settings", default="")
    ap.add_argument("--eps", default="4")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    # FARE
    ap.add_argument("--out")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--pgd-steps", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=20)
    a = ap.parse_args()
    assert os.environ.get("ADVLIN_RESULTS"), "set ADVLIN_RESULTS so nothing is written into the project results"
    print(f"[rev4] {' '.join(sys.argv[1:])} commit={config.code_commit()} machine={config.machine_name()}", flush=True)
    dict(nothink=cmd_nothink, fare=cmd_fare, attack=cmd_attack, eval=cmd_eval, clean=cmd_clean, blind=cmd_blind)[a.cmd](a)


if __name__ == "__main__":
    main()
