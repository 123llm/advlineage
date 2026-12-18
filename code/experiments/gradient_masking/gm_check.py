"""Gradient-masking check for the E8 defences B2 / B3 (referee request on Table 7b).

White-box PGD crafted on the defended checkpoint itself (the target id 'qwen3vl_4b_instruct@B2' loaded through the
project's white-box path: the B2 delta merged at weight 1.0, exactly the model the E8 evaluation reads), with the
project's unchanged PGD loop (advlineage.attacks.core.attack), O1 objective, frozen attack settings (step 0.5 grey
level per step, random start, per-item seed rule of run/attack.py, uint8 grid), and the unchanged file-level
evaluation (run/evaluate.evaluate_items: official processor, greedy, parser).  Only eps and T vary.

  attack:  python gm_check.py attack --target T --items items.json --root DIR --settings 4:500:100,32:100 --shard i/n
           setting "eps:steps[:snap,...]"; a snapshot at step s is the iterate after s updates, rounded to the uint8
           grid = the file a run with T = s would save (validated in the smoke test against direct runs).
  eval:    python gm_check.py eval --target T --items items.json --root DIR
Outputs (all under --root): adv/<tag>/e<eps>_T<steps>/<item>.png, meta/<tag>__e<eps>_T<steps>__s<i>.jsonl
(per-step loss and margin), records/<tag>__e<eps>_T<steps>.jsonl.  Resumable: existing PNGs / records are skipped.
Never writes into the project tree (ADVLIN_RESULTS points elsewhere; the project's own records are only read).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from advlineage import config
from advlineage.attacks import objectives
from advlineage.attacks.core import AttackConfig, attack
from advlineage.data import datasets, images, index
from advlineage.models import vlm
from advlineage.run.evaluate import evaluate_items

PROJECT_ITEMS = "/path/to/work/advlineage/code/results/items"


def tag_of(target: str) -> str:
    return target.split("@")[1] if "@" in target else "B"


def load_items(path: str, target: str) -> list[dict]:
    sel = json.load(open(path))
    ids = set(sel["valid_for_B"] if "@" not in target else sel["item_ids"])
    items = [it for ds in datasets.READERS for it in index.load(ds, "test") if it["item_id"] in ids]
    assert len(items) == len(ids), (len(items), len(ids))
    assert all(objectives.applicable("O1", it) for it in items)
    return sorted(items, key=lambda r: r["item_id"])


def parse_settings(s: str) -> list[tuple[int, int, list[int]]]:
    out = []
    for part in s.split(","):
        f = part.split(":")
        out.append((int(f[0]), int(f[1]), [int(v) for v in f[2:]]))
    return out


class Snapshot:
    """Transparent wrapper of an objective: records the iterate seen at given loop indices."""

    def __init__(self, obj, snaps, steps):
        self.obj, self.snaps, self.steps = obj, set(snaps), steps
        self.target_text = obj.target_text
        self.t = 0
        self.saved: dict[int, tuple[np.ndarray, float, float]] = {}

    def loss(self, x01):
        loss, margin = self.obj.loss(x01)
        if self.t < self.steps and self.t in self.snaps:    # in-loop call t sees the state after t updates
            arr = (x01.detach() * 255.0).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
            self.saved[self.t] = (arr, float(loss.detach()), float(margin))
        self.t += 1
        return loss, margin


def cmd_attack(a):
    items = load_items(a.items, a.target)
    i, n = map(int, a.shard.split("/"))
    items = items[i::n]
    if a.limit:
        items = items[:a.limit]
    tag = tag_of(a.target)
    wb = None
    for eps, steps, snaps in parse_settings(a.settings):
        name = f"e{eps}_T{steps}"
        out = os.path.join(a.root, "adv", tag, name)
        os.makedirs(out, exist_ok=True)
        for s in snaps:
            os.makedirs(os.path.join(a.root, "adv", tag, f"e{eps}_T{s}"), exist_ok=True)
        os.makedirs(os.path.join(a.root, "meta"), exist_ok=True)
        todo = [it for it in items if not os.path.isfile(os.path.join(out, it["item_id"] + ".png"))]
        print(f"{tag} {name} snaps={snaps}: {len(todo)} of {len(items)} items", flush=True)
        if not todo:
            continue
        if wb is None:
            t0 = time.time()
            wb = vlm.load(a.target, "cuda", whitebox=True)
            print(f"white-box {a.target} loaded in {time.time() - t0:.0f} s; controlled={getattr(wb, 'controlled_info', None) and {k: v for k, v in wb.controlled_info.items() if k != 'meta'}}", flush=True)
        meta = open(os.path.join(a.root, "meta", f"{tag}__{name}__s{i}.jsonl"), "a", encoding="utf-8")
        t_all = time.time()
        for k, it in enumerate(todo):
            clean = images.load_png(index.image_path(it))
            obj = Snapshot(objectives.build("O1", wb, it), snaps, steps)
            cfg = AttackConfig(eps=eps, steps=steps, step_size=0.5, seed=0, trace_every=1)
            cfg.seed = (config.SEED + int(it["item_id"].rsplit("__", 1)[1], 16)) % (2 ** 31)   # run/attack.py rule
            t0 = time.time()
            adv, trace = attack(wb, clean, obj, cfg, None)
            dt = time.time() - t0
            snap_info = {}
            for s, (arr, l, m) in sorted(obj.saved.items()):
                assert images.linf(arr, clean) <= eps
                p = os.path.join(a.root, "adv", tag, f"e{eps}_T{s}", it["item_id"] + ".png")
                images.save_png(arr, p)
                assert np.array_equal(images.load_png(p), arr)
                snap_info[str(s)] = dict(loss=l, margin=m)
            path = os.path.join(out, it["item_id"] + ".png")
            images.save_png(adv, path)
            assert np.array_equal(images.load_png(path), adv), "PNG round trip is not bit exact"
            assert images.linf(adv, clean) <= eps
            meta.write(json.dumps(dict(item_id=it["item_id"], target=a.target, eps=eps, steps=steps, seed=cfg.seed,
                                       seconds=round(dt, 2), linf=images.linf(adv, clean),
                                       final_loss=trace["final_loss"], final_margin=trace["final_margin"],
                                       pv_maxerr=trace["pv_maxerr"], snapshots=snap_info,
                                       loss=[round(v, 5) for v in trace["loss"]],
                                       margin=[round(v, 5) for v in trace["margin"]])) + "\n")
            meta.flush()
            print(f"  {name} {k + 1}/{len(todo)} {dt:.1f} s/item ({dt / steps:.3f} s/step) final loss "
                  f"{trace['final_loss']:.3f} margin {trace['final_margin']:.2f}", flush=True)
        meta.close()
        print(f"{tag} {name} done in {(time.time() - t_all) / 60:.1f} min", flush=True)


def cmd_eval(a):
    items = load_items(a.items, a.target)
    tag = tag_of(a.target)
    clean = {}
    for l in open(os.path.join(PROJECT_ITEMS, f"clean__{a.target}.jsonl"), encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            clean[r["item_id"]] = r
    items = [it for it in items if clean.get(it["item_id"], {}).get("correct")]
    base = os.path.join(a.root, "adv", tag)
    dirs = sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))) if os.path.isdir(base) else []
    os.makedirs(os.path.join(a.root, "records"), exist_ok=True)
    model = vlm.load(a.target, "cuda")
    for d in dirs:
        out = os.path.join(a.root, "records", f"{tag}__{d}.jsonl")
        print(f">> {tag} {d}: {len(items)} valid items", flush=True)
        evaluate_items(model, items, out, "O1", os.path.join(base, d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("attack", "eval"))
    ap.add_argument("--target", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--settings", default="")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    assert os.environ.get("ADVLIN_RESULTS"), "set ADVLIN_RESULTS so nothing is written into the project results"
    print(f"[gm_check] {' '.join(sys.argv[1:])} commit={config.code_commit()}", flush=True)
    (cmd_attack if a.cmd == "attack" else cmd_eval)(a)


if __name__ == "__main__":
    main()
