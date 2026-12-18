"""File-level evaluation: the target reads PNG files through its official processor and generates freely.

Clean images (all candidates of a split, needed for sources; or only the items selected for a source):
    python -m advlineage.run.evaluate --target T --clean --split test [--datasets a,b] [--selected-for S]
Adversarial files of one cell:
    python -m advlineage.run.evaluate --target T --exp E1 --method pgd --source S --objective O1 --eps 4 --split test

Resumable (items already in the output file are skipped). `--shard i/n` splits the item list across processes.
"""
from __future__ import annotations

import argparse
import os
import time

import torch

from ..data import datasets, index
from ..eval import parse, records
from ..models import vlm
from . import select

O3_TOKENS = 96


def _items(a) -> list[dict]:
    if a.selected_for or not a.clean:
        sel = select.load_selected(a.selected_for or a.source, a.split)
        ids = {i for ids in sel["pools"].values() for i in ids}
        items = [it for ds in datasets.READERS for it in index.load(ds, a.split) if it["item_id"] in ids]
    else:
        names = a.datasets.split(",") if a.datasets else list(datasets.READERS)
        items = index.load_many(names, a.split)
    if a.objective and not a.clean:
        from ..attacks import objectives
        items = [it for it in items if objectives.applicable(a.objective, it)]
    if getattr(a, "items_file", None):
        import json as _json
        with open(a.items_file, encoding="utf-8") as fh:
            keep = set(_json.load(fh)["item_id" + "s"])
        items = [it for it in items if it["item_id"] in keep]
    items.sort(key=lambda r: r["item_id"])
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        items = items[i::n]
    return items[:a.limit] if a.limit else items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--exp")
    ap.add_argument("--method")
    ap.add_argument("--source")
    ap.add_argument("--objective")
    ap.add_argument("--eps", type=int)
    ap.add_argument("--split", default="test")
    ap.add_argument("--datasets")
    ap.add_argument("--selected-for")
    ap.add_argument("--items-file", help="JSON file with an item_ids list; keeps only those items")
    ap.add_argument("--shard")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    items = _items(a)
    if a.clean:
        out_path, objective, src_dir = records.clean_path(a.target), "clean", None
    else:
        out_path = records.items_path(a.exp, a.method, a.source, a.objective, a.eps, a.target)
        objective = a.objective
        src_dir = records.adv_dir(a.exp, a.method, a.source, a.objective, a.eps)
    w = records.Appender(out_path)
    todo = [it for it in items if not w.has(it["item_id"])]
    w.close()
    print(f"{a.target}: {len(todo)} of {len(items)} items to evaluate -> {out_path}", flush=True)
    if not todo:
        return
    model = vlm.load(a.target, a.device)
    evaluate_items(model, todo, out_path, objective, src_dir)


def evaluate_items(model, items: list[dict], out_path: str, objective: str, src_dir: str | None,
                   skip: set[str] | None = None) -> dict:
    """Generate and judge `items` with a loaded model; append to out_path (items already there are skipped).
    src_dir None = clean images. `skip` = item ids not to evaluate (e.g. invalid for this target)."""
    w = records.Appender(out_path)
    todo = [it for it in items if not w.has(it["item_id"]) and not (skip and it["item_id"] in skip)]
    t0 = time.time()
    missing = done = 0
    for it in todo:
        path = index.image_path(it) if src_dir is None else os.path.join(src_dir, it["item_id"] + ".png")
        if not os.path.isfile(path):
            missing += 1
            continue
        # protocol §3: non-reasoning budget 64 tokens, 96 for the describe prompt (O3); reasoning budgets are larger
        mnt = O3_TOKENS if it["kind"] == "describe" and model.max_new_tokens < O3_TOKENS else None
        text, hit_max = model.generate_file(path, model.user_text(it), mnt)
        j = parse.judge(it, text, objective, model.style, hit_max=hit_max)
        w.write(dict(item_id=it["item_id"], dataset=it["dataset"], pool=it["pool"], output=text, hit_max=hit_max,
                     parsed=j["parsed"], parse_failed=j["parse_failed"], success=j["success"], correct=j["correct"]))
        done += 1
        if done % 25 == 0:
            print(f"  {done}/{len(todo)}  {(time.time() - t0) / done:.2f} s/item", flush=True)
    w.close()
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
    rate = (time.time() - t0) / max(1, done)
    print(f"done: {done} evaluated, {missing} files missing, peak VRAM {peak:.1f} GB, {rate:.2f} s/item", flush=True)
    return dict(evaluated=done, missing=missing, s_per_item=rate)


if __name__ == "__main__":
    main()
