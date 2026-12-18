"""Evaluate many cells on one target with a single model load (S12).

    python -m advlineage.run.evaluate_many --target T --source S --split test --cells cells.txt [--shard i/n]

cells.txt: one cell per line, "exp method objective eps" (blank lines and # comments ignored).
The target's clean records for the source's selected items are produced first. Adversarial files of an item are
evaluated only when the item is valid for this target (protocol §3: clean answer correct for question items; clean
caption without the target sentence for caption items) -- invalid items enter no metric (run/summarize.py uses only
valid items), so skipping them changes no number. Resumable: items already in a record file are skipped.
"""
from __future__ import annotations

import argparse
import os
import time

from ..attacks import objectives
from ..data import datasets, index
from ..eval import records
from ..models import vlm
from . import select
from .evaluate import evaluate_items
from .summarize import _valid


def read_cells(path: str) -> list[tuple[str, str, str, int]]:
    cells = []
    for line in open(path, encoding="utf-8"):
        line = line.split("#", 1)[0].strip()
        if line:
            exp, method, objective, eps = line.split()
            cells.append((exp, method, objective, int(eps)))
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--cells", required=True)
    ap.add_argument("--shard", help="i/n: evaluate every n-th item, for several processes on one target")
    ap.add_argument("--no-skip-invalid", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    sel = select.load_selected(a.source, a.split)
    ids = {i for v in sel["pools"].values() for i in v}
    items = sorted((it for ds in datasets.READERS for it in index.load(ds, a.split) if it["item_id"] in ids),
                   key=lambda r: r["item_id"])
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        items = items[i::n]
    cells = read_cells(a.cells)

    # nothing to do? avoid loading the model
    clean_have = records.by_item(records.clean_path(a.target))
    pending = sum(it["item_id"] not in clean_have for it in items)
    for exp, method, objective, eps in cells:
        have = records.by_item(records.items_path(exp, method, a.source, objective, eps, a.target))
        pending += sum(it["item_id"] not in have for it in items if objectives.applicable(objective, it))
    print(f"{a.target}: {len(cells)} cells, {len(items)} items, up to {pending} generations pending", flush=True)
    if not pending:
        return

    t0 = time.time()
    model = vlm.load(a.target, a.device)
    print(f"model loaded in {time.time() - t0:.0f} s", flush=True)
    print(">> clean", flush=True)
    evaluate_items(model, items, records.clean_path(a.target), "clean", None)
    clean = records.by_item(records.clean_path(a.target))
    for exp, method, objective, eps in cells:
        app = [it for it in items if objectives.applicable(objective, it)]
        skip = set() if a.no_skip_invalid else {it["item_id"] for it in app
                                                if not _valid(it, clean.get(it["item_id"]), objective)}
        out = records.items_path(exp, method, a.source, objective, eps, a.target)
        src_dir = records.adv_dir(exp, method, a.source, objective, eps)
        if not os.path.isdir(src_dir):
            print(f">> {exp} {method} {objective} e{eps}: no adversarial directory, skipped", flush=True)
            continue
        print(f">> {exp} {method} {objective} e{eps}: {len(app)} items, {len(skip)} invalid for the target", flush=True)
        evaluate_items(model, app, out, objective, src_dir, skip)
    print(f"all cells done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
