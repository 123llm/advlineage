"""Freeze the item panel for the natural-error unit (paper Section 7.4: errors found, not made).

    bash scripts/py.sh scripts/natural/make_panel.py

Draws a fixed sample of the test-split question-answering candidates, stratified by dataset in proportion to the
candidate counts, with the project seed. Every model of the unit is evaluated on exactly these items, so the
reference's wrong set and each target's responses come from one common population.

Writes configs/natural_panel.json. Running it again reproduces the same file.
"""
from __future__ import annotations

import json
import os
import random

from advlineage import config
from advlineage.data import datasets, index

N = 1000
CAPTION = ("refcoco", "rsicd")          # no single correct wording, so no notion of a natural error
SPLIT = "test"


def main():
    names = [n for n in datasets.READERS if n not in CAPTION]
    items = index.load_many(names, SPLIT)
    by_ds = {}
    for it in items:
        by_ds.setdefault(it["dataset"], []).append(it["item_id"])
    total = sum(len(v) for v in by_ds.values())

    rng = random.Random(config.SEED)
    quota, chosen = {}, {}
    # proportional allocation, largest remainder, so the quotas sum to exactly N
    raw = {d: N * len(v) / total for d, v in by_ds.items()}
    for d in by_ds:
        quota[d] = int(raw[d])
    for d, _ in sorted(((d, raw[d] - quota[d]) for d in by_ds), key=lambda t: -t[1])[:N - sum(quota.values())]:
        quota[d] += 1
    for d in sorted(by_ds):
        ids = sorted(by_ds[d])
        rng.shuffle(ids)
        chosen[d] = sorted(ids[:quota[d]])

    out = dict(
        name="natural_panel_v1",
        purpose="clean responses on a common item panel, to measure whether a reference's own errors recur",
        split=SPLIT,
        seed=config.SEED,
        n=sum(len(v) for v in chosen.values()),
        candidates=total,
        datasets={d: dict(candidates=len(by_ds[d]), drawn=len(chosen[d])) for d in sorted(by_ds)},
        item_ids=[i for d in sorted(chosen) for i in chosen[d]],
    )
    path = os.path.join(config.ROOT, "configs", "natural_panel.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"{out['n']} items from {total} candidates -> {path}")
    for d in sorted(chosen):
        print(f"  {d:22s} {len(chosen[d]):4d} of {len(by_ds[d])}")


if __name__ == "__main__":
    main()
