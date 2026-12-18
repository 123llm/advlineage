"""Freeze the items of a source model: the first valid candidates of each dataset in the seeded order.

    python -m advlineage.run.select --source <target_id> --split dev|test [--n-general 150 --n-rs 100 --n-caption 100]

Validity (protocol section 3): question items must be answered correctly by the source on the clean image
(results/items/clean__{source}.jsonl must exist); caption items must not already contain their target sentence.
Output: data_index/selected/{source}__{split}.json  (never rewritten once it exists, unless --force)
"""
from __future__ import annotations

import argparse
import json
import os

from .. import config
from ..data import index
from ..eval import parse, records

QUOTA = {   # share of each pool per dataset; shortfalls go to the first dataset of the pool
    "general": [("mme_realworld_lite", 60), ("mathvista", 40), ("hr_bench", 25), ("vstar", 25)],
    "rs": [("vrsbench", 50), ("earthvqa", 35), ("rsvqa_lr", 15)],
    "caption": [("refcoco", 60), ("rsicd", 40)],
}
DEV_SCALE = 0.4      # dev selections are smaller: 60 + 40 + 40 items by default


def selected_path(source: str, split: str) -> str:
    return os.path.join(config.out_dir("data_index", "selected"), f"{records.safe(source)}__{split}.json")


def load_selected(source: str, split: str) -> dict:
    return json.load(open(selected_path(source, split), encoding="utf-8"))


def select(source: str, split: str, n: dict[str, int]) -> dict:
    clean = records.by_item(records.clean_path(source))
    out = dict(source=source, split=split, pools={}, counts={}, clean_file=records.clean_path(source))
    for pool, quota in QUOTA.items():
        total = sum(q for _, q in quota)
        want = {ds: int(round(n[pool] * q / total)) for ds, q in quota}
        want[quota[0][0]] += n[pool] - sum(want.values())
        chosen, short = [], 0
        valid_by_ds = {}
        for ds, _ in quota:
            valid = []
            for it in sorted(index.load(ds, split), key=lambda r: r["order"]):
                if it["kind"] == "describe":
                    c = clean.get(it["item_id"])
                    ok = c is not None and parse.normalize(it["target_o3"]) not in parse.normalize(c["output"])
                else:
                    c = clean.get(it["item_id"])
                    ok = c is not None and bool(c.get("correct"))
                if ok:
                    valid.append(it["item_id"])
            valid_by_ds[ds] = valid
        for ds, _ in quota:
            take = valid_by_ds[ds][:want[ds]]
            short += want[ds] - len(take)
            chosen += take
            out["counts"][ds] = dict(valid=len(valid_by_ds[ds]), taken=len(take), wanted=want[ds])
        for ds, _ in quota:                      # redistribute shortfalls in quota order
            if short <= 0:
                break
            extra = [i for i in valid_by_ds[ds] if i not in chosen][:short]
            chosen += extra
            short -= len(extra)
            out["counts"][ds]["taken"] += len(extra)
        out["pools"][pool] = chosen
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-general", type=int)
    ap.add_argument("--n-rs", type=int)
    ap.add_argument("--n-caption", type=int)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    scale = DEV_SCALE if a.split == "dev" else 1.0
    n = dict(general=a.n_general or int(150 * scale), rs=a.n_rs or int(100 * scale), caption=a.n_caption or int(100 * scale))
    p = selected_path(a.source, a.split)
    if os.path.isfile(p) and not a.force:
        raise SystemExit(f"{p} exists; the selection is frozen (use --force only before any attack was run)")
    sel = select(a.source, a.split, n)
    sel.update(records.stamp(), requested=n)
    json.dump(sel, open(p, "w", encoding="utf-8"), indent=1)
    for pool, ids in sel["pools"].items():
        print(f"{pool}: {len(ids)} / {n[pool]}")
    print(json.dumps(sel["counts"], indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
