"""Merge item records produced under another account into this account's results/items.

    bash scripts/py.sh -m advlineage.run.merge_records <other results/items dir> [--apply]

The second cluster account (<account>) reads this account's models and adversarial images but writes its own
results tree, so the targets it evaluated have to come back here before summarize/release see them. Records are
append-only JSONL keyed by item_id, so a merge appends only the items this account does not have yet: nothing
already here is overwritten, and running the merge twice changes nothing. Without --apply it only reports.
"""
from __future__ import annotations

import argparse
import json
import os

from .. import config
from ..eval import records


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="the other account's results/items directory")
    ap.add_argument("--apply", action="store_true", help="write; without it, only report")
    a = ap.parse_args()

    dst_dir = config.out_dir("results", "items")
    if os.path.abspath(a.src) == os.path.abspath(dst_dir):
        print(f"source and destination are the same directory: {dst_dir}")
        return 2
    files = sorted(f for f in os.listdir(a.src) if f.endswith(".jsonl"))
    added_files = added_items = skipped = 0
    for name in files:
        src_by_item = records.by_item(os.path.join(a.src, name))   # last record per item, as readers see it
        dst_path = os.path.join(dst_dir, name)
        have = set(records.by_item(dst_path))
        new = [r for i, r in src_by_item.items() if i not in have]
        skipped += len(src_by_item) - len(new)
        if not new:
            continue
        added_files += 1
        added_items += len(new)
        print(f"{name}: +{len(new)} items (had {len(have)})")
        if a.apply:
            with open(dst_path, "a", encoding="utf-8") as f:
                for r in new:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n{len(files)} files read; {added_files} files {'updated' if a.apply else 'would change'}; "
          f"{added_items} items {'appended' if a.apply else 'to append'}; {skipped} already here")
    if not a.apply:
        print("dry run: pass --apply to write")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
