"""Re-apply the answer parser to stored raw outputs (no model needed) after a parser change.

    python -m advlineage.run.rejudge [file.jsonl ...]        default: every file under results/items

The raw `output` and `hit_max` fields are kept; `parsed`, `parse_failed`, `success`, `correct` are recomputed.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

from .. import config
from ..data import datasets, index
from ..eval import parse
from ..models import vlm, zoo


def rejudge(path: str, items: dict) -> tuple[int, int]:
    name = os.path.basename(path)[:-6]
    parts = name.split("__")
    if parts[0] == "clean":
        objective, target = "clean", "__".join(parts[1:])
    else:
        objective, target = re.match(r"^(\w+)_e\d+$", parts[3]).group(1), parts[4]
    key = zoo.parse_target(target.replace("+", ":"))["key"]
    style = vlm.profile(key)["style"]
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    changed = 0
    for r in rows:
        it = items.get(r["item_id"])
        if it is None or objective == "probe":
            continue
        j = parse.judge(it, r["output"], objective, style, hit_max=r.get("hit_max", False))
        new = dict(parsed=j["parsed"], parse_failed=j["parse_failed"], success=j["success"], correct=j["correct"])
        if any(r.get(k) != v for k, v in new.items()):
            changed += 1
        r.update(new)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows), changed


def main(argv):
    files = argv or sorted(glob.glob(os.path.join(config.ROOT, "results", "items", "*.jsonl")))
    items = {it["item_id"]: it for ds in datasets.READERS for it in index.load(ds)}
    for p in files:
        n, c = rejudge(p, items)
        print(f"{os.path.basename(p)}: {n} records, {c} changed")


if __name__ == "__main__":
    main(sys.argv[1:])
