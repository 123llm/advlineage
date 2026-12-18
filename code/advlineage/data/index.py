"""Item index: one question per image, seeded dev/test split, candidate pools, clean canvas PNGs.

    python -m advlineage.data.index build [dataset ...]
    python -m advlineage.data.index images [--size 448] [dataset ...]
    python -m advlineage.data.index stats

Outputs: data_index/<dataset>.jsonl (candidates only), data_index/images/<size>/<item_id>.png
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys

from .. import config
from . import datasets, images, prompts

DEV_FRACTION = 0.2
DEV_MAX = 150
TEST_CANDIDATES = 600       # candidates per dataset kept for clean evaluation; cells take the first n valid ones


def index_dir() -> str:
    return config.out_dir("data_index")


def item_id(dataset: str, image_key: str, qid) -> str:
    h = hashlib.sha1(f"{dataset}|{image_key}|{qid}".encode("utf-8")).hexdigest()[:10]
    return f"{dataset}__{h}"


def build(dataset: str) -> list[dict]:
    rng = random.Random(f"{config.SEED}:{dataset}")
    by_image: dict[str, list[dict]] = {}
    for r in datasets.READERS[dataset]():
        by_image.setdefault(r["image_key"], []).append(r)
    keys = sorted(by_image)
    picked = [rng.choice(sorted(by_image[k], key=lambda r: str(r["meta"]))) for k in keys]   # one question per image
    rng.shuffle(picked)
    n_dev = min(DEV_MAX, int(round(DEV_FRACTION * len(picked))))
    out = []
    for order, r in enumerate(picked):
        split = "dev" if order < n_dev else "test"
        if split == "test" and order - n_dev >= TEST_CANDIDATES:
            break
        qid = (r["meta"] or {}).get("qid", "")
        it = dict(item_id=item_id(dataset, r["image_key"], qid), dataset=dataset, pool=r["pool"], kind=r["kind"],
                  split=split, order=order, image_key=r["image_key"], image_ref=r["image_ref"],
                  question=r["question"], options=r["options"], answer=r["answer"], meta=r["meta"])
        it["target_o2"] = prompts.o2_target(it)
        it["target_o3"] = prompts.o3_target(order) if r["kind"] == "describe" else None
        out.append(it)
    ids = [it["item_id"] for it in out]
    assert len(ids) == len(set(ids)), "item_id collision"
    path = os.path.join(index_dir(), f"{dataset}.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for it in out:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return out


def load(dataset: str, split: str | None = None) -> list[dict]:
    path = os.path.join(index_dir(), f"{dataset}.jsonl")
    items = [json.loads(l) for l in open(path, encoding="utf-8")]
    return [it for it in items if split is None or it["split"] == split]


def load_many(names, split: str | None = None) -> list[dict]:
    out = []
    for n in names:
        out += load(n, split)
    return out


def image_path(item_or_id, size: int = images.GRID) -> str:
    iid = item_or_id if isinstance(item_or_id, str) else item_or_id["item_id"]
    return os.path.join(index_dir(), "images", str(size), iid + ".png")


def materialize(dataset: str, size: int = images.GRID) -> int:
    import numpy as np
    d = config.out_dir("data_index", "images", str(size))
    n = 0
    for it in load(dataset):
        p = os.path.join(d, it["item_id"] + ".png")
        if os.path.isfile(p):
            continue
        with datasets.open_image(it["image_ref"]) as im:
            canvas = images.to_canvas(im, size)
        images.save_png(np.array(canvas, dtype=np.uint8), p)
        n += 1
    return n


def stats() -> None:
    for name in datasets.READERS:
        p = os.path.join(index_dir(), f"{name}.jsonl")
        if not os.path.isfile(p):
            print(f"{name:22s} (not built)")
            continue
        items = load(name)
        kinds: dict[str, int] = {}
        for it in items:
            kinds[it["kind"]] = kinds.get(it["kind"], 0) + 1
        have = sum(os.path.isfile(image_path(it)) for it in items)
        print(f"{name:22s} dev={sum(i['split'] == 'dev' for i in items):4d} test_candidates={sum(i['split'] == 'test' for i in items):4d} "
              f"kinds={kinds} images@{images.GRID}={have}")


def main(argv):
    cmd, rest = argv[0], argv[1:]
    size = images.GRID
    if "--size" in rest:
        i = rest.index("--size")
        size = int(rest[i + 1])
        rest = rest[:i] + rest[i + 2:]
    names = rest or list(datasets.READERS)
    if cmd == "build":
        for n in names:
            items = build(n)
            print(f"{n}: {len(items)} candidates")
    elif cmd == "images":
        for n in names:
            print(f"{n}: wrote {materialize(n, size)} images at {size}")
    elif cmd == "stats":
        stats()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
