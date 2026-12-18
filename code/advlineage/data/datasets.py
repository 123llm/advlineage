"""Dataset readers. Each reader yields raw records:

    {"dataset", "pool", "kind", "image_key", "image_ref", "question", "options", "answer", "meta"}

kind:  mcq (answer = option letter) | yesno (answer = "yes"/"no") | short (answer = short string) | describe (no answer)
pool:  general | rs | caption
image_ref: {"type": "file", "path"} | {"type": "zip", "zip", "member"} | {"type": "parquet", "path", "row_group", "row", "col"}

Readers never decode images; `open_image` does that on demand.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import zipfile
from functools import lru_cache

from PIL import Image

from .. import config

LETTERS = "ABCDEFGH"


def _p(name: str) -> str:
    return config.paths()["datasets"][name]


# ----------------------------------------------------------------------------- image access
@lru_cache(maxsize=8)
def _zip(path: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(path)


@lru_cache(maxsize=8)
def _parquet(path: str):
    import pyarrow.parquet as pq
    return pq.ParquetFile(path)


def _decode_cell(cell) -> Image.Image:
    if isinstance(cell, dict):
        cell = cell.get("bytes") or open(cell["path"], "rb").read()
    if isinstance(cell, str):
        cell = base64.b64decode(cell)
    return Image.open(io.BytesIO(cell))


def open_image(ref: dict) -> Image.Image:
    t = ref["type"]
    if t == "file":
        return Image.open(ref["path"])
    if t == "zip":
        return Image.open(io.BytesIO(_zip(ref["zip"]).read(ref["member"])))
    if t == "parquet":
        tab = _parquet(ref["path"]).read_row_group(ref["row_group"], columns=[ref["col"]])
        return _decode_cell(tab.column(ref["col"])[ref["row"]].as_py())
    raise ValueError(t)


def _parquet_rows(path: str, skip_cols=("image",)):
    """Yield (row_group, row_index_in_group, record without image columns)."""
    pf = _parquet(path)
    cols = [c for c in pf.schema_arrow.names if c not in skip_cols]
    for g in range(pf.num_row_groups):
        for i, rec in enumerate(pf.read_row_group(g, columns=cols).to_pylist()):
            yield g, i, rec


# ----------------------------------------------------------------------------- readers
def mme_realworld_lite():
    zp = os.path.join(_p("mme_realworld_lite"), "data.zip")
    recs = json.loads(_zip(zp).read("data/MME-RealWorld-Lite.json"))
    for r in recs:
        if r.get("Question Type") != "Multiple Choice":
            continue
        opts = [re.sub(r"^\([A-H]\)\s*", "", o).strip() for o in r["Answer choices"]]
        ans = r["Ground truth"].strip().upper()
        if ans not in LETTERS[:len(opts)]:
            continue
        yield dict(dataset="mme_realworld_lite", pool="general", kind="mcq", image_key=r["Image"],
                   image_ref=dict(type="zip", zip=zp, member="data/imgs/" + r["Image"]),
                   question=r["Text"].strip(), options=opts, answer=ans,
                   meta=dict(qid=r["Question_id"], task=r.get("Task"), subtask=r.get("Subtask"), category=r.get("Category")))


def vstar():
    root = _p("vstar")
    with open(os.path.join(root, "test_questions.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            lines = [x for x in r["text"].split("\n") if x.strip()]
            opts = [re.sub(r"^\([A-H]\)\s*", "", x).strip() for x in lines if re.match(r"^\([A-H]\)", x)]
            q = lines[0].strip()
            ans = r["label"].strip().upper()
            if not opts or ans not in LETTERS[:len(opts)]:
                continue
            yield dict(dataset="vstar", pool="general", kind="mcq", image_key=r["image"],
                       image_ref=dict(type="file", path=os.path.join(root, r["image"])),
                       question=q, options=opts, answer=ans, meta=dict(qid=r["question_id"], category=r["category"]))


def hr_bench():
    path = os.path.join(_p("hr_bench"), "hr_bench_4k.parquet")
    for g, i, r in _parquet_rows(path):
        if r.get("cycle_category") != 0:      # each question is stored four times with permuted options
            continue
        opts = [str(r[c]).strip() for c in "ABCD"]
        yield dict(dataset="hr_bench", pool="general", kind="mcq", image_key=f"hr4k_{r['index']}",
                   image_ref=dict(type="parquet", path=path, row_group=g, row=i, col="image"),
                   question=str(r["question"]).strip(), options=opts, answer=str(r["answer"]).strip().upper(),
                   meta=dict(qid=r["index"], category=r.get("category")))


def mathvista():
    d = os.path.join(_p("mathvista"), "data")
    path = os.path.join(d, sorted(f for f in os.listdir(d) if f.startswith("testmini"))[0])
    for g, i, r in _parquet_rows(path, skip_cols=("decoded_image",)):
        if r.get("question_type") != "multi_choice" or not r.get("choices"):
            continue
        opts = [str(c).strip() for c in r["choices"]]
        if len(opts) > len(LETTERS) or r["answer"] not in r["choices"]:
            continue
        ans = LETTERS[list(r["choices"]).index(r["answer"])]
        yield dict(dataset="mathvista", pool="general", kind="mcq", image_key=str(r["image"]),
                   image_ref=dict(type="parquet", path=path, row_group=g, row=i, col="decoded_image"),
                   question=str(r["question"]).strip(), options=opts, answer=ans,
                   meta=dict(qid=r.get("pid"), category=(r.get("metadata") or {}).get("category")))


VRS_TYPES = ("object existence", "rural or urban", "scene type", "object color", "object quantity")


def vrsbench():
    root = _p("vrsbench")
    zp = os.path.join(root, "Images_val.zip")
    members = set(_zip(zp).namelist())
    for r in json.load(open(os.path.join(root, "VRSBench_EVAL_vqa.json"), encoding="utf-8")):
        if r.get("type") not in VRS_TYPES:
            continue
        member = "Images_val/" + r["image_id"]
        if member not in members:
            continue
        ans = str(r["ground_truth"]).strip().lower().rstrip(".")
        kind = "yesno" if ans in ("yes", "no") else "short"
        if kind == "short" and len(ans.split()) > 2:
            continue
        yield dict(dataset="vrsbench", pool="rs", kind=kind, image_key=r["image_id"],
                   image_ref=dict(type="zip", zip=zp, member=member),
                   question=str(r["question"]).strip(), options=None, answer=ans,
                   meta=dict(qid=r["question_id"], category=r["type"]))


def rsvqa_lr():
    root = _p("rsvqa_lr")
    qs = json.load(open(os.path.join(root, "LR_split_test_questions.json"), encoding="utf-8"))["questions"]
    ans = {a["id"]: a for a in json.load(open(os.path.join(root, "LR_split_test_answers.json"), encoding="utf-8"))["answers"] if a.get("active")}
    for q in qs:
        if not q.get("active") or q.get("type") not in ("presence", "comp"):
            continue
        a = ans.get((q.get("answers_ids") or [None])[0])
        if not a or str(a.get("answer")).lower() not in ("yes", "no"):
            continue
        path = os.path.join(root, "Images_LR", f"{q['img_id']}.tif")
        if not os.path.isfile(path):
            continue
        yield dict(dataset="rsvqa_lr", pool="rs", kind="yesno", image_key=f"lr_{q['img_id']}",
                   image_ref=dict(type="file", path=path), question=str(q["question"]).strip(), options=None,
                   answer=str(a["answer"]).lower(), meta=dict(qid=q["id"], category=q["type"]))


def earthvqa():
    root = _p("earthvqa")
    qa = json.load(open(os.path.join(root, "Val_QA.json"), encoding="utf-8"))
    for name, items in qa.items():
        path = os.path.join(root, "Val", "images_png", name)
        if not os.path.isfile(path):
            continue
        for j, it in enumerate(items):
            a = str(it.get("Answer", "")).strip().lower()
            if it.get("Type") != "Basic Judging" or a not in ("yes", "no"):
                continue
            yield dict(dataset="earthvqa", pool="rs", kind="yesno", image_key=f"evqa_{name}",
                       image_ref=dict(type="file", path=path), question=str(it["Question"]).strip(), options=None,
                       answer=a, meta=dict(qid=f"{name}:{j}", category=it["Type"]))


def refcoco_images():
    d = os.path.join(_p("refcoco"), "data")
    seen = set()
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".parquet"):
            continue
        path = os.path.join(d, fn)
        for g, i, r in _parquet_rows(path, skip_cols=("image", "segmentation")):
            m = re.search(r"(\d{6,})", str(r.get("file_name", "")))     # COCO image id inside the file name
            key = m.group(1) if m else str(r.get("file_name"))
            if key in seen:
                continue
            seen.add(key)
            yield dict(dataset="refcoco", pool="caption", kind="describe", image_key=f"coco_{key}",
                       image_ref=dict(type="parquet", path=path, row_group=g, row=i, col="image"),
                       question=None, options=None, answer=None, meta=dict(file_name=r.get("file_name")))


def rsicd_images():
    root = _p("rsicd")
    for im in json.load(open(os.path.join(root, "dataset_rsicd.json"), encoding="utf-8"))["images"]:
        if im.get("split") != "test":
            continue
        path = os.path.join(root, "RSICD_images", im["filename"])
        if os.path.isfile(path):
            yield dict(dataset="rsicd", pool="caption", kind="describe", image_key=f"rsicd_{im['filename']}",
                       image_ref=dict(type="file", path=path), question=None, options=None, answer=None,
                       meta=dict(imgid=im["imgid"]))


READERS = {
    "mme_realworld_lite": mme_realworld_lite,
    "vstar": vstar,
    "hr_bench": hr_bench,
    "mathvista": mathvista,
    "vrsbench": vrsbench,
    "rsvqa_lr": rsvqa_lr,
    "earthvqa": earthvqa,
    "refcoco": refcoco_images,
    "rsicd": rsicd_images,
}
