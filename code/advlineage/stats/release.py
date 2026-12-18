"""Freeze results into a release that the paper reads (master prompt section 7).

    python -m advlineage.stats.release <release_id> [--dest <paper results/release dir>]

Copies every summary / drift / sensitivity / functional file and every item record from results/raw* and
results/items into <dest>/<release_id>/, validates the cell summaries, writes MANIFEST.json (sha256 per file)
and hard_kin.json (kin targets whose PGD inheritance rate is below 0.8, protocol section 6). The records of an
excluded target (zoo.EXCLUDED_TARGETS) are copied as evidence and named in MANIFEST.json, but enter no number.
A release directory is never overwritten.
"""
from __future__ import annotations

import collections
import glob
import hashlib
import json
import os
import shutil
import sys

from .. import config
from ..eval import records
from ..models import zoo

DEFAULT_DEST = "/path/to/paper/results/release"
HARD_KIN_IR = 0.8


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect() -> list[tuple[str, str]]:
    """(source path, relative path inside the release)."""
    out = []
    for sub in ("raw", "raw_a100", "raw_t4"):
        for p in sorted(glob.glob(os.path.join(config.ROOT, "results", sub, "*"))):
            if os.path.isfile(p):
                out.append((p, os.path.join("raw", os.path.basename(p))))
    for p in sorted(glob.glob(os.path.join(config.ROOT, "results", "items", "*.jsonl"))):
        out.append((p, os.path.join("items", os.path.basename(p))))
    for p in sorted(glob.glob(os.path.join(config.ROOT, "data_index", "selected", "*.json"))):
        out.append((p, os.path.join("selected", os.path.basename(p))))
    return out


def hard_kin(summaries: list[dict]) -> dict:
    out = {}
    for r in summaries:
        # E4's drift points and E8's defences are rung R2 too, and H3 is about real kin models (protocol section 6)
        if r["method"] != "pgd" or r["dataset"] != "all" or r["rung"] not in ("R1", "R2", "R3"):
            continue
        if zoo.target_kind(r["victim_model"]) != "model" or zoo.excluded_reason(r["victim_model"]):
            continue
        ir = r["metrics"]["ir"]
        if ir.get("reported") and ir["ir"] < HARD_KIN_IR:
            key = f"{r['source_model']}|{r['objective']}|e{r['epsilon']}"
            out.setdefault(key, []).append(dict(target=r["victim_model"], rung=r["rung"], ir=ir["ir"]))
    return out


def make(release_id: str, dest: str = DEFAULT_DEST) -> str:
    root = os.path.join(dest, release_id)
    if os.path.exists(root):
        raise SystemExit(f"{root} exists; a release is never overwritten (choose a new id)")
    files = collect()
    seen, manifest, summaries, problems = {}, [], [], []
    for src, rel in files:
        if rel in seen:
            problems.append(f"duplicate file name across result folders: {rel}")
            continue
        seen[rel] = src
        if rel.startswith("raw" + os.sep) and records.is_cell_summary(rel):
            rec = json.load(open(src))
            missing = records.check_summary(rec)
            if missing:
                problems.append(f"{rel}: missing fields {missing}")
            else:
                summaries.append(rec)
    if problems:
        raise SystemExit("release aborted:\n  " + "\n  ".join(problems))
    for rel, src in seen.items():
        dst = os.path.join(root, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        manifest.append(dict(path=rel.replace(os.sep, "/"), sha256=sha256(dst), bytes=os.path.getsize(dst)))
    json.dump(hard_kin(summaries), open(os.path.join(root, "hard_kin.json"), "w"), indent=1)
    commits = sorted({r.get("code_commit") for r in summaries})
    # The commit that computed a summary is not the one that produced the records under it. Before px_push began
    # writing DEPLOYED_COMMIT (LVLM3 be68cab) a run on the cluster recorded no commit at all, so a release naming
    # only the summarising code would read as if everything in it were traceable to that code.
    run_commits = collections.Counter((r.get("config") or {}).get("code_commit") or "unknown" for r in summaries)
    # the records of an excluded target are copied as evidence but enter no reported number, so the manifest names
    # them and why (zoo.EXCLUDED_TARGETS)
    excluded = {t: zoo.excluded_reason(t) for t in sorted({r["victim_model"] for r in summaries})
                if zoo.excluded_reason(t)}
    json.dump(dict(release_id=release_id, n_files=len(manifest), n_summaries=len(summaries), code_commits=commits,
                   run_code_commits=dict(sorted(run_commits.items())),
                   excluded_targets=excluded, files=manifest, **records.stamp()),
              open(os.path.join(root, "MANIFEST.json"), "w"), indent=1)
    return root


def verify(root: str) -> list[str]:
    man = json.load(open(os.path.join(root, "MANIFEST.json")))
    return [f["path"] for f in man["files"] if not os.path.isfile(os.path.join(root, f["path"])) or sha256(os.path.join(root, f["path"])) != f["sha256"]]


if __name__ == "__main__":
    rid = sys.argv[1]
    dest = sys.argv[sys.argv.index("--dest") + 1] if "--dest" in sys.argv else DEFAULT_DEST
    r = make(rid, dest)
    print("release written to", r, "| integrity problems:", verify(r))
