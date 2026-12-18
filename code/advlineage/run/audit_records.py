"""Which generations of the S12 plan are still missing (read-only; S18 acceptance).

    PX_DRYRUN=/tmp/plan.txt bash scripts/px/server/submit.sh B      # and Bfix, A, rest, E4fix
    bash scripts/py.sh -m advlineage.run.audit_records /tmp/plan.txt

The plan file holds one line per job, "name<TAB>sbatch arguments", so the evaluation jobs of every phase are the
single source of truth for what the matrix contains. For each `eval.sbatch <cells> <source> <nproc> <target>...`
line this reports, per target, the clean records still missing and -- per cell -- the records missing among the
items that are valid for that target (protocol section 3: evaluate_many skips invalid items, and summarize.py
counts only valid ones, so a missing invalid item is not a gap). Adversarial files that were never generated are
reported as "no adv dir" instead of as missing records.

A target whose clean answers are degenerate (empty or unparsable) has no valid items at all, so no record is
expected of it and the gap count stays zero while every cell on it is in fact empty: internvl25_8b was found
that way (its remote InternLM2 code is written against the tuple cache of transformers 4.3x and returns noise
under 5.14). Such a target is therefore reported on its own line, as DEGENERATE. One already excluded from the
reported numbers (zoo.EXCLUDED_TARGETS) is expected and only noted; any other fails the exit status.
"""
from __future__ import annotations

import os
import sys

from ..attacks import objectives
from ..data import datasets, index
from ..eval import records
from ..models import zoo
from .select import load_selected
from .summarize import _valid


def read_plan(path: str) -> list[tuple[str, str, list[str]]]:
    jobs = []
    for line in open(path, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t", 1)
        if len(parts) != 2 or "eval.sbatch" not in parts[1]:
            continue
        a = parts[1].split()
        i = next(k for k, t in enumerate(a) if t.endswith("eval.sbatch"))
        cells, source, _nproc, targets = a[i + 1], a[i + 2], a[i + 3], a[i + 4:]
        jobs.append((cells, source, targets))
    return jobs


def items_of(source: str, split: str = "test"):
    sel = load_selected(source, split)
    ids = {i for v in sel["pools"].values() for i in v}
    return sorted((it for ds in datasets.READERS for it in index.load(ds, split) if it["item_id"] in ids),
                  key=lambda r: r["item_id"])


def main() -> int:
    plan = read_plan(sys.argv[1])
    cache: dict[str, list] = {}
    seen: set[tuple[str, str, str]] = set()
    degenerate: list[str] = []       # degenerate and not excluded: a breakage nobody has accounted for yet
    known_bad: list[str] = []
    total_missing = 0
    for cells, source, targets in plan:
        cell_list = []
        for line in open(cells, encoding="utf-8"):
            line = line.split("#", 1)[0].strip()
            if line:
                exp, method, objective, eps = line.split()
                cell_list.append((exp, method, objective, int(eps)))
        if source not in cache:
            cache[source] = items_of(source)
        items = cache[source]
        for target in targets:
            key = (cells, source, target)
            if key in seen:
                continue
            seen.add(key)
            clean = records.by_item(records.clean_path(target))
            miss_clean = sum(it["item_id"] not in clean for it in items)
            # a target that answers nothing correctly and parses nothing is broken, not merely weak
            answered = [r for r in clean.values() if r.get("correct") is not None]
            n_correct = sum(bool(r.get("correct")) for r in answered)
            n_parsed = sum(not r.get("parse_failed") for r in clean.values())
            if clean and not miss_clean and n_correct == 0 and n_parsed <= 0.1 * len(clean):
                excluded = zoo.excluded_reason(target)
                (known_bad if excluded else degenerate).append(target)
                print(f"{source} -> {target} ({os.path.basename(cells)}) DEGENERATE"
                      f"{' (excluded)' if excluded else ''}: {len(clean)} clean records, {n_correct} correct, "
                      f"{n_parsed} parsed -- no item is valid for this target, so every cell on it is empty")
            gaps, nodir = [], []
            for exp, method, objective, eps in cell_list:
                src_dir = records.adv_dir(exp, method, source, objective, eps)
                app = [it for it in items if objectives.applicable(objective, it)]
                valid = [it for it in app if it["item_id"] in clean and _valid(it, clean[it["item_id"]], objective)]
                if not os.path.isdir(src_dir):
                    nodir.append(f"{method}/{objective}/e{eps}")
                    continue
                have = records.by_item(records.items_path(exp, method, source, objective, eps, target))
                m = sum(it["item_id"] not in have for it in valid)
                if m:
                    gaps.append(f"{method}/{objective}/e{eps}:{m}/{len(valid)}")
            total_missing += miss_clean + sum(int(g.split(":")[1].split("/")[0]) for g in gaps)
            if miss_clean or gaps:
                note = f" [no adv dir: {len(nodir)} cells]" if nodir else ""
                print(f"{source} -> {target} ({os.path.basename(cells)})"
                      f" clean missing {miss_clean}/{len(items)}; " + (", ".join(gaps) or "cells complete") + note)
    def names(xs):
        return f"{len(set(xs))} ({', '.join(sorted(set(xs)))})"
    print(f"\n{len(seen)} (cells, source, target) units checked; {total_missing} generations missing"
          + (f"; excluded degenerate target(s): {names(known_bad)}" if known_bad else "")
          + (f"; UNEXPECTED degenerate target(s): {names(degenerate)}" if degenerate else ""))
    return 1 if degenerate else 0


if __name__ == "__main__":
    raise SystemExit(main())
