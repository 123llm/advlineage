"""Cell summaries from item records (master prompt section 7; protocol sections 3 and 6).

    python -m advlineage.run.summarize --all [--split test]
    python -m advlineage.run.summarize --exp E1 --method pgd --source S --objective O1 --eps 4 --target T [--split test]

For every cell and pool: ASR, net ASR (minus the uniform-noise control), inheritance rate with bootstrap
intervals, clean accuracy, parse-failure rate, sample counts.  Items are valid for a model when it answers the
clean image correctly (question items) or its clean caption does not contain the target sentence (caption items).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np

from .. import config
from ..attacks import objectives
from ..data import datasets, index
from ..eval import parse, records
from ..models import zoo
from ..stats import bootstrap as bs
from . import select

POOLS = ("general", "rs", "caption", "all")


def _valid(item: dict, clean: dict | None, objective: str) -> bool:
    if clean is None:
        return False
    if item["kind"] == "describe":
        return parse.normalize(item["target_o3"]) not in parse.normalize(clean.get("output", ""))
    return bool(clean.get("correct"))


def summarize(exp, method, source, objective, eps, target, split="test") -> list[dict]:
    sel = select.load_selected(source, split)
    items = {it["item_id"]: it for ds in datasets.READERS for it in index.load(ds, split)}
    src = records.by_item(records.items_path(exp, method, source, objective, eps, source))
    tgt = records.by_item(records.items_path(exp, method, source, objective, eps, target))
    noise = records.by_item(records.items_path(exp, "noise", source, objective, eps, target))
    clean_s, clean_t = records.by_item(records.clean_path(source)), records.by_item(records.clean_path(target))
    run_file = os.path.join(records.adv_dir(exp, method, source, objective, eps), "run.json")
    run = json.load(open(run_file)) if os.path.isfile(run_file) else {}
    out = []
    for pool in POOLS:
        ids = [i for p, v in sel["pools"].items() if pool in ("all", p) for i in v
               if i in items and objectives.applicable(objective, items[i])]
        if not ids:
            continue
        have = [i for i in ids if i in tgt]
        # No record for any applicable item: the cell was never measured, so every metric would be a bootstrap over
        # an empty slice (nan) and the file would still look like a result -- release.py copies what it finds and
        # does not filter. 1010 such files had accumulated by 2026-12-08: E7's probe cells, which no adversarial
        # pass is run on, and a target whose clean answers leave no item valid (D32). audit_records reports both
        # from the clean records, which is where that fact belongs.
        if not have:
            continue
        v_t = np.array([_valid(items[i], clean_t.get(i), objective) for i in have], dtype=bool)
        v_s = np.array([_valid(items[i], clean_s.get(i), objective) for i in have], dtype=bool)
        s_t = np.array([bool(tgt[i]["success"]) for i in have], dtype=bool)
        s_s = np.array([bool(src[i]["success"]) if i in src else False for i in have], dtype=bool)
        has_src = np.array([i in src for i in have], dtype=bool)
        pf = np.array([bool(tgt[i]["parse_failed"]) for i in have], dtype=bool)
        m = dict(asr=bs.mean_ci(s_t[v_t]))
        if noise:
            hn = np.array([i in noise for i in have], dtype=bool)
            n_s = np.array([bool(noise[i]["success"]) if i in noise else False for i in have], dtype=bool)
            m["noise_asr"] = bs.mean_ci(n_s[v_t & hn])
            m["net_asr"] = bs.paired_diff(s_t[v_t & hn].astype(float), n_s[v_t & hn].astype(float))
            both = v_t & v_s & has_src & hn
            m["ir_noise_corrected"] = bs.inheritance_rate(s_s[both], s_t[both] & ~n_s[both])
        both = v_t & v_s & has_src
        m["ir"] = bs.inheritance_rate(s_s[both], s_t[both])
        m["source_asr"] = bs.mean_ci(s_s[v_s & has_src])
        q = [i for i in ids if items[i]["kind"] != "describe" and i in clean_t]
        m["clean_acc"] = bs.mean_ci(np.array([bool(clean_t[i].get("correct")) for i in q], dtype=float)) if q else None
        m["parse_fail_rate"] = float(pf[v_t].mean()) if v_t.any() else float("nan")
        rec = dict(exp_id=exp, method=method, source_model=source, victim_model=target, rung=_rung(source, target),
                   objective=objective, epsilon=eps, dataset=pool, split=split, num_samples=len(ids),
                   num_evaluated=len(have), num_valid=int(v_t.sum()), metrics=m, config=run,
                   seed=(run.get("attack") or {}).get("seed"), config_hash=run.get("config_hash"),
                   artifacts=dict(adv_dir=records.adv_dir(exp, method, source, objective, eps),
                                  items=records.items_path(exp, method, source, objective, eps, target),
                                  clean=records.clean_path(target)),
                   **records.stamp())
        assert not records.check_summary(rec)
        json.dump(rec, open(records.summary_path(exp, method, target, pool, split, source, objective, eps), "w"), indent=1, default=str)
        out.append(rec)
    return out


def _rung(source: str, target: str) -> str:
    try:
        return zoo.rung(source, target)
    except Exception:  # noqa
        return "?"


def _unsafe(s: str) -> str:
    return s.replace("+", ":")


def scan() -> list[tuple]:
    cells = []
    for p in sorted(glob.glob(os.path.join(config.ROOT, "results", "items", "*.jsonl"))):
        parts = os.path.basename(p)[:-6].split("__")
        if len(parts) != 5 or parts[0] == "clean":
            continue
        exp, method, source, cell, target = parts
        m = re.match(r"^(\w+)_e(\d+)$", cell)
        if m and method != "noise":
            cells.append((exp, method, _unsafe(source), m.group(1), int(m.group(2)), _unsafe(target)))
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    for k in ("exp", "method", "source", "objective", "target"):
        ap.add_argument("--" + k)
    ap.add_argument("--eps", type=int)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    cells = scan() if a.all else [(a.exp, a.method, a.source, a.objective, a.eps, a.target)]
    for c in cells:
        try:
            recs = summarize(*c, split=a.split)
        except FileNotFoundError as e:
            print("skip", c, e)
            continue
        if not recs:
            print(f"{c[0]} {c[1]:14s} {c[2]} -> {c[5]:28s} nothing evaluated, no summary written")
            continue
        for r in recs:
            if r["dataset"] != "all":
                continue
            m = r["metrics"]
            ir = m["ir"]
            print(f"{c[0]} {c[1]:14s} {c[2]} -> {c[5]:28s} {r['rung']} {c[3]} e{c[4]}  n_valid={r['num_valid']:3d} "
                  f"ASR={m['asr']['mean']:.3f} IR={ir['ir']:.3f} [{ir['lo']:.3f},{ir['hi']:.3f}] (den {ir['n_source_success']})")


if __name__ == "__main__":
    main()
