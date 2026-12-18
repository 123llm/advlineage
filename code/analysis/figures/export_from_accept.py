# -*- coding: utf-8 -*-
"""Tidy the acceptance run into the csv files the figures read.

    python3 -I figures/data/export_from_accept.py <raw_accept_YYYYMMDD.json> [--lvlm3 <path>]

The acceptance run (``advlineage/stats/accept.py``) writes one json over a release; the figures read small csv
files instead, so that every number in a figure can be traced to a file in this repository. This script is that
step, and nothing else: it copies fields, it does not compute statistics.

  pairs_drift_<date>.csv       H2c's 30 model pairs      -> Fig. 4(c)
  conditions_<date>.csv        H3a / H3b / H3c           -> Fig. 5
  attribution_<date>.csv       the release's attribution reports, with --attrib <dir>   -> Fig. 6
  breaking_<date>.csv          H4c's cost curve          -> Fig. 7

Target names come from ``advlineage.stats.tables.display`` in the code repository, so a figure and a table never
spell the same model differently; pass --lvlm3 if that checkout is not at the default path.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

KLASS = {"R2": "kin", "R3": "sibling"}
PAIRS_COLS = ["source", "target", "kind", "sensitivity_S", "rel_drift_all", "ir"]
ATTRIB_COLS = ["method", "k", "accuracy", "accuracy_attributable", "fpr", "n_kin", "n_kin_attributable",
               "covered_ancestors", "tau", "n_unrelated", "n_unrelated_calibration"]
BREAK_COLS = ["source", "target", "target_display", "clean_acc", "clean_drop_pp", "ir", "ir_den"]
COND_COLS = ["panel", "comparison", "method", "baseline", "source", "target", "target_display", "rung", "klass",
             "n", "base_rate", "diff", "lo", "hi", "level", "p_holm", "positive"]


def write(path, cols, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def pairs(d):
    """H2c: one row per model pair that has both drift quantities, ordered by the plain norm."""
    rows = []
    for p in sorted(d["H2c"]["pairs_with_both"], key=lambda r: r["rel_drift_all"]):
        rows.append(dict(source=p["source"], target=p["target"],
                         kind="controlled" if "@" in p["target"] else "public",
                         sensitivity_S=f"{p['S']:.6f}", rel_drift_all=f"{p['rel_drift_all']:.6e}",
                         ir=f"{p['ir']:.6f}"))
    return rows


def conditions(d, display):
    """H3a / H3b / H3c: one row per target per registered comparison, plus H3b's pooled comparison."""
    rows, meta = [], {}

    def row(panel, method, baseline, src, target, rung, n, base, t, level, holm, pos):
        return dict(panel=panel, comparison=f"{method}-{baseline}", method=method, baseline=baseline,
                    source=src, target=target, target_display=display(target) if target != "pooled" else "pooled",
                    rung=rung, klass="" if target == "pooled" else KLASS.get(rung, "nonkin"), n=n, base_rate=base,
                    diff=f"{t['diff']:.6f}", lo=f"{t['lo']:.6f}", hi=f"{t['hi']:.6f}", level=level,
                    p_holm=holm, positive=pos)

    a = d["H3a"]
    for t in a["targets"]:
        meta[t["target"]] = (t["source"], t["rung"])
        rows.append(row("a", a["method"], a["baseline"], t["source"], t["target"], t["rung"], t["n_valid"],
                        f"{t['asr_b']:.6f}", t, "95", f"{t['p_holm']:.6f}", int(t["lower_bound_positive"])))
    m, b = d["H3b"]["pair"]
    for t in d["H3b"]["per_target"]:
        src, rung = meta[t["target"]]
        rows.append(row("b", m, b, src, t["target"], rung, t["n"], "", t, "90", "", ""))
    # the equivalence criterion was fixed on the pooled comparison, so the figure needs it beside the five
    rows.append(row("b", m, b, meta[d["H3b"]["per_target"][0]["target"]][0], "pooled", "", d["H3b"]["pooled"]["n"],
                    "", d["H3b"]["pooled"], "90", "", ""))
    m, b = d["H3c"]["pair"]
    for t in d["H3c"]["targets"]:
        rows.append(row("c", m, b, t["source"], t["target"], t["rung"], t["n_valid"], f"{t['asr_b']:.6f}", t,
                        "95", f"{t['p_holm']:.6f}", int(t["lower_bound_positive"])))
    return rows


def breaking(d, display):
    """H4c: what each controlled defence costs in clean accuracy, and what inheritance it leaves."""
    return [dict(source=p["source"], target=p["target"], target_display=display(p["target"]),
                 clean_acc=f"{p['clean_acc']:.6f}", clean_drop_pp=f"{p['clean_drop_pp']:.4f}",
                 ir=f"{p['ir']:.6f}", ir_den=p["ir_den"])
            for p in sorted(d["H4c"]["points"], key=lambda p: p["clean_drop_pp"])]


def attribution(attrib_dir):
    """The query-count curve of every probe method, straight from the release's own reports.

    accuracy_attributable is the column to read across methods: PGD's probes cover five candidate ancestors and
    the other two cover two, so the plain accuracy of a method is capped by how many endpoints it can speak about
    at all."""
    rows = []
    for p in sorted(glob.glob(os.path.join(attrib_dir, "attribution__*__e4.json"))):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        for r in d["by_k"]:
            rows.append(dict(method=d["method"], k=r["k"], accuracy=f"{r['accuracy']:.6f}",
                             accuracy_attributable=f"{r['accuracy_attributable']:.6f}",
                             fpr=f"{r['false_positive_rate']:.6f}", n_kin=r["n_kin"],
                             n_kin_attributable=r["n_kin_attributable"],
                             covered_ancestors=len(d["covered_ancestors"]), tau=d["tau"],
                             n_unrelated=r["n_unrelated"],
                             n_unrelated_calibration=d.get("n_unrelated_calibration", "")))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("accept_json")
    ap.add_argument("--attrib", help="a directory holding the release's attribution__*__e4.json reports")
    ap.add_argument("--lvlm3", default="/path/to/advlineage/code", help="the code repository, for display names")
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    sys.path.insert(0, a.lvlm3)
    from advlineage.stats.tables import display

    # the tag is whatever the acceptance file is named after, release ids like 20261208b included
    date = re.search(r"raw_accept_(.+)\.json$", os.path.basename(a.accept_json)).group(1)
    with open(a.accept_json, encoding="utf-8") as f:
        d = json.load(f)
    print("release:", d["release"], "| accept commit:", d["code_commit"])
    write(os.path.join(a.out, f"pairs_drift_{date}.csv"), PAIRS_COLS, pairs(d))
    write(os.path.join(a.out, f"conditions_{date}.csv"), COND_COLS, conditions(d, display))
    write(os.path.join(a.out, f"breaking_{date}.csv"), BREAK_COLS, breaking(d, display))
    if a.attrib:
        write(os.path.join(a.out, f"attribution_{date}.csv"), ATTRIB_COLS, attribution(a.attrib))


if __name__ == "__main__":
    main()
