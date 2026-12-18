# -*- coding: utf-8 -*-
"""Development selection records -> one csv for the supplementary table.

Run inside the LVLM3 checkout: the S11 search ran on the local machine and its records live there, not in the
cluster release. Every configuration that was searched is included, selected or not."""
import csv
import glob
import json
import os

ROOT = "/path/to/advlineage/code"
OUT = "/path/to/paper/figures/data/dev_selection.csv"
SRC = "qwen3vl_4b_instruct"
HELD = [f"{SRC}@C3", f"{SRC}@interp:qwen3vl_4b_thinking:0.5"]

cells = {}
for p in glob.glob(os.path.join(ROOT, "results/raw/PILOT__*.json")) + \
         glob.glob(os.path.join(ROOT, "results/raw/HPS__*.json")):
    try:
        d = json.load(open(p, encoding="utf-8"))
    except Exception:
        continue
    if not isinstance(d, dict) or "metrics" not in d:
        continue
    if (d.get("split") != "dev" or d.get("objective") != "O1" or d.get("epsilon") != 2
            or d.get("dataset") != "all" or d.get("source_model") != SRC):
        continue
    cells[(d["method"], d["victim_model"])] = d

sel = json.load(open(os.path.join(ROOT, "results/raw/HPS__selection.json"), encoding="utf-8"))
chosen = {v["method"]: k for k, v in sel.items()}

rows = []
for method in sorted({m for m, _ in cells}):
    held = [cells.get((method, t)) for t in HELD]
    if not all(held):
        continue
    own = cells.get((method, SRC))
    score = sum(h["metrics"]["asr"]["mean"] for h in held) / len(held)
    rows.append(dict(method=method, family=method.split("-")[0],
                     c3=f"{held[0]['metrics']['asr']['mean']:.6f}", c3_n=held[0]["num_valid"],
                     interp=f"{held[1]['metrics']['asr']['mean']:.6f}", interp_n=held[1]["num_valid"],
                     score=f"{score:.6f}",
                     source=f"{own['metrics']['asr']['mean']:.6f}" if own else "",
                     selected=int(method in chosen)))

cols = ["method", "family", "c3", "c3_n", "interp", "interp_n", "score", "source", "selected"]
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, cols)
    w.writeheader()
    w.writerows(sorted(rows, key=lambda r: (r["family"], -float(r["score"]))))
print("wrote", OUT, len(rows), "configurations,", sum(r["selected"] for r in rows), "selected")
for r in sorted(rows, key=lambda r: (r["family"], -float(r["score"]))):
    print(f"  {r['method']:<16s} C3 {100*float(r['c3']):5.1f} interp {100*float(r['interp']):5.1f} "
          f"score {100*float(r['score']):5.1f} source {100*float(r['source']) if r['source'] else 0:5.1f} "
          f"{'<= frozen' if r['selected'] else ''}")
