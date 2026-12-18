"""Supplementary table of the gradient-masking check on the adversarial fine-tunes B2 and B3.

    python -I tables/tab_gm.py

Reads results/gm_check/gm_check_summary.csv (event counts, written by results/gm_check/scripts/summarize_gm.py) and
results/gm_check/meta/*.jsonl (per-item attack loss) and writes tables/tabS11_gm.tex and figures/data/gm_check.json.
The attack loss is the O1 loss; "start" is its mean over items before the first update and "end" its mean on the saved
8-bit file (for 4/255 and 100 iterations, the file saved after 100 updates of the 500-iteration run).
"""
from __future__ import annotations

import csv
import glob
import json
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GM = os.path.join(ROOT, "results", "gm_check")
SETTINGS = [(4, 100), (4, 500), (8, 100), (16, 100), (32, 100)]

summ = defaultdict(dict)
with open(os.path.join(GM, "gm_check_summary.csv"), encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        kind = "white" if r["source"] == "this check" else ("informed" if "E8" in r["source"] else "white")
        summ[(r["model"], kind)][(int(r["eps_255"]), int(r["steps"]))] = (int(r["event"]), int(r["n"]))

loss = defaultdict(lambda: ([], []))
for f in glob.glob(os.path.join(GM, "meta", "*.jsonl")):
    for line in open(f, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        tag = r["target"].split("@")[1] if "@" in r["target"] else "B"
        start = r["loss"][0]
        loss[(tag, r["eps"], r["steps"])][0].append(start)
        loss[(tag, r["eps"], r["steps"])][1].append(r["final_loss"])
        if "100" in r.get("snapshots", {}) and r["steps"] != 100:
            loss[(tag, r["eps"], 100)][0].append(start)
            loss[(tag, r["eps"], 100)][1].append(r["snapshots"]["100"]["loss"])


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def ev(model, kind, key):
    c = summ[(model, kind)].get(key)
    return None if c is None else (c[0], c[1], 100.0 * c[0] / c[1])


def cell(c):
    return "---" if c is None else f"{c[2]:.0f} ({c[0]}/{c[1]})"


def lcell(tag, key):
    s, e = loss.get((tag, *key), ([], []))
    return "---" if not s else f"${mean(s):.2f}\\rightarrow{mean(e):.2f}$"


out = {"informed": {m: ev(m, "informed", (4, 100)) for m in ("B2", "B3")}, "white": {}}
path = os.path.join(HERE, "tabS11_gm.tex")
with open(path, "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrrrr@{}}\n\\toprule\n")
    fh.write("Attack & $\\varepsilon$ ($\\times\\frac{1}{255}$) & Iterations & B2 event (\\%) & B2 loss & "
             "B3 event (\\%) & B3 loss & B event (\\%) \\\\\n\\midrule\n")
    fh.write(f"Informed (protocol) & 4 & 100 & {cell(out['informed']['B2'])} & --- & "
             f"{cell(out['informed']['B3'])} & --- & --- \\\\\n")
    for key in SETTINGS:
        row = {m: ev(m, "white", key) for m in ("B2", "B3", "B")}
        out["white"][f"e{key[0]}_T{key[1]}"] = dict(row, loss={m: [mean(loss[(m, *key)][0]), mean(loss[(m, *key)][1])]
                                                         for m in ("B2", "B3", "B") if loss.get((m, *key))})
        fh.write(f"White-box & {key[0]} & {key[1]} & {cell(row['B2'])} & {lcell('B2', key)} & "
                 f"{cell(row['B3'])} & {lcell('B3', key)} & {cell(row['B'])} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular*}\n")
print("wrote", path)
js = os.path.join(ROOT, "figures", "data", "gm_check.json")
with open(js, "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1)
print("wrote", js)
print(open(path, encoding="utf-8").read())
