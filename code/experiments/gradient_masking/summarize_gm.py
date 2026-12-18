"""Local summary of the gradient-masking check: table + loss curves (CSV) from the pulled records/meta.
    python summarize_gm.py <results/gm_check dir>
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

D = sys.argv[1]
items = json.load(open(os.path.join(D, "items_gm.json")))
MODEL = {"B": "B (Qwen3-VL-4B-Instruct, undefended)", "B2": "B2", "B3": "B3"}
rows = []
for f in sorted(glob.glob(os.path.join(D, "records", "*.jsonl"))):
    tag, setting = os.path.basename(f)[:-6].split("__")
    eps, T = setting[1:].split("_T")
    recs = {}
    for l in open(f, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            recs[r["item_id"]] = r
    rs = list(recs.values())
    n = len(rs)
    ev = sum(bool(r["success"]) for r in rs)
    rows.append(dict(model=tag, eps_255=int(eps), steps=int(T), n=n, event=ev,
                     unparseable=sum(bool(r["parse_failed"]) for r in rs),
                     correct=sum(bool(r["correct"]) for r in rs),
                     event_rate=round(ev / n, 4) if n else "", source="this check"))
# reference rows from the project's existing records (same items), see items_gm.json
for D_ in ("B2", "B3"):
    o = items[f"orig_dpa_k_{D_}_on_subset"]
    rows.append(dict(model=D_, eps_255=4, steps=100, n=o["n"], event=o["event"], unparseable=o["unparseable"],
                     correct=o["correct"], event_rate=round(o["event"] / o["n"], 4),
                     source="original E8 informed cell (dpa_k, known=defence), existing records"))
for e in (4, 8):
    o = items[f"orig_pgd_B_e{e}_on_subset"]
    rows.append(dict(model="B", eps_255=e, steps=100, n=o["n"], event=o["event"], unparseable=o["unparseable"],
                     correct=o["correct"], event_rate=round(o["event"] / o["n"], 4),
                     source="project MAIN pgd O1 records on B (same code, same seeds), existing records"))
rows.sort(key=lambda r: (r["model"], r["source"] != "this check", r["eps_255"], r["steps"]))
with open(os.path.join(D, "gm_check_summary.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

# loss curves: mean over items of the per-step attack loss (O1 loss, lower = stronger attack)
acc = defaultdict(lambda: defaultdict(list))
final = defaultdict(list)
margin_pos = defaultdict(list)
for f in glob.glob(os.path.join(D, "meta", "*.jsonl")):
    for l in open(f, encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        tag = r["target"].split("@")[1] if "@" in r["target"] else "B"
        key = (tag, r["eps"], r["steps"])
        for t, v in enumerate(r["loss"]):
            acc[key][t].append(v)
        acc[key][r["steps"]].append(r["final_loss"])       # loss on the saved (rounded) file
        final[key].append(r["final_loss"])
        margin_pos[key].append(r["final_margin"] > 0)
with open(os.path.join(D, "gm_check_loss.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["model", "eps_255", "steps", "step", "mean_loss", "n_items"])
    for key in sorted(acc):
        for t in sorted(acc[key]):
            v = acc[key][t]
            w.writerow([key[0], key[1], key[2], t, round(sum(v) / len(v), 5), len(v)])
print("model eps T   n  event unparse correct rate   source")
for r in rows:
    print(f"{r['model']:3s} {r['eps_255']:3d} {r['steps']:4d} {r['n']:3d} {r['event']:5d} {r['unparseable']:6d} {r['correct']:6d}  {r['event_rate']}  {r['source'][:40]}")
print("\nmean loss at steps 0,10,25,50,99,(T-1),final(file); share of items with final surrogate margin > 0")
for key in sorted(acc):
    T = key[2]
    pts = [t for t in (0, 10, 25, 50, 99, 199, 299, 499) if t < T] + [T]
    s = " ".join(f"{t}:{sum(acc[key][t]) / len(acc[key][t]):.2f}" for t in pts if acc[key][t])
    print(key, f"n={len(final[key])}", s, f"margin>0: {sum(margin_pos[key])}/{len(margin_pos[key])}")
