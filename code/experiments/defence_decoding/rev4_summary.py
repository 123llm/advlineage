"""Fourth-round summary on the cluster: decoding control, FARE (B4) and the white-box PGD/APGD check, as raw counts.

    source rev4/code/env_rev4.sh; $PY rev4/code/rev4_summary.py > rev4/run/rev4_summary.json

Every rate is computed from item records with the project's own definitions: an item is valid for a model when the
model answers its clean image correctly; the event is `success` (a parseable incorrect answer); the inheritance rate
is P(target event | reference event) on items valid for both, with the project's bootstrap (stats/bootstrap.py).
Reasoning-on rates use the released project records (LVLM3/results/items); reasoning-off rates use the records of
rev4.py nothink. B4's clean cost is measured against reference B on the same item ids.
"""
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

from advlineage.eval import records
from advlineage.stats import bootstrap as bs

PX = "/path/to/work"
PROJ = f"{PX}/LVLM3/results/items"
RUN = os.environ.get("REV4_RUN", f"{PX}/rev4/run")   # the smoke directories can be summarized the same way
R = f"{RUN}/records"
META = f"{RUN}/meta"
TAG4 = os.environ.get("REV4_TAG4", "B4")
B = "qwen3vl_4b_instruct"


def by(path):
    return records.by_item(path) if os.path.isfile(path) else {}


def ok(recs):
    return {i for i, r in recs.items() if r.get("correct")}


def ir(src_rec, src_ok, tgt_rec, tgt_ok, ids=None):
    have = sorted(i for i in tgt_rec if i in src_rec and (ids is None or i in ids))
    v = np.array([i in src_ok and i in tgt_ok for i in have], dtype=bool)
    s = np.array([bool(src_rec[i]["success"]) for i in have], dtype=bool)
    t = np.array([bool(tgt_rec[i]["success"]) for i in have], dtype=bool)
    out = bs.inheritance_rate(s, t, v)
    out["asr"] = float(t[np.array([i in tgt_ok for i in have], dtype=bool)].mean()) if have else None
    out["ids"] = [i for i, vv, ss in zip(have, v, s) if vv and ss]
    return out


def strip(d):
    return {k: v for k, v in d.items() if k != "ids"}


out = {"decoding": [], "b4": {}, "white": {}, "loss": {}, "fare_log": []}

# 1. decoding control ------------------------------------------------------------------------------------------
for p in sorted(glob.glob(os.path.join(R, "nothink", "pgd__*.jsonl"))):
    m = re.match(r"pgd__(.+)__O1_e(\d+)__(.+)\.jsonl", os.path.basename(p))
    src, eps, tgt = m.group(1), int(m.group(2)), m.group(3)
    s_rec = by(f"{PROJ}/MAIN__pgd__{src}__O1_e{eps}__{src}.jsonl")
    s_ok = ok(by(f"{PROJ}/clean__{src}.jsonl"))
    on_rec = by(f"{PROJ}/MAIN__pgd__{src}__O1_e{eps}__{tgt}.jsonl")
    on_ok = ok(by(f"{PROJ}/clean__{tgt}.jsonl"))
    off_rec = by(p)
    off_clean = by(os.path.join(R, "nothink", f"clean__{tgt}__for_{src}.jsonl"))
    off_ok = ok(off_clean)
    on, off = ir(s_rec, s_ok, on_rec, on_ok), ir(s_rec, s_ok, off_rec, off_ok)
    # paired: items that are reference events and valid for the target in both modes
    common = sorted(set(on["ids"]) & set(off["ids"]))
    a = np.array([bool(on_rec[i]["success"]) for i in common], dtype=float)
    b = np.array([bool(off_rec[i]["success"]) for i in common], dtype=float)
    diff = bs.paired_diff(b, a) if common else None
    out["decoding"].append(dict(
        source=src, target=tgt, eps=eps, on=strip(on), off=strip(off),
        clean_acc_on=len(on_ok & set(off_clean)) / max(1, len(set(off_clean))),
        clean_acc_off=len(off_ok) / max(1, len(off_clean)), n_clean=len(off_clean),
        hit_max_off=sum(bool(r.get("hit_max")) for r in off_clean.values()),
        parse_fail_off=sum(bool(r.get("parse_failed")) for r in off_clean.values()),
        common_n=len(common), common_on=float(a.mean()) if common else None,
        common_off=float(b.mean()) if common else None, diff_off_minus_on=diff))

# 2. FARE checkpoint B4: clean cost and inheritance of reference B's own files ---------------------------------
b4c = by(os.path.join(R, f"clean__{TAG4}.jsonl"))
bc = by(f"{PROJ}/clean__{B}.jsonl")
ids = sorted(set(b4c) & set(bc))
out["b4"]["clean"] = dict(n=len(ids), acc_B4=sum(bool(b4c[i]["correct"]) for i in ids) / max(1, len(ids)),
                          acc_B=sum(bool(bc[i]["correct"]) for i in ids) / max(1, len(ids)),
                          parse_fail_B4=sum(bool(b4c[i]["parse_failed"]) for i in ids))
for eps in (2, 4, 8):
    s_rec = by(f"{PROJ}/MAIN__pgd__{B}__O1_e{eps}__{B}.jsonl")
    t_rec = by(os.path.join(R, f"blind__{TAG4}__pgd_e{eps}.jsonl"))
    if t_rec:
        out["b4"][f"blind_e{eps}"] = strip(ir(s_rec, ok(bc), t_rec, ok(b4c)))

# 3. white-box attacks on B, B2, B3, B4 (event counts on the 100 common items valid for the attacked model) ----
for p in sorted(glob.glob(os.path.join(R, "B*__*_e*_T*.jsonl"))):
    tag, setting = os.path.basename(p)[:-6].split("__")
    rs = by(p)
    out["white"].setdefault(tag, {})[setting] = dict(n=len(rs), event=sum(bool(r["success"]) for r in rs.values()),
                                                     unparseable=sum(bool(r["parse_failed"]) for r in rs.values()))
acc = defaultdict(lambda: [[], []])
for p in glob.glob(os.path.join(META, "*.jsonl")):
    for line in open(p, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            tag = os.path.basename(p).split("__")[0]
            k = f"{tag}__{r['method']}_e{r['eps']}_T{r['steps']}"
            acc[k][0].append(r["loss"][0])
            acc[k][1].append(r["final_loss"])
out["loss"] = {k: dict(n=len(v[0]), start=float(np.mean(v[0])), end=float(np.mean(v[1]))) for k, v in acc.items()}
fl = f"{RUN}/logs/fare.log"
if os.path.isfile(fl):
    out["fare_log"] = [l.rstrip() for l in open(fl, encoding="utf-8") if l.startswith(" step")]
print(json.dumps(out, indent=1, default=float))
