"""Inheritance of naturally occurring errors, from clean responses on the frozen natural-error panel.

    python tables/natural_errors.py --ref qwen3vl_4b_instruct --items <dir> [--csv out.csv]

This script runs where the per-item records are, which for one of the two units is the A100. The tables of the
main text and the supplementary material are printed from the two CSVs it writes, by tables/tab7_natural.py, so
they can be regenerated without the records.

The main measurement of the paper follows a white-box perturbation from a reference checkpoint to a second
model. This script asks the same question of the errors a reference already makes on the unmodified image:
given that the reference answers item i incorrectly on the clean file, how often does the target answer the same
item incorrectly?

The records cannot come from the main protocol's release: every target other than a reference was evaluated on
the frozen subset of items its reference answers CORRECTLY, so the reference has no errors on the common items
and the conditional rate is undefined. They come from a separate unit, in which every model of a reference's
ladder -- that reference included -- is evaluated on one common list of 1000 test question items
(LVLM3 configs/natural_panel.json) on one kind of GPU: reference B's ladder on an RTX 4080, reference A's on an
A100.

Unlike the perturbed-file measurement, the conditioning here is far from vacuous: a reference is wrong on a
minority of clean items, so the conditional and the marginal rate are different quantities.

Reported per target, over the panel items both models answered with a parseable response:
  n            items in the comparison
  p_t          the target's own clean error rate
  p_t_given_e  its error rate conditional on the reference erring
  p_t_given_ok its error rate conditional on the reference not erring
  diff         the difference of those two, with a Newcombe interval
  lift         p_t_given_e / p_t
  phi          the correlation of the two error indicators
Intervals on single rates are Wilson intervals.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os

# Relationship to each reference, as in Table 1 of the main text.
RUNGS = {
    "qwen3vl_4b_instruct": {
        "qwen3vl_4b_instruct": "R0",
        "qwen3vl_4b_instruct#nf4_llm": "R1",
        "qwen3vl_4b_instruct#int8_llm": "R1",
        "qwen3vl_4b_instruct@C1": "R2",
        "qwen3vl_4b_instruct@C3": "R2",
        "qwen3vl_4b_instruct@C9": "R2",
        "octomed_4b": "R2",
        "spatial_ssrl_4b": "R2",
        "gelab_zero_4b": "R2",
        "qwen3vl_4b_thinking": "R3",
        "qwen3vl_8b_thinking": "R4",
        "qwen25vl_7b": "R5",
        "qwen2vl_7b": "R5",
        "llava15_7b": "R6",
        "geochat_7b": "R6",
    },
    "qwen25vl_7b": {
        "qwen25vl_7b": "R0",
        "deepeyes_7b": "R2",
        "pixelreasoner_7b": "R2",
        "minio3_7b": "R2",
        "visionr1_7b": "R2",
        "vlaa_thinker_7b": "R2",
        "qwen25vl_3b": "R4",
        "qwen3vl_8b_instruct": "R5",
        "qwen3vl_8b_thinking": "R5",
        "internvl3_8b": "R6",
        "glm41v_9b_thinking": "R6",
    },
}
DISPLAY = {
    "qwen3vl_4b_instruct": "Qwen3-VL-4B-Instruct",
    "qwen3vl_4b_instruct@C1": "Controlled C1",
    "qwen3vl_4b_instruct@C3": "Controlled C3",
    "qwen3vl_4b_instruct@C9": "Controlled C9",
    "octomed_4b": "OctoMed-4B",
    "spatial_ssrl_4b": "Spatial-SSRL-4B",
    "gelab_zero_4b": "GELab-Zero-4B",
    "qwen3vl_4b_thinking": "Qwen3-VL-4B-Thinking",
    "llava15_7b": "LLaVA-1.5-7B",
    "geochat_7b": "GeoChat-7B",
    "qwen25vl_7b": "Qwen2.5-VL-7B",
    "deepeyes_7b": "DeepEyes-7B",
    "pixelreasoner_7b": "PixelReasoner-RL",
    "minio3_7b": "Mini-o3-7B",
    "visionr1_7b": "Vision-R1-7B",
    "vlaa_thinker_7b": "VLAA-Thinker-7B",
    "qwen25vl_3b": "Qwen2.5-VL-3B",
    "qwen3vl_8b_instruct": "Qwen3-VL-8B-Instruct",
    "qwen3vl_8b_thinking": "Qwen3-VL-8B-Thinking",
    "internvl3_8b": "InternVL3-8B",
    "glm41v_9b_thinking": "GLM-4.1V-9B-Thinking",
}
ORDER = ["R0", "R1", "R2", "R3", "R4", "R5", "R6", ""]
Z = 1.959963985


def wilson(k, n, z=Z):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def newcombe(k1, n1, k2, n2, z=Z):
    """Difference of two independent proportions, Newcombe's method 10 (square-and-add on Wilson limits)."""
    l1, u1 = wilson(k1, n1, z)
    l2, u2 = wilson(k2, n2, z)
    p1, p2 = k1 / n1, k2 / n2
    return ((p1 - p2) - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2),
            (p1 - p2) + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))


def load(path):
    """Last record per item, items that carry a correct/incorrect verdict."""
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("correct") is None or r.get("pool") == "caption":
                continue
            out[r["item_id"]] = r
    return out


def compare(ref, tgt):
    ids = [i for i in ref if i in tgt
           and not ref[i].get("parse_failed") and not tgt[i].get("parse_failed")]
    n = len(ids)
    if n == 0:
        return None
    e_s = [not ref[i]["correct"] for i in ids]
    e_t = [not tgt[i]["correct"] for i in ids]
    n_e = sum(e_s)
    n_ok = n - n_e
    if n_e == 0 or n_ok == 0:
        return None
    k_e = sum(1 for a, b in zip(e_s, e_t) if a and b)
    k_ok = sum(1 for a, b in zip(e_s, e_t) if (not a) and b)
    k_t = sum(e_t)
    p_t, p_e, p_ok = k_t / n, k_e / n_e, k_ok / n_ok
    sa, sb = n_e / n, k_t / n
    va = sum((int(x) - sa) ** 2 for x in e_s)
    vb = sum((int(x) - sb) ** 2 for x in e_t)
    cov = sum((int(a) - sa) * (int(b) - sb) for a, b in zip(e_s, e_t))
    phi = cov / math.sqrt(va * vb) if va > 0 and vb > 0 else float("nan")
    lo_e, hi_e = wilson(k_e, n_e)
    lo_ok, hi_ok = wilson(k_ok, n_ok)
    dlo, dhi = newcombe(k_e, n_e, k_ok, n_ok)
    return dict(n=n, n_ref_err=n_e, n_parse_drop=0, clean_acc_t=1 - p_t,
                p_t=p_t, p_t_given_e=p_e, p_e_lo=lo_e, p_e_hi=hi_e,
                p_t_given_ok=p_ok, p_ok_lo=lo_ok, p_ok_hi=hi_ok,
                diff=p_e - p_ok, diff_lo=dlo, diff_hi=dhi,
                lift=p_e / p_t if p_t > 0 else float("nan"), phi=phi)


def rows_for(ref_key, items_dir):
    rungs = RUNGS[ref_key]
    ref = load(os.path.join(items_dir, f"clean__{ref_key}.jsonl"))
    rows = []
    for fn in sorted(os.listdir(items_dir)):
        if not fn.startswith("clean__") or not fn.endswith(".jsonl"):
            continue
        name = fn[len("clean__"):-len(".jsonl")]
        if name not in rungs:
            continue
        res = compare(ref, load(os.path.join(items_dir, fn)))
        if res is None:
            print(f"  (skipped {name}: no usable comparison)")
            continue
        res["target"] = name
        res["rung"] = rungs[name]
        rows.append(res)
    rows.sort(key=lambda r: (ORDER.index(r["rung"]), r["target"]))
    return ref, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, choices=sorted(RUNGS))
    ap.add_argument("--items", required=True, help="directory of clean__*.jsonl of that reference's unit")
    ap.add_argument("--csv")
    a = ap.parse_args()

    ref, rows = rows_for(a.ref, a.items)
    me = [r for r in rows if r["target"] == a.ref]
    if me:
        print(f"reference {a.ref}: wrong on {me[0]['n_ref_err']} of {me[0]['n']} parseable panel items "
              f"({100*me[0]['p_t']:.1f}%)")

    cols = ["target", "rung", "n", "n_ref_err", "clean_acc_t", "p_t",
            "p_t_given_e", "p_e_lo", "p_e_hi", "p_t_given_ok", "p_ok_lo", "p_ok_hi",
            "diff", "diff_lo", "diff_hi", "lift", "phi"]
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, cols)
            w.writeheader()
            for r in rows:
                w.writerow({c: r.get(c, "") for c in cols})
        print("wrote", a.csv)

    print(f"{'target':24s} {'rung':5s} {'n':>5s} {'clean':>6s} {'P(e_t)':>7s} {'P(e_t|e_s)':>11s} "
          f"{'P(e_t|ok)':>10s} {'diff':>7s} {'95% CI':>16s} {'lift':>5s} {'phi':>6s}")
    for r in rows:
        print(f"{r['target']:24s} {r['rung']:5s} {r['n']:5d} {100*r['clean_acc_t']:6.1f} {100*r['p_t']:7.1f} "
              f"{100*r['p_t_given_e']:11.1f} {100*r['p_t_given_ok']:10.1f} {100*r['diff']:7.1f} "
              f"[{100*r['diff_lo']:6.1f},{100*r['diff_hi']:6.1f}] {r['lift']:5.2f} {r['phi']:6.3f}")
    by = {}
    for r in rows:
        if r["target"] != a.ref:
            by.setdefault(r["rung"], []).append(100 * r["p_t_given_e"])
    print("medians of P(e_t | e_s) by rung:",
          {k: round(sorted(v)[len(v) // 2], 1) for k, v in sorted(by.items())})


if __name__ == "__main__":
    main()
