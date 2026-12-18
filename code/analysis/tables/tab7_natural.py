"""Every table of the natural-error unit, printed from the two per-reference CSVs.

    python tables/tab7_natural.py

Reads figures/data/natural_errors_ref{A,B}.csv (written by tables/natural_errors.py, which runs where the
per-item records are) and writes three tables and one JSON of quoted numbers:

  tables/tab7_natural.tex          main text, the targets of both references pooled by relationship
  tables/tabS7_natural_refB.tex   supplementary, every target of reference B
  tables/tabS8_natural_refA.tex   supplementary, every target of reference A
  figures/data/natural_errors_summary.json   the numbers the prose quotes

The reference rows themselves (R0) are dropped from all of them: a reference inherits its own errors by
construction.

The groups follow Table 1 of the main text: R2 documented descendants, the one same-scale sibling release at
R3, and R4--R6 past the lineage boundary. No deployment variant was run on this panel, so R1 is empty here and
the near group is R2 alone -- the main measurement's near group is R1--R2, and the difference is stated where
the two are compared.
"""
from __future__ import annotations

import csv
import json
import math
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "figures", "data")
GROUPS = [("Descendants (R2)", {"R2"}), ("Sibling (R3)", {"R3"}), ("Non-kin (R4--R6)", {"R4", "R5", "R6"})]
RUNG_IDX = {"R2": 2, "R3": 3, "R4": 4, "R5": 5, "R6": 6}
PER_REF = {"B": "tabS7_natural_refB.tex", "A": "tabS8_natural_refA.tex"}
DISPLAY = {
    "qwen3vl_4b_instruct@C1": "Controlled C1",
    "qwen3vl_4b_instruct@C3": "Controlled C3",
    "qwen3vl_4b_instruct@C9": "Controlled C9",
    "octomed_4b": "OctoMed-4B",
    "spatial_ssrl_4b": "Spatial-SSRL-4B",
    "gelab_zero_4b": "GELab-Zero-4B",
    "qwen3vl_4b_thinking": "Qwen3-VL-4B-Thinking",
    "llava15_7b": "LLaVA-1.5-7B",
    "geochat_7b": "GeoChat-7B",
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


def load(ref):
    with open(os.path.join(DATA, f"natural_errors_ref{ref}.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in list(r.items()):
            if k not in ("target", "rung"):
                r[k] = float(v)
        r["ref"] = ref
    return rows


def med(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def perm_p(x, y, reps=20000, seed=20261110):
    rng = random.Random(seed)
    obs = abs(spearman(x, y))
    yy = list(y)
    hit = 0
    for _ in range(reps):
        rng.shuffle(yy)
        if abs(spearman(x, yy)) >= obs - 1e-12:
            hit += 1
    return (hit + 1) / (reps + 1)


rows = [r for r in load("A") + load("B") if r["rung"] != "R0"]
refs = {r["ref"]: r for r in load("A") + load("B") if r["rung"] == "R0"}

out = {"groups": {}, "targets": len(rows)}
for name, rungs in GROUPS:
    g = [r for r in rows if r["rung"] in rungs]
    out["groups"][name] = dict(
        n=len(g),
        p_t=100 * med([r["p_t"] for r in g]),
        p_e=100 * med([r["p_t_given_e"] for r in g]),
        p_ok=100 * med([r["p_t_given_ok"] for r in g]),
        lift=med([r["lift"] for r in g]),
        phi=med([r["phi"] for r in g]),
        phi_lo=min(r["phi"] for r in g), phi_hi=max(r["phi"] for r in g),
        pe_lo=100 * min(r["p_t_given_e"] for r in g), pe_hi=100 * max(r["p_t_given_e"] for r in g),
        members=sorted(r["target"] for r in g),
    )

near = [r for r in rows if r["rung"] == "R2"]
far = [r for r in rows if r["rung"] in ("R4", "R5", "R6")]
out["overlap"] = dict(
    near_min_pe=100 * min(r["p_t_given_e"] for r in near),
    near_min_pe_who=min(near, key=lambda r: r["p_t_given_e"])["target"],
    far_max_pe=100 * max(r["p_t_given_e"] for r in far),
    far_max_pe_who=max(far, key=lambda r: r["p_t_given_e"])["target"],
    near_min_phi=min(r["phi"] for r in near),
    near_min_phi_who=min(near, key=lambda r: r["phi"])["target"],
    far_max_phi=max(r["phi"] for r in far),
    far_max_phi_who=max(far, key=lambda r: r["phi"])["target"],
)
rung_x = [RUNG_IDX[r["rung"]] for r in rows]
gap = [abs(r["clean_acc_t"] - refs[r["ref"]]["clean_acc_t"]) for r in rows]
out["rank"] = dict(
    n=len(rows),
    rho_phi=spearman(rung_x, [r["phi"] for r in rows]),
    p_phi=perm_p(rung_x, [r["phi"] for r in rows]),
    rho_pe=spearman(rung_x, [r["p_t_given_e"] for r in rows]),
    p_pe=perm_p(rung_x, [r["p_t_given_e"] for r in rows]),
    rho_phi_cleangap=spearman(gap, [r["phi"] for r in rows]),
    p_phi_cleangap=perm_p(gap, [r["phi"] for r in rows]),
)
out["refs"] = {k: dict(n=v["n"], n_err=v["n_ref_err"], p=100 * v["p_t"], clean=100 * v["clean_acc_t"])
               for k, v in refs.items()}
out["p_ok_range"] = [100 * min(r["p_t_given_ok"] for r in rows), 100 * max(r["p_t_given_ok"] for r in rows)]
out["lift_range"] = [min(r["lift"] for r in rows), max(r["lift"] for r in rows)]
top = sorted(rows, key=lambda r: -r["phi"])[:3]
out["top"] = [dict(target=r["target"], phi=r["phi"], pe=100 * r["p_t_given_e"],
                   clean=100 * r["clean_acc_t"], ref=r["ref"]) for r in top]

tex = os.path.join(HERE, "tab7_natural.tex")
with open(tex, "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n")
    fh.write("Relationship & Targets & $P(e_t)$ & $P(e_t\\mid e_s)$ & $\\phi$ & range \\\\\n\\midrule\n")
    for name, _ in GROUPS:
        g = out["groups"][name]
        rng = "---" if g["n"] < 2 else f"{g['phi_lo']:.2f}--{g['phi_hi']:.2f}"
        fh.write(f"{name} & {g['n']} & {g['p_t']:.1f} & {g['p_e']:.1f} & {g['phi']:.3f} & {rng} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
print("wrote", tex)

for ref, fn in PER_REF.items():
    path = os.path.join(HERE, fn)
    g = sorted((r for r in rows if r["ref"] == ref), key=lambda r: (RUNG_IDX[r["rung"]], -r["phi"]))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llrrrrrcr@{}}\n\\toprule\n")
        fh.write("Target & Rung & $n$ & Clean acc. & $P(e_t)$ & $P(e_t\\mid e_s)$ & $P(e_t\\mid\\neg e_s)$ & "
                 "Difference & $\\phi$ \\\\\n\\midrule\n")
        for r in g:
            fh.write(f"{DISPLAY.get(r['target'], r['target'])} & {r['rung']} & {int(r['n'])} & "
                     f"{100*r['clean_acc_t']:.1f} & {100*r['p_t']:.1f} & {100*r['p_t_given_e']:.1f} & "
                     f"{100*r['p_t_given_ok']:.1f} & "
                     f"${100*r['diff']:+.1f}$\\;$[{100*r['diff_lo']:+.1f},{100*r['diff_hi']:+.1f}]$ & "
                     f"{r['phi']:.3f} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular*}\n")
    print("wrote", path)

js = os.path.join(DATA, "natural_errors_summary.json")
with open(js, "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1, sort_keys=True)
print("wrote", js)
print(json.dumps(out, indent=1, sort_keys=True))
