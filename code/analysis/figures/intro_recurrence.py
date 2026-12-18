# -*- coding: utf-8 -*-
"""Fig. 2 (introduction data figure, the small one), single column.

    python -I figures/data/intro_recurrence.py

One point per target that has both measurements: x is how often the reference's own errors on unmodified images
recur at the target, P(e_t | e_s) (figures/data/natural_errors_refA.csv, natural_errors_refB.csv); y is the
inheritance rate of the reference's failures on perturbed files at 4/255 (figures/data/revision3.json, "ladder").
Writes figures/src/intro_recurrence.svg and figures/out/intro_recurrence.pdf. Numbers are never typed.

Claim: on clean images relatives and unrelated models share the reference's errors at similar rates; on the saved
perturbed files only relatives do. Grammar: figures_svg.md section 2E (scatter with a shaded gap, intro_data_ref_*),
section 2B fonts and colours, same rung colours as the ladder figure.
"""
import csv
import io
import json
import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

mpl.rcParams.update({
    "svg.fonttype": "none", "font.family": "serif", "font.serif": ["Times New Roman", "Times"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 300, "pdf.fonttype": 42,
})

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
REFS = [("qwen25vl_7b", "natural_errors_refA.csv", "o", "Reference A"),
        ("qwen3vl_4b_instruct", "natural_errors_refB.csv", "^", "Reference B")]
WITHIN, SIBLING, BEYOND = "#1F5FA0", "#CC79A7", "#D55E00"
GROUP = {"R2": ("Descendant (R2)", WITHIN), "R3": ("Sibling (R3)", SIBLING),
         "R4": ("Outside the lineage (R4–R6)", BEYOND), "R5": ("Outside the lineage (R4–R6)", BEYOND),
         "R6": ("Outside the lineage (R4–R6)", BEYOND)}


def load():
    lad = json.load(io.open(os.path.join(HERE, "revision3.json"), encoding="utf-8"))["ladder"]
    pts = []
    for ref, fname, marker, _ in REFS:
        ir = {r["target"]: 100 * r["ir"] for r in lad[ref] if r["kind"] == "model" and r.get("ir") is not None}
        with io.open(os.path.join(HERE, fname), encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["rung"] not in GROUP or r["target"] not in ir:
                    continue
                pts.append((r["target"], r["rung"], 100 * float(r["p_t_given_e"]), ir[r["target"]], marker))
    return pts


def main():
    pts = load()
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    near = [p[3] for p in pts if p[1] == "R2"]
    far = [p[3] for p in pts if p[1] in ("R4", "R5", "R6")]
    ax.axhspan(max(far), min(near), color="#E3F1FA", zorder=0, lw=0)
    ax.text(61.2, (max(far) + min(near)) / 2, "between the lowest descendant\nand the highest outside model",
            ha="left", va="center", fontsize=6.5, color="#4A6B85")
    ax.plot([60, 100], [60, 100], ls=":", color="#9A9A9A", lw=0.8, zorder=1)
    ax.text(99.3, 94.5, "$y=x$", ha="right", va="top", fontsize=6.5, color="#7A7A7A")
    for _, rung, x, y, m in pts:
        ax.scatter(x, y, marker=m, s=26 if m == "o" else 30, color=GROUP[rung][1], edgecolor="white",
                   linewidth=0.6, zorder=3)
    ax.set_xlim(60, 100)
    ax.set_ylim(-3, 104)
    ax.set_xlabel(r"Clean images: reference errors that recur, $P(e_t\mid e_s)$ (%)")
    ax.set_ylabel("Perturbed files: inheritance rate (%)")
    for sp in ax.spines.values():
        sp.set_visible(True)
    handles = [Line2D([], [], ls="", marker="s", ms=5, color=c, label=l)
               for l, c in [("Descendant (R2)", WITHIN), ("Sibling (R3)", SIBLING),
                            ("Outside the lineage (R4–R6)", BEYOND)]]
    handles += [Line2D([], [], ls="", marker=m, ms=4.5, color="#555555", markeredgecolor="white", label=l)
                for _, _, m, l in REFS]
    handles = [handles[0], handles[3], handles[1], handles[4], handles[2]]  # rows: rung colours, then references
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.01), fontsize=6.5,
               handletextpad=0.3, columnspacing=0.9)
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.16, top=0.86)
    svg = os.path.join(ROOT, "figures", "src", "intro_recurrence.svg")
    pdf = os.path.join(ROOT, "figures", "out", "intro_recurrence.pdf")
    fig.savefig(svg)
    fig.savefig(pdf)
    fig.savefig(os.path.join(ROOT, "figures", "out", "intro_recurrence_preview.png"), dpi=300)
    print("points", len(pts), "near min", round(min(near), 1), "far max", round(max(far), 1))
    for p in sorted(pts, key=lambda q: -q[3]):
        print("  %-28s %s  natural %.1f  IR %.1f" % p[:4])


if __name__ == "__main__":
    main()
