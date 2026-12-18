# -*- coding: utf-8 -*-
"""Figure: inheritance by rung under perturbation, and error consistency on clean images.

    python -I figures/data/ladder_inheritance.py

Reads figures/data/cells_main_20261208b.csv (the release's cell file) for panels (a)(b), figures/data/ladder_full.csv
(tables/revision3_reanalysis.py, per-item records) for the defences B1-B3, and figures/data/revision3.json for
panel (c). Writes figures/src/ladder_inheritance.svg and figures/out/ladder_inheritance.pdf. Numbers are never typed.

Claim: under perturbation inheritance is ordered by the ladder and the two halves do not overlap; on clean images the
ladder reappears once item difficulty is removed. Grammar: figures_svg.md section 2B, strip plot (SCB p2 Fig. 1),
four-sided boxes, shared y, one legend row on top, sub-captions below each panel.
"""
import csv
import io
import json
import os
import random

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
CSV = os.path.join(HERE, "cells_main_20261208b.csv")
FULL = os.path.join(HERE, "ladder_full.csv")
REV = os.path.join(HERE, "revision3.json")
REFC = os.path.join(HERE, "ladder_refC.csv")        # tables/tab_refC.py, from the A100 summary
REV4 = os.path.join(HERE, "rev4.json")              # tables/tab_defence.py: the FARE defence B4
REFS = [("qwen25vl_7b", "(a) Reference A: Qwen2.5-VL-7B"),
        ("qwen3vl_4b_instruct", "(b) Reference B: Qwen3-VL-4B-Instruct")]
SHORT_TITLES = os.path.isfile(os.path.join(HERE, "ladder_refC.csv"))   # four panels: names go to the caption
if os.path.isfile(REFC):
    REFS.append(("llama32v_11b", "(c) Reference C: Llama-3.2-11B-Vision"))
RUNGS = ["R0", "R1", "R2", "R3", "R4", "R5", "R6"]
WITHIN, SIBLING, BEYOND, GREY = "#1F5FA0", "#CC79A7", "#D55E00", "#9A9A9A"
COLOR = {"R0": WITHIN, "R1": WITHIN, "R2": WITHIN, "R3": SIBLING, "R4": BEYOND, "R5": BEYOND, "R6": BEYOND}
MARK = {"R3": "D"}


def median(v):
    """Upper median for an even count, the convention of the release's rung table (tables/tab3_rungs.tex)."""
    v = sorted(v)
    return v[len(v) // 2]


def rows():
    with io.open(CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (r["split"] == "test" and r["method"] == "pgd" and r["objective"] == "O1"
                    and r["epsilon"] == "4" and r["dataset"] == "all" and r["target_kind"] == "model"
                    and r["ir"] and int(r["ir_den"]) >= 50):
                yield r


def defences():
    out = []
    with io.open(FULL, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t = r["target"]
            if (r["source"] == "qwen3vl_4b_instruct" and r["kind"] == "defence" and "#" not in t
                    and t.split("@")[-1] in ("B1", "B2", "B3")):
                out.append((t.split("@")[-1], 100 * float(r["ir"])))
    if os.path.isfile(REV4):
        b4 = json.load(open(REV4))["defence"].get("B4", {})
        if b4.get("ir") is not None:
            out.append(("B4", 100 * b4["ir"]))
    return sorted(out)


def main():
    data = {s: {g: [] for g in RUNGS} for s, _ in REFS}
    for r in rows():
        if r["source_model"] in data and r["rung"] in RUNGS:
            data[r["source_model"]][r["rung"]].append(100 * float(r["ir"]))
    if os.path.isfile(REFC):
        with io.open(REFC, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["ir_reported"] == "True" and r["rung"] in RUNGS:
                    data["llama32v_11b"][r["rung"]].append(100 * float(r["ir"]))
    k = len(REFS)
    fig = plt.figure(figsize=(7.16, 2.45))
    gs = fig.add_gridspec(1, k + 2, width_ratios=[1.0] * k + [0.17 if k == 2 else 0.2, 0.62], wspace=0.06)
    axes = [fig.add_subplot(gs[0, 0])]
    for j in range(1, k):
        axes.append(fig.add_subplot(gs[0, j], sharey=axes[0]))
    axc = fig.add_subplot(gs[0, k + 1])
    rng = random.Random(20261110)
    for ax, (src, title) in zip(axes, REFS):
        for i, g in enumerate(RUNGS):
            v = sorted(data[src][g])
            if not v:
                continue
            xs = [i + rng.uniform(-0.2, 0.2) for _ in v]
            ax.scatter(xs, v, s=11, marker=MARK.get(g, "o"), facecolor=COLOR[g], edgecolor="white",
                       linewidth=0.4, zorder=3)
            m = median(v)
            ax.plot([i - 0.28, i + 0.28], [m, m], color="#222222", linewidth=1.2, zorder=4)
        if src == "qwen3vl_4b_instruct":
            dfs = defences()
            x = 2 + 0.36
            for name, v in dfs:
                ax.scatter([x], [v], s=13, marker="s", facecolor="white", edgecolor=WITHIN, linewidth=0.8, zorder=5)
            hi = [n for n, v in dfs if v > 50]
            lo = [n for n, v in dfs if v <= 50]
            for names in (hi, lo):
                if names:
                    v = max(val for n, val in dfs if n in names)
                    ax.annotate(", ".join(names), (x + 0.14, v + (0 if len(names) == 1 else 2.5)), fontsize=6,
                                va="center", color="#444444")
        ax.axhline(50, color="#999999", linewidth=0.6, linestyle=(0, (4, 3)), zorder=1)
        ax.axhline(10, color="#999999", linewidth=0.6, linestyle=(0, (1, 2)), zorder=1)
        ax.set_xticks(range(len(RUNGS)))
        ax.set_xticklabels(RUNGS)
        ax.set_xlim(-0.6, len(RUNGS) - 0.4)
        ax.set_ylim(-4, 106)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.tick_params(length=2.5, width=0.6)
        ax.set_xlabel(title.split(":")[0] if SHORT_TITLES else title, labelpad=4)
    axes[0].set_ylabel("Inheritance rate (%)")
    for ax in axes[1:]:
        plt.setp(ax.get_yticklabels(), visible=False)

    # (c) error consistency on clean images, raw (grey) and difficulty-adjusted (colour)
    js = json.load(open(REV))["natural"]["per_target"]
    pooled = js["qwen25vl_7b"] + js["qwen3vl_4b_instruct"]
    groups = [("R2", ("R2",), WITHIN, "o"), ("R3", ("R3",), SIBLING, "D"), ("R4–R6", ("R4", "R5", "R6"), BEYOND, "o")]
    for i, (lab, rs, col, mk) in enumerate(groups):
        raw = [r["kappa"] for r in pooled if r["rung"] in rs]
        adj = [r["kappa_adj"] for r in pooled if r["rung"] in rs]
        xr = [i - 0.2 + rng.uniform(-0.08, 0.08) for _ in raw]
        xa = [i + 0.2 + rng.uniform(-0.08, 0.08) for _ in adj]
        axc.scatter(xr, raw, s=9, marker=mk, facecolor=GREY, edgecolor="white", linewidth=0.4, zorder=3)
        axc.scatter(xa, adj, s=11, marker=mk, facecolor=col, edgecolor="white", linewidth=0.4, zorder=3)
        for xc, v in ((i - 0.2, raw), (i + 0.2, adj)):
            m = median(v)
            axc.plot([xc - 0.15, xc + 0.15], [m, m], color="#222222", linewidth=1.1, zorder=4)
    axc.axhline(0, color="#999999", linewidth=0.6, linestyle=(0, (1, 2)), zorder=1)
    axc.set_xticks(range(3))
    axc.set_xticklabels([g[0] for g in groups])
    axc.set_xlim(-0.55, 2.55)
    axc.set_ylim(-0.2, 1.0)
    axc.set_ylabel("Error consistency", labelpad=2)
    axc.tick_params(length=2.5, width=0.6)
    axc.set_xlabel(f"({'abcd'[k]}) Clean images, A and B", labelpad=4)

    handles = [Line2D([], [], marker="o", linestyle="", markerfacecolor=WITHIN, markeredgecolor="white", markersize=5,
                      label="deployment / descendant"),
               Line2D([], [], marker="D", linestyle="", markerfacecolor=SIBLING, markeredgecolor="white", markersize=4.5,
                      label="sibling (R3)"),
               Line2D([], [], marker="o", linestyle="", markerfacecolor=BEYOND, markeredgecolor="white", markersize=5,
                      label="other size, generation or family"),
               Line2D([], [], marker="s", linestyle="", markerfacecolor="white", markeredgecolor=WITHIN, markersize=4.5,
                      label="defences B1–B4" if any(n == "B4" for n, _ in defences()) else "defences B1–B3"),
               Line2D([], [], marker="o", linestyle="", markerfacecolor=GREY, markeredgecolor="white", markersize=5,
                      label=r"raw $\kappa$ in (%s)" % "abcd"[len(REFS)]),
               Line2D([], [], color="#222222", linewidth=1.2, label="median")]
    fig.legend(handles=handles, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.04), handletextpad=0.3,
               columnspacing=1.2, fontsize=7)
    for d in ("src", "out"):
        os.makedirs(os.path.join(ROOT, "figures", d), exist_ok=True)
    for ext, d in (("svg", "src"), ("pdf", "out"), ("png", "out")):
        p = os.path.join(ROOT, "figures", d, f"ladder_inheritance.{ext}")
        fig.savefig(p, bbox_inches="tight", pad_inches=0.01, dpi=300)
        print("wrote", p)
    for src, _ in REFS:
        print(src, {g: (len(v), round(median(v), 1)) for g, v in data[src].items() if v})
    print("defences", defences())


if __name__ == "__main__":
    main()
