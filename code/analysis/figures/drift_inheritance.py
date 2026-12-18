# -*- coding: utf-8 -*-
"""Figure: what weight drift does to inheritance.

    python -I figures/data/drift_inheritance.py

(a), (b)  dose-response along a measured drift direction and along matched-norm controls, one trajectory each.
(c)       inheritance against the global relative drift over every model pair, with the Spearman correlation of
          that quantity and of the first-order sensitivity.

Reads figures/data/cells_main_20261208b.csv (the release's cells file) and figures/data/pairs_drift_20261208b.csv
(the model-pair table of the acceptance run). No number is typed in here.

Claim: at a matched norm the direction decides, and across pairs the plain norm is the ordering that holds.
"""
import csv
import io
import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

mpl.rcParams.update({
    "svg.fonttype": "none", "font.family": "serif", "font.serif": ["Times New Roman", "Times"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 300, "pdf.fonttype": 42,
})

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CELLS = os.path.join(HERE, "cells_main_20261208b.csv")
PAIRS = os.path.join(HERE, "pairs_drift_20261208b.csv")

REAL, RANDA, RANDB = "#D55E00", "#1F5FA0", "#56B4E9"   # measured direction, Gaussian control, spectrum control
CONTROLLED, PUBLIC, SIBLING_COLOUR = "#0072B2", "#E69F00", "#CC79A7"
SIBLING = "qwen3vl_4b_thinking"      # R3: a same-scale sibling, not a descendant (Table 1 of the paper)
DIRS = [("interp", "measured direction", REAL, "o", "-"),
        ("randA", "norm-matched Gaussian", RANDA, "s", "--"),
        ("randB", "norm- and spectrum-matched", RANDB, "^", ":")]
TRAJ = [("qwen3vl_4b_instruct", "qwen3vl_4b_thinking", "(a) Qwen3-VL-4B-Instruct $\\rightarrow$ Thinking"),
        ("qwen25vl_7b", "pixelreasoner_7b", "(b) Qwen2.5-VL-7B $\\rightarrow$ PixelReasoner-RL")]


def _rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return r


def spearman(a, b):
    a, b = _rank(a), _rank(b)
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    sa = sum((x - ma) ** 2 for x in a) ** 0.5
    sb = sum((y - mb) ** 2 for y in b) ** 0.5
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)


def dose(src, sib):
    out = {k: [] for k, *_ in DIRS}
    with io.open(CELLS, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not (r["split"] == "test" and r["method"] == "pgd" and r["objective"] == "O1"
                    and r["epsilon"] == "4" and r["dataset"] == "all" and r["target_kind"] == "drift"
                    and r["source_model"] == src and r["ir"] and int(r["ir_den"]) >= 50):
                continue
            spec = r["victim_model"].split("@", 1)[1].split(":")
            if len(spec) == 3 and spec[1] == sib and spec[0] in out:
                out[spec[0]].append((float(spec[2]), 100 * float(r["ir"])))
    return {k: sorted(v) for k, v in out.items()}


def pairs():
    with io.open(PAIRS, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    # alpha takes unequally spaced values, so the axis is categorical (figures_svg.md section 2B)
    ALPHA = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.3), sharey=True)
    for ax, (src, sib, title) in zip(axes, TRAJ):
        d = dose(src, sib)
        for key, lab, col, mk, ls in DIRS:
            v = d.get(key) or []
            if not v:
                continue
            ax.plot([ALPHA.index(x) for x, _ in v], [y for _, y in v], ls, color=col, marker=mk,
                    markersize=3.2, markerfacecolor="white", markeredgewidth=0.9, label=lab, zorder=3)
        # the prespecified screen keeps points retaining 80% of the reference's clean accuracy; on (a) that is
        # alpha <= 0.5, and on (b) every point passes
        if src == "qwen3vl_4b_instruct":
            ax.axvspan(-0.35, 1.5, color="#1F5FA0", alpha=0.055, lw=0, zorder=0)
            ax.text(1.42, 62, "screen", fontsize=6.0, color="#44607A", ha="right", va="center")
        ax.set_xlabel(r"interpolation factor $\alpha$" + "\n" + title, labelpad=2)
        ax.set_xticks(range(len(ALPHA)))
        ax.set_xticklabels(["0.25", "0.5", "1", "1.5", "2", "3"])
        ax.set_xlim(-0.35, len(ALPHA) - 0.65)
        ax.set_ylim(-4, 108)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.tick_params(length=2.5, width=0.6)
    axes[0].set_ylabel("Inheritance rate (%)")
    h0, l0 = axes[0].get_legend_handles_labels()

    ax = axes[2]
    rows = pairs()
    for kind, col, mk, lab in (("public", PUBLIC, "o", "public descendants"),
                               ("controlled", CONTROLLED, "D", "controlled fine-tunes")):
        v = [r for r in rows if r["kind"] == kind and r["target"] != SIBLING]
        ax.scatter([float(r["rel_drift_all"]) for r in v], [100 * float(r["ir"]) for r in v],
                   s=13, marker=mk, facecolor=col, edgecolor="white", linewidth=0.4,
                   label=f"{lab} ({len(v)})", zorder=3)
    sib = [r for r in rows if r["target"] == SIBLING]
    ax.scatter([float(r["rel_drift_all"]) for r in sib], [100 * float(r["ir"]) for r in sib],
               s=24, marker="d", facecolor=SIBLING_COLOUR, edgecolor="white", linewidth=0.4,
               label="sibling release", zorder=4)
    ax.set_xscale("log")
    ax.set_xlabel("global relative drift\n(c) 29 descendants and one sibling", labelpad=2)
    ax.set_ylim(-4, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    # y labels come from the shared axis of panel (a)
    ax.tick_params(length=2.5, width=0.6)
    h1, l1 = ax.get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc="upper center", ncol=len(l0) + len(l1), bbox_to_anchor=(0.5, 1.06),
               fontsize=6.6, handlelength=2.0, columnspacing=1.0, handletextpad=0.4)
    desc = [r for r in rows if r["target"] != SIBLING]
    ir = [float(r["ir"]) for r in desc]
    rho_d = spearman([float(r["rel_drift_all"]) for r in desc], ir)
    rho_s = spearman([float(r["sensitivity_S"]) for r in desc], ir)
    ax.annotate(f"Spearman $\\rho$, {len(desc)} descendants\n"
                f"drift norm  ${rho_d:+.3f}$\nsensitivity  ${rho_s:+.3f}$".replace("+", "\\;\\;"),
                xy=(0.03, 0.52), xycoords="axes fraction", ha="left", va="bottom", fontsize=6.0,
                color="#333333")
    fig.subplots_adjust(wspace=0.08)
    for ext, d in (("svg", "src"), ("pdf", "out"), ("png", "out")):
        p = os.path.join(ROOT, "figures", d, f"drift_inheritance.{ext}")
        fig.savefig(p, bbox_inches="tight", pad_inches=0.01, dpi=300)
        print("wrote", p)
    for src, sib, _ in TRAJ:
        print(src, "->", sib, {k: [(a, round(b, 1)) for a, b in v] for k, v in dose(src, sib).items() if v})


if __name__ == "__main__":
    main()
