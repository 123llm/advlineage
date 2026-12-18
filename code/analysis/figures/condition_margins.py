# -*- coding: utf-8 -*-
"""Figure: what the attacker's knowledge of the lineage is worth.

    python -I figures/data/condition_margins.py

Three registered comparisons of Section 6.3, one panel each, as paired differences with their intervals:
(a) lineage-calibrated simulated drift against the no-knowledge baseline on the hard kin targets,
(b) the same condition against a lineage-agnostic weight-space ensemble, with the equivalence bounds,
(c) input diversification against that ensemble past the near-kin region.

Reads figures/data/conditions_20261208b.csv, exported from the acceptance run's H3a / H3b / H3c. The rates
themselves are in Table 4; what the table cannot show is the paired difference and its interval, which is the
quantity the hypotheses are about.

Claim: knowing the lineage buys a few points on the hard kin targets and nothing over the ensemble, while the
one large margin anywhere belongs to the condition that uses no drift knowledge at all.
"""
import csv
import io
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
DATA = os.path.join(HERE, "conditions_20261208b.csv")

# the target classes of Fig. 3, same colours and the same diamond for the sibling release
STYLE = {"kin": ("#1F5FA0", "o", "within lineage (R2)"),
         "sibling": ("#CC79A7", "D", "sibling release (R3)"),
         "nonkin": ("#D55E00", "o", "past the boundary (R4–R6)")}
REFERENCE = {"qwen3vl_4b_instruct": "reference B", "qwen25vl_7b": "reference A"}
TOST = 5.0          # the equivalence bounds fixed in advance, in percentage points
XLIM = (-8.6, 20.6)


def rows(panel):
    with io.open(DATA, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["panel"] == panel]


def draw(ax, items, ys):
    """One interval per item: point at the paired difference, bar over its interval."""
    for r, y in zip(items, ys):
        col, mk, _ = STYLE[r["klass"]]
        d, lo, hi = 100 * float(r["diff"]), 100 * float(r["lo"]), 100 * float(r["hi"])
        ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt=mk, markersize=3.4, color=col, ecolor=col,
                    elinewidth=0.9, capsize=1.6, capthick=0.9, markeredgecolor="white",
                    markeredgewidth=0.5, zorder=3)
    ax.axvline(0, color="#999999", linestyle="--", linewidth=0.6, zorder=1)
    ax.set_xlim(*XLIM)
    ax.set_xticks([-5, 0, 5, 10, 15, 20])
    ax.grid(True, axis="x")      # bare ax.grid(axis=...) toggles, and rcParams already switched both on
    ax.grid(False, axis="y")
    ax.tick_params(length=2.5, width=0.6)


def main():
    a = sorted(rows("a"), key=lambda r: float(r["base_rate"]))            # hardest target first
    by_target = {r["target"]: r for r in rows("b")}
    b = [by_target[r["target"]] for r in a]                               # same order, so (a) carries the labels
    pooled = by_target["pooled"]                                          # the comparison the equivalence test ran on
    ya = list(range(len(a) - 1, -1, -1))

    fig = plt.figure(figsize=(7.16, 3.0))
    # fixed margins, no tight bounding box: the target names on both edges need room inside the 516 pt canvas,
    # and the figure then goes into the page at 1:1 instead of being trimmed and scaled back up
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1], height_ratios=[1, 1], wspace=0.07, hspace=0.42,
                          left=0.175, right=0.79, top=0.90, bottom=0.215)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[1, 0], sharex=axA, sharey=axA)
    axC = fig.add_subplot(gs[:, 1], sharex=axA)

    axB.axvspan(-TOST, TOST, color="#E3F1FA", zorder=0)
    draw(axA, a, ya)
    draw(axB, b, ya)
    axA.set_ylim(-0.7, len(a) - 0.3)
    axA.set_yticks(ya)
    axA.set_yticklabels([r["target_display"] for r in a])
    plt.setp(axB.get_yticklabels(), visible=False)
    plt.setp(axA.get_xticklabels(), visible=False)
    axA.set_xlabel("(a) Sim. drift − PGD", labelpad=3)
    axB.set_xlabel("(b) Sim. drift − LGV", labelpad=3)
    # the equivalence criterion was fixed on the pooled comparison, not on the five targets one by one
    axB.text(7.2, 3.0, "pooled over {:,} items\n{:+.1f} [{:+.1f}, {:+.1f}]".format(
        int(pooled["n"]), *(100 * float(pooled[k]) for k in ("diff", "lo", "hi"))).replace("-", "−"),
        fontsize=6.3, color="#777777", ha="left", va="center", linespacing=1.5)

    # (c) is two blocks, one per reference, each ordered by the size of the difference
    c, ys, labels, blocks = [], [], [], []
    y = 0
    for src in ("qwen25vl_7b", "qwen3vl_4b_instruct"):                    # drawn bottom up, so B ends up on top
        block = sorted((r for r in rows("c") if r["source"] == src), key=lambda r: float(r["diff"]))
        for r in block:
            c.append(r)
            ys.append(y)
            labels.append((y, r["target_display"]))
            y += 1
        blocks.append((src, ys[-len(block)], ys[-1]))
        y += 1                                                            # a blank slot between the two blocks
    draw(axC, c, ys)
    axC.set_ylim(-0.7, y - 0.3)
    axC.set_yticks([v for v, _ in labels])
    axC.set_yticklabels([t for _, t in labels])
    axC.yaxis.tick_right()
    axC.set_xlabel("(c) MI+DI − LGV", labelpad=3)
    for src, y0, y1 in blocks:
        axC.text(XLIM[0] + 0.5, (y0 + y1) / 2, REFERENCE[src], fontsize=6.3, color="#777777",
                 style="italic", ha="left", va="center")

    handles = [Line2D([], [], color=col, marker=mk, linestyle="none", markersize=3.4,
                      markeredgecolor="white", markeredgewidth=0.5, label=lab)
               for col, mk, lab in (STYLE["kin"], STYLE["sibling"], STYLE["nonkin"])]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=6.6, bbox_to_anchor=(0.5, 1.0),
               handletextpad=0.4, columnspacing=1.6)
    fig.supxlabel("difference in event rate at 2/255 (percentage points)", fontsize=7.5, y=0.055)

    for ext, d in (("svg", "src"), ("pdf", "out"), ("png", "out")):
        p = os.path.join(ROOT, "figures", d, f"condition_margins.{ext}")
        fig.savefig(p, dpi=300)
        print("wrote", p)
    for name, items in (("a", a), ("b", b), ("c", c)):
        print("panel", name)
        for r in items:
            print(f"   {r['target_display']:<24s} {r['source']:<20s} n={r['n']:>4s} "
                  f"{100 * float(r['diff']):+6.1f} [{100 * float(r['lo']):+6.1f}, {100 * float(r['hi']):+6.1f}] "
                  f"{r['level']}%")


if __name__ == "__main__":
    main()
