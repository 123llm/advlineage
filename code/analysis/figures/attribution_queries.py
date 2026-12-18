# -*- coding: utf-8 -*-
"""Figure: how many probe queries attribution needs.

    python -I figures/data/attribution_queries.py

Accuracy against the number of probe queries per candidate ancestor, one colour per method of making the probes
and one line style per quantity. Reads figures/data/attribution_20261208b.csv, exported from the release's own
attribution reports.

Two quantities, because they answer different questions and only one of them is what the criterion was written
on. Accuracy over all 19 kin endpoints is the registered quantity, and the 0.9 fixed in advance applies to it.
Attributable accuracy counts only the endpoints whose documented ancestor a method's probes cover at all --
five ancestors for PGD, two for the other two -- so it is the one that may be read across methods, and a method
can sit above 0.9 there while failing the criterion. PGD's two curves coincide, since it covers every ancestor.

Claim: ten queries are enough, and the method that attributes best on the endpoints it covers is not the one
that attributes most endpoints.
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
DATA = os.path.join(HERE, "attribution_20261208b.csv")
THRESHOLD = 90.0                      # the prespecified accuracy, docs/protocol.md section 1

# baseline blue, our lineage-calibrated condition vermilion, the published adversarial update green
SERIES = [("pgd", "PGD", "#1F5FA0"), ("dpa_r", "Sim. drift", "#D55E00"), ("pla", "PLA", "#009E73")]


def main():
    with io.open(DATA, encoding="utf-8") as f:
        data = list(csv.DictReader(f))
    ks = sorted({int(r["k"]) for r in data})
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    fig.subplots_adjust(left=0.135, right=0.955, top=0.97, bottom=0.23)

    methods = []
    for key, label, col in SERIES:
        v = sorted((int(r["k"]), 100 * float(r["accuracy"]), 100 * float(r["accuracy_attributable"]),
                    int(r["n_kin_attributable"]), int(r["n_kin"])) for r in data if r["method"] == key)
        if not v:
            continue
        x = [ks.index(k) for k, *_ in v]
        ax.plot(x, [a for _, a, _, _, _ in v], "-", color=col, marker="o", markersize=3.2, zorder=3)
        if any(abs(a - b) > 1e-9 for _, a, b, _, _ in v):      # PGD covers every ancestor: one line, not two
            ax.plot(x, [b for _, _, b, _, _ in v], "--", color=col, marker="s", markersize=3.2,
                    markerfacecolor="white", markeredgewidth=0.9, zorder=3)
        methods.append(Line2D([], [], color=col, linestyle="-", marker="o", markersize=3.2,
                              label=f"{label} ({v[0][3]}/{v[0][4]})"))

    ax.axhline(THRESHOLD, color="#999999", linestyle=":", linewidth=0.8, zorder=1)
    ax.annotate("0.9, fixed in advance", xy=(0.04, THRESHOLD), xytext=(0, 2.5), textcoords="offset points",
                ha="left", va="bottom", fontsize=6.3, color="#777777")
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlim(-0.3, len(ks) - 0.7)
    ax.set_ylim(48, 101)
    ax.set_xlabel("probe queries per candidate ancestor")
    ax.set_ylabel("accuracy (%)")
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    ax.tick_params(length=2.5, width=0.6)
    styles = [Line2D([], [], color="#333333", linestyle="-", marker="o", markersize=3.2,
                     label="all 19 kin endpoints"),
              Line2D([], [], color="#333333", linestyle="--", marker="s", markersize=3.2,
                     markerfacecolor="white", markeredgewidth=0.9, label="the endpoints it covers")]
    ax.add_artist(ax.legend(handles=methods, loc="lower right", fontsize=6.3, handlelength=2.0,
                            borderpad=0.2, labelspacing=0.3, bbox_to_anchor=(1.0, 0.0)))
    ax.legend(handles=styles, loc="lower right", fontsize=6.3, handlelength=2.3, borderpad=0.2,
              labelspacing=0.3, bbox_to_anchor=(1.0, 0.245))

    for ext, d in (("svg", "src"), ("pdf", "out"), ("png", "out")):
        p = os.path.join(ROOT, "figures", d, f"attribution_queries.{ext}")
        fig.savefig(p, dpi=300)
        print("wrote", p)
    for key, label, _ in SERIES:
        v = sorted((int(r["k"]), float(r["accuracy"]), float(r["accuracy_attributable"]), float(r["fpr"]))
                   for r in data if r["method"] == key)
        print(label, [(k, round(a, 4), round(b, 4), f) for k, a, b, f in v])


if __name__ == "__main__":
    main()
