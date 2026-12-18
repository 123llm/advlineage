# -*- coding: utf-8 -*-
"""Figure: what it costs to break inheritance, and what knowing the hardened checkpoint buys.

    python -I figures/data/breaking_cost.py

x is the clean-accuracy a controlled defence costs its reference, y the event rate on it at 4/255. One line for
an attacker working from the reference alone, one for an attacker holding the defended checkpoint itself.

Both lines are event rates, not inheritance rates: the informed cells have no paired source event, so no
inheritance rate exists for them, and the two series have to be the same quantity. The inheritance rates are in
Table 7 and in the text.

Reads figures/data/breaking_20261208b.csv (H4c's points) and figures/data/cells_main_20261208b.csv (the event
rates). Claim: the cheapest defence that was measured already costs 11.8 points of clean accuracy and still
leaves inheritance above 0.9; the band below two points, where the criterion was written, holds no observation.
"""
import csv
import io
import json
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
BREAK = os.path.join(HERE, "breaking_20261208b.csv")
CELLS = os.path.join(HERE, "cells_main_20261208b.csv")
REV4 = os.path.join(HERE, "rev4.json")      # tables/tab_defence.py: FARE (B4) and the white-box attacks on B2-B4
WHITE = "#009E73"
UNINFORMED, INFORMED = "#1F5FA0", "#D55E00"
SHORT = {"qwen3vl_4b_instruct@C3#nf4_llm": "re-quantized", "qwen3vl_4b_instruct@B1": "B1",
         "qwen3vl_4b_instruct@B2": "B2", "qwen3vl_4b_instruct@B3": "B3"}


def load(path):
    with io.open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rate(cells, source, victim, method_prefix):
    """The event rate of one cell: O1, 4/255, the whole pool, test split."""
    for r in cells:
        if (r["source_model"] == source and r["victim_model"] == victim and r["objective"] == "O1"
                and r["epsilon"] == "4" and r["dataset"] == "all" and r["split"] == "test"
                and r["method"].startswith(method_prefix) and r["asr"]):
            return 100 * float(r["asr"]), int(r["num_valid"]), r["method"]
    return None


def main():
    pts, cells = load(BREAK), load(CELLS)
    source = pts[0]["source"]
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    fig.subplots_adjust(left=0.135, right=0.975, top=0.97, bottom=0.235)

    ax.axvspan(0, 2, color="#E3F1FA", zorder=0)
    ax.annotate("no observation in the band\nthe criterion names", xy=(3.2, 46), fontsize=6.3, color="#777777",
                ha="left", va="center", linespacing=1.4)

    series = {UNINFORMED: ("from the reference alone", "o", "-", "pgd"),
              INFORMED: ("holding the defended checkpoint", "s", "--", "dpa_k-")}
    for col, (label, mk, ls, prefix) in series.items():
        xs, ys = [], []
        if prefix == "pgd":                                    # the reference itself, at no cost
            own = rate(cells, source, source, "pgd")
            if own:
                xs.append(0.0)
                ys.append(own[0])
        for p in pts:
            got = rate(cells, source, p["target"], prefix)
            if got is None:
                print("no cell for", p["target"], prefix)
                continue
            xs.append(float(p["clean_drop_pp"]))
            ys.append(got[0])
        # markers only: a line across the gap from 17.4 to 37.6 would draw a curve through nothing measured
        ax.plot(xs, ys, linestyle="none", color=col, marker=mk, markersize=4.2, markerfacecolor="white",
                markeredgewidth=1.0, label=label, zorder=3)

    rev = json.load(open(REV4)) if os.path.isfile(REV4) else None
    if rev:
        b4 = rev["defence"].get("B4")
    if rev and b4:
        ax.plot([b4["clean_drop_pp"]], [100 * b4["blind_asr"]], linestyle="none", color=UNINFORMED, marker="o",
                markersize=4.2, markerfacecolor="white", markeredgewidth=1.0, zorder=3)
        ax.annotate("B4", xy=(b4["clean_drop_pp"], 100 * b4["blind_asr"]), xytext=(0, 6), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.3, color="#555555")
    if rev:
        wx, wy = [], []
        for tag in ("B2", "B3", "B4"):
            w = rev["white"].get(tag)
            if w and w.get("best_e4_T100") is not None and tag in rev["defence"]:
                wx.append(rev["defence"][tag]["clean_drop_pp"])
                wy.append(100 * w["best_e4_T100"])
        ax.plot(wx, wy, linestyle="none", color=WHITE, marker="^", markersize=4.4, markerfacecolor="white",
                markeredgewidth=1.0, label="white-box on the defended checkpoint", zorder=3)
    # name each defence above the higher of its two points; B2 and B3 sit two points apart, so they lean apart
    LEAN = {"qwen3vl_4b_instruct@B2": (-3, "right"), "qwen3vl_4b_instruct@B3": (3, "left")}
    for p in pts:
        both = [r[0] for r in (rate(cells, source, p["target"], "pgd"),
                               rate(cells, source, p["target"], "dpa_k-")) if r]
        if not both:
            continue
        dx, ha = LEAN.get(p["target"], (0, "center"))
        ax.annotate(SHORT.get(p["target"], p["target_display"]), xy=(float(p["clean_drop_pp"]), max(both)),
                    xytext=(dx, 6), textcoords="offset points", ha=ha, va="bottom", fontsize=6.3,
                    color="#555555")
    own = rate(cells, source, source, "pgd")
    if own:
        ax.annotate("reference itself", xy=(0, own[0]), xytext=(5, -2), textcoords="offset points",
                    ha="left", va="top", fontsize=6.3, color="#555555")

    ax.set_xlabel("clean accuracy given up (percentage points)")
    ax.set_ylabel("event rate at $4/255$ (%)")
    ax.set_xlim(-1.5, 43)
    ax.set_ylim(-5, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    ax.tick_params(length=2.5, width=0.6)
    ax.legend(loc="upper right", fontsize=6.3, handlelength=1.4, borderpad=0.2, labelspacing=0.3)

    for ext, d in (("svg", "src"), ("pdf", "out"), ("png", "out")):
        q = os.path.join(ROOT, "figures", d, f"breaking_cost.{ext}")
        fig.savefig(q, dpi=300)
        print("wrote", q)
    for p in pts:
        u, i = rate(cells, source, p["target"], "pgd"), rate(cells, source, p["target"], "dpa_k-")
        print(f"{p['target_display']:<28s} cost {p['clean_drop_pp']:>5s} pp | ir {float(p['ir']):.3f} "
              f"| uninformed {u and round(u[0], 1)} (n={u and u[1]}) | informed {i and round(i[0], 1)} "
              f"(n={i and i[1]}, {i and i[2]})")


if __name__ == "__main__":
    main()
