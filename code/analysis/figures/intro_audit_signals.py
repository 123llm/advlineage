"""Introduction data figure (figures_svg.md section 2E): AdvLineage against other signals for separating documented
relatives from pairs outside the lineage. One row per signal, one point per reference-target pair; AUROC on the right.

Data: figures/data/audit_compare.json, written by tables/tab_audit_compare.py (the numbers of Table tab:compare).

    python figures/data/intro_audit_signals.py -> figures/src/intro_audit_signals.svg, figures/out/intro_audit_signals.pdf
"""
import json
import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.dirname(HERE)
mpl.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "font.family": "serif",
                     "font.serif": ["Times New Roman", "Times"], "mathtext.fontset": "stix",
                     "font.size": 7.5, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
                     "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.5,
                     "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 300})

d = json.load(open(os.path.join(HERE, "audit_compare.json")))
auc = {r["signal"]: r["auroc"] for r in d["rows"]}
# bottom to top; the method's two outputs at the bottom on a light-blue band (section 2B)
ROWS = [("AdvLineage IR", r"AdvLineage $\widehat{\mathrm{IR}}$ (ours)", True, "files"),
        ("AdvLineage kappa_adj", r"AdvLineage $\kappa_{\mathrm{adj}}$ (ours)", True, "clean"),
        ("Target ASR", r"Target $\widehat{\mathrm{ASR}}$", False, "files"),
        ("kappa", r"$\kappa$ (error consistency)", False, "clean"),
        ("P(e_t|e_s)", r"$P(e_t\mid e_s)$", False, "clean")]
RED, BLUE = "#D55E00", "#1F5FA0"

fig, ax = plt.subplots(figsize=(3.5, 2.35))
rng = np.random.default_rng(0)
for y, (key, label, ours, _) in enumerate(ROWS):
    c = RED if ours else BLUE
    if ours:
        ax.axhspan(y - 0.45, y + 0.45, color="#E3F1FA", zorder=0, lw=0)
    rel, out = d["scores"][key]["rel"], d["scores"][key]["out"]
    ax.scatter(rel, y + 0.13 + rng.uniform(-0.08, 0.08, len(rel)), s=11, marker="o", facecolor=c,
               edgecolor="white", linewidth=0.4, zorder=3)
    ax.scatter(out, y - 0.13 + rng.uniform(-0.08, 0.08, len(out)), s=11, marker="s", facecolor="white",
               edgecolor=c, linewidth=0.7, zorder=3)
    ax.text(1.17, y, f"{auc[key]:.2f}", va="center", ha="right", fontsize=7.5,
            color=c, fontweight="bold" if ours else "normal")
ax.text(1.17, len(ROWS) - 0.35, "AUROC", va="center", ha="right", fontsize=7)
ax.set_yticks(range(len(ROWS)))
ax.set_yticklabels([r[1] for r in ROWS])
for t, r in zip(ax.get_yticklabels(), ROWS):
    t.set_color(RED if r[2] else "black")
ax.set_ylim(-0.6, len(ROWS) - 0.1)
ax.set_xlim(-0.2, 1.2)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xlabel("Score of the reference-target pair (rate or consistency)")
ax.axvline(1.04, color="#BBBBBB", lw=0.5)
ax.grid(axis="y", visible=False)
for s in ax.spines.values():
    s.set_linewidth(0.6)
h1 = ax.scatter([], [], s=11, marker="o", facecolor="#777777", edgecolor="white", linewidth=0.4)
h2 = ax.scatter([], [], s=11, marker="s", facecolor="white", edgecolor="#777777", linewidth=0.7)
ax.legend([h1, h2], ["documented relative (R1, R2)", "outside the lineage (R4–R6)"], loc="upper center",
          bbox_to_anchor=(0.45, 1.13), ncol=2, handletextpad=0.3, columnspacing=1.0, fontsize=7)
os.makedirs(os.path.join(FIG, "src"), exist_ok=True)
fig.savefig(os.path.join(FIG, "src", "intro_audit_signals.svg"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "out", "intro_audit_signals.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "out", "intro_audit_signals_preview.png"), bbox_inches="tight", dpi=300)
print("ok")
