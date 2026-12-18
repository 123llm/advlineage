# -*- coding: utf-8 -*-
"""Tables 5 and 6, built here from the same data files the figures read.

    python -I tables/build_local.py

Tables 3 and 4 are written by advlineage/stats/tables.py on the cluster, because they need every cell summary of
the release. These two need only what is already in this repository -- figures/data/cells_main_20261208b.csv,
attribution_20261208b.csv and breaking_20261208b.csv, all exported from release main_20261208b -- so they are
built here, where the wording can be checked against the text that cites them.

  tab5_ablations.tex    (a) the parts of the drift prior, (b) the bound                             (6.5)
  tab6_attribution.tex  (a) attribution from probe responses, (b) what breaking inheritance costs   (6.4)
  tabS1_dev_selection.tex  the development search behind every frozen hyperparameter   (supplementary)

The numbers in the file names are the outline's, as in tab3_rungs.tex and tab4_methods__*.tex, not the numbers
LaTeX prints: those run one higher, because the roster and manifest tables of Section 5 come first.
"""
import csv
import io
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "figures", "data")
CELLS = os.path.join(DATA, "cells_main_20261208b.csv")
ATTRIB = os.path.join(DATA, "attribution_20261208b.csv")
BREAK = os.path.join(DATA, "breaking_20261208b.csv")

B = "qwen3vl_4b_instruct"
SIB = "qwen3vl_4b_thinking"
# the four targets every ablation condition was run on, in the order the text introduces them
ABL_TARGETS = [(B, "Reference"), (f"{B}@C3", "C3"), (f"{B}@interp:{SIB}:0.5", "Interp."), (SIB, "Sibling")]
# attack.py line 81: dpa_k is the mix (1,0,0), dpa_r is (0,1,0), plain dpa is the 1:1:1 mix of all three
# branches, and dpa_noprofile is that same mix without the module-level profile match (line 78)
ABL_ROWS = [("pgd", "PGD"), ("lgv", "LGV ensemble"), ("dpa_r", "Simulated (R)"), ("dpa_k", "Known drift (K)"),
            ("dpa", "All three branches"), ("dpa_noprofile", r"\quad no profile match")]
NEAR, FAR = ("R1", "R2"), ("R4", "R5", "R6")
PROBE = [("pgd", "PGD"), ("dpa_r", "Sim.\\ drift"), ("pla", "PLA")]
SHORT = {f"{B}@C3#nf4_llm": "Re-quantized", f"{B}@B1": "B1", f"{B}@B2": "B2", f"{B}@B3": "B3"}


def load(path):
    with io.open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pct(x, nd=1):
    return "--" if x is None else f"{100 * float(x):.{nd}f}"


def cell(cells, **kw):
    """The one cell matching every field given; None when it was not run."""
    for r in cells:
        if all(r[k] == v for k, v in kw.items()):
            return r
    return None


def ablation_block(cells):
    lines = [r"\multicolumn{5}{@{}l}{(a) Parts of the drift prior: event rate (\%) at $2/255$} \\",
             "Condition & " + " & ".join(n for _, n in ABL_TARGETS) + r" \\", r"\midrule"]
    ns = []
    for method, label in ABL_ROWS:
        vals = []
        for target, _ in ABL_TARGETS:
            c = cell(cells, method=method, victim_model=target, source_model=B, objective="O1",
                     epsilon="2", dataset="all", split="test")
            vals.append(pct(c["asr"]) if c else "--")
            if method == "pgd" and c:
                ns.append(c["num_valid"])
        lines.append(f"{label} & " + " & ".join(vals) + r" \\")
    lines.append(r"\addlinespace")
    lines.append("Eligible items & " + " & ".join(ns) + r" \\")
    return lines


def bound_block(cells):
    """Inheritance by rung at each bound, over the targets that were measured at all three."""
    rows = [r for r in cells if r["method"] == "pgd" and r["objective"] == "O1" and r["dataset"] == "all"
            and r["split"] == "test" and r["target_kind"] == "model" and r["ir"] and int(r["ir_den"]) >= 50]
    by_key = {}
    for r in rows:
        by_key.setdefault((r["source_model"], r["victim_model"]), {})[r["epsilon"]] = r
    common = {k: v for k, v in by_key.items() if {"2", "4", "8"} <= set(v)}
    n_near = sum(1 for v in common.values() if v["2"]["rung"] in NEAR)
    n_far = sum(1 for v in common.values() if v["2"]["rung"] in FAR)
    lines = [r"\addlinespace",
             r"\multicolumn{5}{@{}l}{(b) Bound: inheritance rate (\%)} \\",
             r"Bound & \multicolumn{2}{c}{Near kin} & \multicolumn{2}{c}{Far} \\",
             r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
             r" & median & lowest & median & highest \\", r"\midrule"]
    for eps in ("2", "4", "8"):
        near = [float(v[eps]["ir"]) for v in common.values() if v[eps]["rung"] in NEAR]
        far = [float(v[eps]["ir"]) for v in common.values() if v[eps]["rung"] in FAR]
        lines.append(f"${eps}/255$ & {pct(statistics.median(near))} & {pct(min(near))} & "
                     f"{pct(statistics.median(far))} & {pct(max(far))}" + r" \\")
    lines.append(r"\addlinespace")
    lines.append(rf"Targets & \multicolumn{{2}}{{r}}{{{n_near} near}} & "
                 rf"\multicolumn{{2}}{{r}}{{{n_far} far}} \\")
    return lines


def table5(cells):
    body = ablation_block(cells) + bound_block(cells)
    return "\n".join([r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}", r"\toprule"]
                     + body + [r"\bottomrule", r"\end{tabular*}"])


def attribution_block(attrib):
    # the false-positive rate is 0.0 for every method on all three unrelated endpoints, so it is one number for
    # the caption rather than a column of zeros
    lines = [r"\multicolumn{5}{@{}l}{(a) Attribution from probe responses} \\",
             r"Probe & Ancestors & \multicolumn{2}{c}{Accuracy at $k=10$} & $k=20$ \\",
             r"\cmidrule(lr){3-4}",
             r" & covered & all 19 & covered & all 19 \\", r"\midrule"]
    for method, label in PROBE:
        rs = {int(r["k"]): r for r in attrib if r["method"] == method}
        a, b = rs[10], rs[20]
        lines.append(f"{label} & {a['covered_ancestors']} & {pct(a['accuracy'])} & "
                     f"{pct(a['accuracy_attributable'])} & {pct(b['accuracy'])}" + r" \\")
    return lines


def breaking_block(cells, brk):
    lines = [r"\addlinespace",
             r"\multicolumn{5}{@{}l}{(b) Breaking inheritance, at $4/255$} \\",
             r"Variant & Clean given up & IR & \multicolumn{2}{c}{Event rate} \\",
             r"\cmidrule(lr){4-5}",
             r" & (pp) & & blind & informed \\", r"\midrule"]
    own = cell(cells, method="pgd", victim_model=B, source_model=B, objective="O1", epsilon="4",
               dataset="all", split="test")
    lines.append(f"Reference itself & 0.0 & -- & {pct(own['asr'])} & --" + r" \\")
    for p in brk:
        blind = cell(cells, method="pgd", victim_model=p["target"], source_model=B, objective="O1",
                     epsilon="4", dataset="all", split="test")
        informed = next((r for r in cells if r["victim_model"] == p["target"] and r["source_model"] == B
                         and r["method"].startswith("dpa_k-") and r["objective"] == "O1"
                         and r["epsilon"] == "4" and r["dataset"] == "all" and r["split"] == "test"), None)
        lines.append(f"{SHORT.get(p['target'], p['target_display'])} & "
                     f"{float(p['clean_drop_pp']):.1f} & {pct(p['ir'])} & "
                     f"{pct(blind['asr']) if blind else '--'} & "
                     f"{pct(informed['asr']) if informed else '--'}" + r" \\")
    return lines


def table6(cells, attrib, brk):
    body = attribution_block(attrib) + breaking_block(cells, brk)
    return "\n".join([r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}", r"\toprule"]
                     + body + [r"\bottomrule", r"\end{tabular*}"])


# the development search of protocol section 5: every configuration that was run, with the tag it was recorded
# under. Tag meanings come from scripts/s11_hpsearch{,2,3}.sh in the code repository.
DEV_ORDER = ["pgd", "mi_di", "lgv", "rna", "sea_fts", "dpa_r", "dpa_k", "dpa", "pla"]
DEV_LABEL = {
    "pgd": "PGD, no hyperparameter",
    "mi_di": "MI+DI, defaults", "mi_di-mo05": r"\quad momentum $0.5$",
    "mi_di-p03": r"\quad diversity probability $0.3$", "mi_di-p07": r"\quad diversity probability $0.7$",
    "mi_di-s08": r"\quad minimum scale $0.8$", "mi_di-p07s08": r"\quad probability $0.7$, scale $0.8$",
    "lgv": "LGV, defaults", "lgv-n2": r"\quad $n=2$", "lgv-n4": r"\quad $n=4$",
    "rna-s001": r"RNA, $\sigma=0.01$", "rna-s003": r"\quad $\sigma=0.03$", "rna-s01": r"\quad $\sigma=0.1$",
    "sea_fts-s01": r"SEA-FTS, $\sigma=0.1$", "sea_fts-s03": r"\quad $\sigma=0.3$",
    "sea_fts-s05": r"\quad $\sigma=0.5$",
    "dpa_r": "Simulated drift (R)", "dpa_r-a10": r"\quad $\alpha_{\max}=1.0$",
    "dpa_r-a20": r"\quad $\alpha_{\max}=2.0$", "dpa_r-a30": r"\quad $\alpha_{\max}=3.0$",
    "dpa_r-k05": r"\quad $\kappa=0.5$", "dpa_r-k20": r"\quad $\kappa=2.0$",
    "dpa_k-def": "Known drift (K)",
    "dpa": "All branches, $1{:}1{:}1$", "dpa-m110": r"\quad mix $1{:}1{:}0$",
    "dpa-m011": r"\quad mix $0{:}1{:}1$", "dpa-e01": r"\quad $\eta=0.1$",
    "dpa-m011e01": r"\quad mix $0{:}1{:}1$, $\eta=0.1$",
    "pla-b1e5": r"PLA, $\beta=10^{-5}$", "pla-b1e4": r"\quad $\beta=10^{-4}$",
    "pla-b1e3": r"\quad $\beta=10^{-3}$",
}


def table_dev(dev):
    """Every configuration of the development search, in the order the conditions appear in the paper."""
    lines = [r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}", r"\toprule",
             r"Configuration & C3 & Interp.\ 0.5 & Score & Reference \\", r"\midrule"]
    seen = set()
    for fam in DEV_ORDER:
        rows = [r for r in dev if r["family"] == fam]
        if not rows:
            continue
        if seen:
            lines.append(r"\addlinespace")
        seen.add(fam)
        # the head configuration of a family first, then its variants by score: the indented labels
        # only read as variants if something un-indented stands above them
        for r in sorted(rows, key=lambda r: (DEV_LABEL.get(r["method"], "").startswith(chr(92) + "quad"),
                                             -float(r["score"]))):
            label = DEV_LABEL.get(r["method"], r["method"].replace("_", r"\_"))
            cells = [pct(r["c3"]), pct(r["interp"]), pct(r["score"]),
                     pct(r["source"]) if r["source"] else "--"]
            if r["selected"] == "1":
                label, cells[2] = label + r"$^{\dagger}$", r"\textbf{" + cells[2] + "}"
            lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    n = [r for r in dev if r["method"] == "pgd"][0]
    lines += [r"\addlinespace", f"Eligible items & {n['c3_n']} & {n['interp_n']} & & " + r"\\",
              r"\bottomrule", r"\end{tabular*}"]
    return "\n".join(lines)


def main():
    cells, attrib, brk = load(CELLS), load(ATTRIB), load(BREAK)
    dev = load(os.path.join(DATA, "dev_selection.csv"))
    for name, text in (("tab5_ablations.tex", table5(cells)),
                       ("tab6_attribution.tex", table6(cells, attrib, brk)),
                       ("tabS1_dev_selection.tex", table_dev(dev))):
        p = os.path.join(HERE, name)
        with io.open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(text + "\n")
        print("wrote", p)
        print(text)
        print()


if __name__ == "__main__":
    main()
