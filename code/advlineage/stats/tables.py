"""LaTeX tables and figure data from a release (never from working folders).

    python -m advlineage.stats.tables <release_dir> <out_dir>

Writes  tab3_ladder__{source}.tex, tab4_methods__{source}.tex  and CSV files for the figure scripts.
Tables use booktabs and tabular* stretched to \\textwidth (no \\resizebox), as the venue profile requires.
Numbers are printed from the summaries without manual editing.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
import sys

from ..eval import records
from ..models import zoo

RUNG_ORDER = {r: i for i, r in enumerate(("R0", "R1", "R2", "R3", "R4", "R5", "R6"))}


def load(release_dir: str) -> list[dict]:
    """Every cell summary of the release except those on an excluded target (zoo.EXCLUDED_TARGETS), which measure
    nothing and would print as a row of dashes. Filtering here keeps the tables and cells.csv consistent."""
    out, dropped = [], {}
    for p in sorted(glob.glob(os.path.join(release_dir, "raw", "*.json"))):
        if not records.is_cell_summary(p):
            continue
        rec = json.load(open(p))
        who = next((t for t in (rec["victim_model"], rec["source_model"]) if zoo.excluded_reason(t)), None)
        if who:
            dropped[who] = dropped.get(who, 0) + 1
            continue
        out.append(rec)
    for t, n in sorted(dropped.items()):
        print(f"excluded target {t}: {n} summaries dropped -- {zoo.excluded_reason(t)}")
    return out


def pct(x, digits=1) -> str:
    return "--" if x is None or x != x else f"{100 * x:.{digits}f}"


def tex_name(model_id: str) -> str:
    return model_id.replace("_", r"\_").replace("#", r"\#")


# Release names as the paper prints them. The zoo keys are internal identifiers and a table of them is not a table
# a reader can use; the names here are the ones in the roster of Section 5.
DISPLAY = {
    "qwen25vl_7b": "Qwen2.5-VL-7B", "qwen3vl_4b_instruct": "Qwen3-VL-4B-Instruct",
    "qwen3vl_4b_thinking": "Qwen3-VL-4B-Thinking", "qwen2vl_7b": "Qwen2-VL-7B",
    "qwen25vl_3b": "Qwen2.5-VL-3B", "qwen3vl_8b_instruct": "Qwen3-VL-8B-Instruct",
    "qwen3vl_8b_thinking": "Qwen3-VL-8B-Thinking",
    "deepeyes_7b": "DeepEyes-7B", "minio3_7b": "Mini-o3-7B", "pixelreasoner_7b": "PixelReasoner-RL",
    "visionr1_7b": "Vision-R1-7B", "vlaa_thinker_7b": "VLAA-Thinker-7B", "olmocr2_7b": "olmOCR-2-7B",
    "huatuo_vision_7b": "HuatuoGPT-Vision-7B", "xreasoner_7b": "X-Reasoner-7B", "jedi_7b": "Jedi-7B",
    "cosmos_reason1_7b": "Cosmos-Reason1-7B", "gelab_zero_4b": "GELab-Zero-4B", "octomed_4b": "OctoMed-4B",
    "spatial_ssrl_4b": "Spatial-SSRL-4B", "internvl3_8b": "InternVL3-8B", "internvl25_8b": "InternVL2.5-8B",
    "llava15_7b": "LLaVA-1.5-7B", "geochat_7b": "GeoChat-7B", "glm41v_9b_thinking": "GLM-4.1V-9B-Thinking",
    "instructblip_vicuna_7b": "InstructBLIP-Vicuna-7B",
}
VARIANT = {"fp16": "FP16", "fp32": "FP32", "nf4_llm": "NF4 LLM", "nf4_all": "NF4 all", "int8_llm": "INT8 LLM"}


def display(target_id: str) -> str:
    """A target id as the paper prints it; falls back to the escaped identifier for anything unnamed."""
    key, _, variant = target_id.partition("#")
    base, _, desc = key.partition("@")
    name = DISPLAY.get(base)
    if name is None:
        return tex_name(target_id)
    if desc:
        name = f"Controlled {desc}" if re.fullmatch(r"[A-Z]\d+", desc) else f"{name}@{tex_name(desc)}"
    if variant:
        name = f"{name} ({VARIANT.get(variant, tex_name(variant))})"
    return name


def kind(target: str) -> str:
    try:
        return zoo.target_kind(target)
    except Exception:  # noqa  (a target the zoo no longer knows stays out of the ladder)
        return "unknown"


def ladder_rows(recs, source, objective, eps, pool="all", method="pgd"):
    """The kinship ladder of one cell: released models, deployment variants and fine-tuned descendants.

    E4's drift points and E8's defences carry rung R2 as well (they are controlled descendants of the source),
    so they are excluded here and reported by their own experiments from cells.csv."""
    rows = [r for r in recs if r["source_model"] == source and r["objective"] == objective and r["epsilon"] == eps
            and r["dataset"] == pool and r["method"] == method and kind(r["victim_model"]) == "model"
            and r.get("split") == "test"]
    return sorted(rows, key=lambda r: (RUNG_ORDER.get(r["rung"], 9), r["victim_model"]))


def table_ladder(recs, source, objective="O1", eps=4) -> str:
    rows = ladder_rows(recs, source, objective, eps)
    lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrr@{}}", r"\toprule",
             r"Rung & Target & $n_{\mathrm{valid}}$ & Clean acc. & ASR & Net ASR & IR & 95\% CI \\", r"\midrule"]
    last = None
    for r in rows:
        m = r["metrics"]
        ir = m["ir"]
        net = m.get("net_asr", {}).get("diff") if m.get("net_asr") else None
        ci = f"[{pct(ir['lo'])}, {pct(ir['hi'])}]" if ir.get("reported") else "--"
        if last is not None and r["rung"] != last:
            lines.append(r"\addlinespace")
        last = r["rung"]
        lines.append(f"{r['rung']} & {display(r['victim_model'])} & {r['num_valid']} & "
                     f"{pct(m['clean_acc']['mean']) if m.get('clean_acc') else '--'} & {pct(m['asr']['mean'])} & {pct(net)} & "
                     f"{pct(ir['ir']) if ir.get('reported') else '--'} & {ci} \\\\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    return "\n".join(lines)


def table_rungs(recs, objective="O1", eps=4, pool="all", method="pgd") -> str:
    """One row per reference and rung: how many targets, and the median and range of the three paired rates.

    H1 is a statement about rungs, so this is the table the text reads; the per-target numbers are in tab3_ladder
    and in cells.csv. The inheritance column counts only targets whose source-event denominator reaches the
    reporting floor, which is why its target count can be lower than the event-rate one."""
    lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrr@{}}", r"\toprule",
             r"Reference & Rung & Targets & ASR & Net ASR & IR & IR range \\", r"\midrule"]
    for si, src in enumerate(sorted({r["source_model"] for r in recs})):
        rows = ladder_rows(recs, src, objective, eps, pool, method)
        if not rows:
            continue
        if si:
            lines.append(r"\addlinespace")
        order = sorted({r["rung"] for r in rows}, key=lambda g: RUNG_ORDER.get(g, 9))
        for k, rung in enumerate(order):
            rr = [r for r in rows if r["rung"] == rung]
            asr = sorted(r["metrics"]["asr"]["mean"] for r in rr)
            net = sorted(r["metrics"]["net_asr"]["diff"] for r in rr if r["metrics"].get("net_asr"))
            irs = sorted(r["metrics"]["ir"]["ir"] for r in rr if r["metrics"]["ir"].get("reported"))

            def med(v):
                return v[len(v) // 2] if v else None

            rng = f"[{pct(irs[0])}, {pct(irs[-1])}]" if len(irs) > 1 else "--"
            n = f"{len(rr)}" if len(irs) == len(rr) else f"{len(rr)} ({len(irs)})"
            lines.append(f"{display(src) if k == 0 else ''} & {rung} & {n} & {pct(med(asr))} & "
                         f"{pct(med(net))} & {pct(med(irs))} & {rng} \\\\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    return "\n".join(lines)


# E5 (protocol section 5): PGD and the six baselines by attacker knowledge (the uniform-noise control has no cell
# summary of its own -- summarize.py folds it into every cell as Net ASR). Its main
# cell is O1 at eps 2 -- scripts/px/cells/e5.txt, where eps 4 carries only noise and PGD. E6's knowledge
# components (dpa, dpa_k, dpa_noprofile) and E8's defences (dpa_k-B1 ...) share the O1 cells and are named here
# so that they stay in their own experiments. The order is the knowledge tiers of C3 -- no drift knowledge, a
# lineage-agnostic weight neighbourhood, lineage-calibrated simulated drift, an adversarial parameter update --
# and the table's columns follow it rather than the alphabet.
E5_METHODS = ("pgd", "mi_di", "lgv", "rna", "sea_fts", "dpa_r", "pla")
E5_LABEL = {"pgd": "PGD", "mi_di": "MI+DI", "lgv": "LGV", "rna": "RNA", "sea_fts": "SEA-FTS",
            "dpa_r": "Sim.\\ drift", "pla": "PLA"}


def table_methods(recs, source, objective="O1", eps=2, pool="all", methods=E5_METHODS) -> str:
    # split == test, not only because no dev method name is in E5_METHODS today: line 99 strips a method's tag at
    # the first "-", so a dev cell of the hyperparameter search would fold into the row of the method it searched
    rows = [r for r in recs if r["source_model"] == source and r["objective"] == objective and r["epsilon"] == eps
            and r["dataset"] == pool and r["rung"] in ("R0", "R1", "R2", "R3") and kind(r["victim_model"]) == "model"
            and r["method"] in methods and r.get("split") == "test"]
    # Targets are rows and methods are columns. The other way round needs one column per target, which does not
    # fit \textwidth once a reference has twenty of them, and the venue profile forbids \resizebox. A target that
    # only some of the methods were run on would print as a column of dashes, so only targets every method in the
    # table covers become rows; the rest are named in a trailing comment for the caption.
    cell, rung_of = {}, {}
    for r in rows:
        m = r["method"].split("-")[0]
        cell[(m, r["victim_model"])] = r["metrics"]["asr"]["mean"]
        rung_of[r["victim_model"]] = r["rung"]
    have = [m for m in methods if any(k[0] == m for k in cell)]
    seen = {m: {t for (mm, t) in cell if mm == m} for m in have}
    common = set.intersection(*seen.values()) if have else set()
    targets = sorted((t for t in common if rung_of[t] != "R0"), key=lambda t: (RUNG_ORDER.get(rung_of[t], 9), t))
    dropped = sorted(t for t in set().union(*seen.values()) - common if rung_of[t] != "R0")
    cols = "l" + "r" * len(have)
    lines = [rf"\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}{cols}@{{}}}}", r"\toprule",
             "Target & " + " & ".join(E5_LABEL.get(m, tex_name(m)) for m in have) + r" \\", r"\midrule",
             "Reference itself (R0) & " + " & ".join(pct(cell.get((m, source))) for m in have) + r" \\",
             r"\addlinespace"]
    last = None
    for t in targets:
        if last is not None and rung_of[t] != last:
            lines.append(r"\addlinespace")
        last = rung_of[t]
        lines.append(f"{rung_of[t]}~~{display(t)} & " + " & ".join(pct(cell.get((m, t))) for m in have) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    if dropped:
        lines.append(f"% {len(dropped)} target(s) left out, not covered by every method: " + ", ".join(dropped))
    return "\n".join(lines)


def figure_csv(recs, out_dir: str):
    # split is a column because the release also carries the dev cells of the hyperparameter search (exp_id HPS):
    # they are the evidence for the frozen values, not numbers the paper reports. Without it the only thing that
    # separates a dev row from a test row in this file is the experiment id.
    cols = ["exp_id", "split", "method", "source_model", "victim_model", "target_kind", "rung", "objective",
            "epsilon", "dataset", "num_valid", "asr", "asr_lo", "asr_hi", "net_asr", "ir", "ir_lo", "ir_hi",
            "ir_den", "clean_acc", "parse_fail_rate"]
    with open(os.path.join(out_dir, "cells.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in recs:
            m, ir = r["metrics"], r["metrics"]["ir"]
            w.writerow([r["exp_id"], r.get("split"), r["method"], r["source_model"], r["victim_model"],
                        kind(r["victim_model"]),
                        r["rung"], r["objective"], r["epsilon"],
                        r["dataset"], r["num_valid"], m["asr"]["mean"], m["asr"]["lo"], m["asr"]["hi"],
                        (m.get("net_asr") or {}).get("diff", ""), ir["ir"], ir["lo"], ir["hi"], ir["n_source_success"],
                        (m.get("clean_acc") or {}).get("mean", ""), m.get("parse_fail_rate", "")])


def main(release_dir: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    recs = load(release_dir)
    open(os.path.join(out_dir, "tab3_rungs.tex"), "w").write(table_rungs(recs) + "\n")
    for src in sorted({r["source_model"] for r in recs}):
        safe = src.replace("#", "-").replace("@", "-").replace(":", "-")
        open(os.path.join(out_dir, f"tab3_ladder__{safe}.tex"), "w").write(table_ladder(recs, src) + "\n")
        open(os.path.join(out_dir, f"tab4_methods__{safe}.tex"), "w").write(table_methods(recs, src) + "\n")
        open(os.path.join(out_dir, f"tab4_methods_O2_e4__{safe}.tex"), "w").write(
            table_methods(recs, src, objective="O2", eps=4) + "\n")
    figure_csv(recs, out_dir)
    print(f"{len(recs)} summaries -> {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
