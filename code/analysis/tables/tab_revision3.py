"""Tables for the second revision, from files already in the repository (no new measurement).

    python -I tables/tab_revision3.py

Reads tables/tab3_rungs.tex (the release's rung table), figures/data/revision3.json (tables/revision3_reanalysis.py)
and figures/data/natural_errors_ref{A,B}.csv, and writes
  tables/tab3_rungs_v2.tex     the rung table with the common-item-set median added and the NF4-source blocks dropped
  tables/tab7_natural_v2.tex   naturally occurring errors with error consistency before and after item difficulty
  tables/tabS9_common.tex      per-target inheritance on all eligible items and on the common item set
  tables/tabS10_kappa.tex      per-target error consistency
"""
from __future__ import annotations

import csv
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "figures", "data")
J = json.load(open(os.path.join(DATA, "revision3.json")))
NAMES = {"qwen25vl_7b": "Qwen2.5-VL-7B", "qwen3vl_4b_instruct": "Qwen3-VL-4B-Instruct"}


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def pretty(t: str) -> str:
    m = {"qwen25vl_7b": "Qwen2.5-VL-7B", "qwen25vl_3b": "Qwen2.5-VL-3B", "qwen3vl_4b_instruct": "Qwen3-VL-4B-Instruct",
         "qwen3vl_4b_thinking": "Qwen3-VL-4B-Thinking", "qwen3vl_8b_instruct": "Qwen3-VL-8B-Instruct",
         "qwen3vl_8b_thinking": "Qwen3-VL-8B-Thinking", "qwen2vl_7b": "Qwen2-VL-7B", "deepeyes_7b": "DeepEyes-7B",
         "pixelreasoner_7b": "PixelReasoner-RL", "minio3_7b": "Mini-o3-7B", "visionr1_7b": "Vision-R1-7B",
         "vlaa_thinker_7b": "VLAA-Thinker-7B", "olmocr2_7b": "olmOCR-2-7B", "huatuo_vision_7b": "HuatuoGPT-Vision-7B",
         "xreasoner_7b": "X-Reasoner-7B", "jedi_7b": "Jedi-7B", "cosmos_reason1_7b": "Cosmos-Reason1-7B",
         "gelab_zero_4b": "GELab-Zero-4B", "octomed_4b": "OctoMed-4B", "spatial_ssrl_4b": "Spatial-SSRL-4B",
         "geochat_7b": "GeoChat-7B", "glm41v_9b_thinking": "GLM-4.1V-9B-Thinking",
         "instructblip_vicuna_7b": "InstructBLIP-Vicuna-7B", "internvl3_8b": "InternVL3-8B", "llava15_7b": "LLaVA-1.5-7B"}
    base, var = (t.split("#") + [""])[:2]
    base, ctl = (base.split("@") + [""])[:2]
    s = m.get(base, base)
    if ctl:
        s = f"{s} {ctl}" if base != "qwen3vl_4b_instruct" and base != "qwen25vl_7b" else f"Controlled {ctl}"
    if var:
        s += {"fp16": " (FP16)", "fp32": " (FP32)", "int8_llm": " (INT8 LLM)", "nf4_llm": " (NF4 LLM)",
              "nf4_all": " (NF4 all)"}.get(var, f" ({var})")
    return s


def rungs_table():
    src = open(os.path.join(HERE, "tab3_rungs.tex")).read().splitlines()
    common = {}
    for s, c in J["common"].items():
        by = {}
        for t in c["targets"]:
            by.setdefault(t["rung"], []).append(100 * t["ir_common"])
        common[s] = {k: sorted(v)[len(v) // 2] for k, v in by.items()}   # upper median, as tab3_rungs.tex
    out, ref = [], None
    keep = True
    for line in src:
        if line.startswith("\\begin{tabular*}"):
            out.append("\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llrrrrrr@{}}")
            continue
        if line.startswith("Reference & Rung"):
            out.append("Reference & Rung & Targets & ASR & Net ASR & IR & IR range & IR, common items \\\\")
            continue
        m = re.match(r"^(Qwen[^&]*?)\s*&\s*(R\d)", line)
        if m:
            name = m.group(1).strip()
            keep = "NF4" not in name
            ref = {"Qwen2.5-VL-7B": "qwen25vl_7b", "Qwen3-VL-4B-Instruct": "qwen3vl_4b_instruct"}.get(name)
        if not keep and not line.startswith(("\\bottomrule", "\\end")):
            continue
        r = re.match(r"^(.*?&\s*)(R\d)(\s*&.*?)\\\\\s*$", line)
        if r and ref:
            val = common[ref].get(r.group(2))
            out.append(f"{r.group(1)}{r.group(2)}{r.group(3)}& {val:.1f} \\\\" if val is not None else line)
            continue
        if line.startswith("\\addlinespace") and out and out[-1].startswith("\\addlinespace"):
            continue
        out.append(line)
    # drop a trailing \addlinespace before \bottomrule
    txt = "\n".join(out)
    txt = re.sub(r"\\addlinespace\n\\bottomrule", r"\\bottomrule", txt)
    n = {s: c["n_common"] for s, c in J["common"].items()}
    txt += f"\n% common item sets: {n}\n"
    open(os.path.join(HERE, "tab3_rungs_v2.tex"), "w").write(txt)


def natural_table():
    per = J["natural"]["per_target"]
    rows = per["qwen25vl_7b"] + per["qwen3vl_4b_instruct"]
    csvrows = {}
    for key, f in (("qwen25vl_7b", "natural_errors_refA.csv"), ("qwen3vl_4b_instruct", "natural_errors_refB.csv")):
        for r in csv.DictReader(open(os.path.join(DATA, f))):
            csvrows[(key, r["target"])] = r
    groups = [("Descendants (R2)", ("R2",)), ("Sibling (R3)", ("R3",)), ("Outside (R4--R6)", ("R4", "R5", "R6"))]
    lines = ["\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}lrrrrr@{}}", "\\toprule",
             "Relationship & $n$ & $P(e_t\\mid e_s)$ & $\\kappa$ & $\\kappa_{\\mathrm{adj}}$ & "
             "$\\kappa_{\\mathrm{adj}}$ range \\\\", "\\midrule"]
    for label, rs in groups:
        sel = [(k, r) for k in per for r in per[k] if r["rung"] in rs]
        pe = [100 * float(csvrows[(k, r["target"])]["p_t_given_e"]) for k, r in sel]
        ka = [r["kappa"] for _, r in sel]
        kd = [r["kappa_adj"] for _, r in sel]
        rng = f"${min(kd):.2f}$ to ${max(kd):.2f}$" if len(kd) > 1 else "---"
        lines.append(f"{label} & {len(sel)} & {median(pe):.1f} & {median(ka):.3f} & {median(kd):.3f} & {rng} \\\\")
    lines += ["\\bottomrule", "\\end{tabular*}"]
    open(os.path.join(HERE, "tab7_natural_v2.tex"), "w").write("\n".join(lines) + "\n")
    # per target, supplementary
    sl = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llrrrrrr@{}}", "\\toprule",
          "Reference & Target & Rung & $n$ & Clean acc. & $\\kappa$ & $\\kappa_{\\mathrm{adj}}$ & "
          "MH odds ratio \\\\", "\\midrule"]
    for k in ("qwen25vl_7b", "qwen3vl_4b_instruct"):
        for r in sorted(per[k], key=lambda r: (r["rung"], -r["kappa_adj"])):
            sl.append(f"{NAMES[k]} & {pretty(r['target'])} & {r['rung']} & {r['n']} & {100 * r['clean_acc_t']:.1f} & "
                      f"{r['kappa']:.3f} & {r['kappa_adj']:.3f} & {r['or_mh']:.2f} \\\\")
        sl.append("\\addlinespace")
    sl[-1] = "\\bottomrule"
    sl.append("\\end{tabular*}")
    open(os.path.join(HERE, "tabS10_kappa.tex"), "w").write("\n".join(sl) + "\n")


def common_table():
    sl = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llrrrr@{}}", "\\toprule",
          "Reference & Target & Rung & Source events & IR, all eligible & IR, common items \\\\", "\\midrule"]
    order = ["R0", "R1", "R2", "R3", "R4", "R5", "R6"]
    for k in ("qwen25vl_7b", "qwen3vl_4b_instruct"):
        c = J["common"][k]
        for t in sorted(c["targets"], key=lambda t: (order.index(t["rung"]), -t["ir_all"])):
            sl.append(f"{NAMES[k]} ({c['n_common']} common) & {pretty(t['target'])} & {t['rung']} & {t['den_all']} & "
                      f"{100 * t['ir_all']:.1f} & {100 * t['ir_common']:.1f} \\\\")
        sl.append("\\addlinespace")
    sl[-1] = "\\bottomrule"
    sl.append("\\end{tabular*}")
    open(os.path.join(HERE, "tabS9_common.tex"), "w").write("\n".join(sl) + "\n")


if __name__ == "__main__":
    rungs_table()
    natural_table()
    common_table()
    for f in ("tab3_rungs_v2.tex", "tab7_natural_v2.tex"):
        print(open(os.path.join(HERE, f)).read())
