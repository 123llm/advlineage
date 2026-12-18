"""Reference C (Llama-3.2-11B-Vision-Instruct) tables, from the summary pulled from the lab A100.

    python -I tables/tab_refC.py

Reads results/refC/c_summary.json (written by scripts_c/c_post.py on the A100, which runs the project's own
advlineage/run/summarize.py on every cell) and writes
  tables/tabS12_ladderC.tex   per-target table of the supplement (Table S-ladderC)
  tables/tab3_rungs_C.tex     the reference-C block appended to the rung table (tab3_rungs_v2.tex)
  figures/data/ladder_refC.csv  one row per target for the ladder figure
"""
import csv
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
S = "llama32v_11b"
NAME = {
    S: "Llama-3.2-11B-Vision", f"{S}#nf4_llm": "Llama-3.2-11B-Vision (NF4 LLM)",
    f"{S}#nf4_all": "Llama-3.2-11B-Vision (NF4 all)", f"{S}#int8_llm": "Llama-3.2-11B-Vision (INT8 LLM)",
    f"{S}#fp16": "Llama-3.2-11B-Vision (FP16)", "adapt_rs_11b": "AdaMLLM remote sensing",
    "adapt_biomed_11b": "AdaMLLM biomedicine", "adapt_food_11b": "AdaMLLM food", "cephalo_11b": "Cephalo-11B",
    "llavacot_11b": "LLaVA-CoT", "mulberry_llama_11b": "Mulberry-Llama-11B", "qwen25vl_3b": "Qwen2.5-VL-3B",
    "qwen25vl_7b": "Qwen2.5-VL-7B", "qwen3vl_4b_instruct": "Qwen3-VL-4B-Instruct",
    "qwen3vl_8b_instruct": "Qwen3-VL-8B-Instruct", "internvl3_8b": "InternVL3-8B",
}
ORDER = {"R0": 0, "R1": 1, "R2": 2, "R3": 3, "R4": 4, "R5": 5, "R6": 6}

d = json.load(open(os.path.join(ROOT, "results", "refC", "c_summary.json"), encoding="utf-8"))
T = {t: r for t, r in d["targets"].items() if t != S}   # the source's own read is the source record, not a rerun


def pct(x, nd=1):
    return "--" if x is None or x != x else f"{100 * x:.{nd}f}"


rows = sorted(T.items(), key=lambda kv: (ORDER[kv[1]["rung"]], NAME[kv[0]]))
lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrr@{}}", r"\toprule",
         r"Rung & Target & $n_{\mathrm{valid}}$ & Clean acc. & ASR & Net ASR & IR & 95\% CI \\", r"\midrule"]
last = None
for t, r in rows:
    if last is not None and r["rung"] != last:
        lines.append(r"\addlinespace")
    last = r["rung"]
    ok = r["ir_reported"]
    lines.append(f"{r['rung']} & {NAME[t]} & {r['n_valid']} & {pct(r['clean_acc'])} & {pct(r['asr'])} & "
                 f"{pct(r['net_asr'])} & {pct(r['ir']) if ok else '--'} & "
                 f"{'[' + pct(r['ir_lo']) + ', ' + pct(r['ir_hi']) + ']' if ok else '--'} \\\\")
lines += [r"\bottomrule", r"\end{tabular*}", f"% subset {d['subset']} items; common items {d['common_n']}"]
open(os.path.join(HERE, "tabS12_ladderC.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def med(v):
    """Upper median for an even count, the convention of tab3_rungs_v2.tex and ladder_inheritance.py."""
    v = sorted(x for x in v if x is not None and x == x)
    return v[len(v) // 2] if v else None


blk = []
for k, rung in enumerate(sorted({r["rung"] for r in T.values()}, key=ORDER.get)):
    rr = [r for r in T.values() if r["rung"] == rung]
    irs = sorted(r["ir"] for r in rr if r["ir_reported"])
    n = f"{len(rr)}" if len(irs) == len(rr) else f"{len(rr)} ({len(irs)})"
    rng = f"[{pct(irs[0])}, {pct(irs[-1])}]" if len(irs) > 1 else "--"
    blk.append(f"{'Llama-3.2-11B-Vision' if k == 0 else ''} & {rung} & {n} & {pct(med([r['asr'] for r in rr]))} & "
               f"{pct(med([r['net_asr'] for r in rr]))} & {pct(med(irs))} & {rng} & "
               f"{pct(med([r['ir_common'] for r in rr]))} \\\\")
open(os.path.join(HERE, "tab3_rungs_C.tex"), "w", encoding="utf-8").write("\\addlinespace\n" + "\n".join(blk) + "\n")
# main-text rung table with the C block appended: tab3_rungs_v2.tex (A and B) + C -> tab3_rungs_v3.tex
v2 = open(os.path.join(HERE, "tab3_rungs_v2.tex"), encoding="utf-8").read()
assert v2.count("\\bottomrule") == 1
open(os.path.join(HERE, "tab3_rungs_v3.tex"), "w", encoding="utf-8").write(
    v2.replace("\\bottomrule", "\\addlinespace\n" + "\n".join(blk) + "\n\\bottomrule"))

with open(os.path.join(ROOT, "figures", "data", "ladder_refC.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["target", "name", "rung", "n_valid", "ir", "ir_lo", "ir_hi", "ir_reported", "asr", "noise_asr"])
    for t, r in rows:
        w.writerow([t, NAME[t], r["rung"], r["n_valid"], r["ir"], r["ir_lo"], r["ir_hi"], r["ir_reported"], r["asr"],
                    r["noise_asr"]])
print("\n".join(lines))
print("\n".join(blk))
