"""Decoding control table (revision 4): reasoning on vs off, same files and items.

Reads results/rev4/rev4_summary_j1.json (output of results/rev4/scripts/rev4_summary.py)
and writes tables/tab_decoding.tex.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "results", "rev4", "rev4_summary_j1.json")
OUT = os.path.join(HERE, "tab_decoding.tex")

REF = {"qwen25vl_7b": "A", "qwen3vl_4b_instruct": "B"}
NAME = {
    "cosmos_reason1_7b": "Cosmos-Reason1-7B", "minio3_7b": "Mini-o3-7B",
    "visionr1_7b": "Vision-R1-7B", "vlaa_thinker_7b": "VLAA-Thinker-7B",
    "xreasoner_7b": "X-Reasoner-7B", "octomed_4b": "OctoMed-4B",
    "spatial_ssrl_4b": "Spatial-SSRL-4B", "qwen3vl_4b_thinking": "Qwen3-VL-4B-Thinking",
    "qwen3vl_8b_thinking": "Qwen3-VL-8B-Thinking",
}
GROUPS = [
    ("Descendants", [("qwen25vl_7b", t) for t in
                     ["cosmos_reason1_7b", "minio3_7b", "visionr1_7b", "vlaa_thinker_7b", "xreasoner_7b"]]
     + [("qwen3vl_4b_instruct", t) for t in ["octomed_4b", "spatial_ssrl_4b"]]),
    ("Sibling", [("qwen3vl_4b_instruct", "qwen3vl_4b_thinking")]),
    ("Outside", [("qwen25vl_7b", "qwen3vl_8b_thinking"), ("qwen3vl_4b_instruct", "qwen3vl_8b_thinking")]),
]


def pct(x):
    return f"{100 * x:.1f}"


def main():
    d = json.load(open(SRC))
    rows = {(r["source"], r["target"]): r for r in d["decoding"] if r["eps"] == 4}
    L = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrrl@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{Reasoning on} & \multicolumn{3}{c}{Reasoning off} "
         r"& \multicolumn{2}{c}{Common items} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(l){8-9}",
         r"Target & Ref. & $n$ & IR & $n$ & IR & Capped & $n$ & $\Delta$ IR [95\% CI] \\", r"\midrule"]
    for gi, (g, keys) in enumerate(GROUPS):
        if gi:
            L.append(r"\addlinespace")
        L.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{g}}}}} \\")
        for s, t in keys:
            r = rows[(s, t)]
            on, off, df = r["on"], r["off"], r["diff_off_minus_on"]
            capped = r["hit_max_off"] / r["n_clean"]
            L.append(f"{NAME[t]} & {REF[s]} & {on['n_valid']} & {pct(on['ir'])} & {off['n_valid']} & "
                     f"{pct(off['ir'])} & {pct(capped)} & {df['n']} & "
                     f"${100 * df['diff']:+.1f}$ $[{100 * df['lo']:+.1f}, {100 * df['hi']:+.1f}]$ \\\\")
    L += [r"\bottomrule", r"\end{tabular*}", ""]
    open(OUT, "w", newline="\n").write("\n".join(L))
    print(open(OUT).read())


if __name__ == "__main__":
    main()
