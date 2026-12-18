"""Head-to-head comparison of audit signals on the task of recovering documented lineage.

Relatives: deployment variants (R1) and documented descendants (R2) trained without an adversarial objective.
Outside: other sizes, generations and families (R4--R6). The sibling (R0/R3 excluded) and the defended variants
B1--B4 (the subject of the defence experiment) are left out.

Signals
  adversarial files (references A, B, C):
    AdvLineage IR  -- paired inheritance rate, Eq. (ir)          ladder_full.csv, ladder_refC.csv
    target ASR     -- the target's own event rate on the files     cells_main_20261208b.csv, ladder_refC.csv
  unmodified images (references A, B):
    P(e_t|e_s)     -- recurrence of the reference's clean errors  natural_errors_ref{A,B}.csv
    kappa          -- error consistency (Geirhos et al. 2020)      tabS10_kappa.tex
    AdvLineage kappa_adj -- difficulty-stratified consistency      tabS10_kappa.tex
  metadata:
    same family    -- flags every target of the reference's family (R1--R5)

Outputs tables/tab_audit_compare.tex and figures/data/audit_compare.json.
"""
import csv, json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "figures", "data")
T = os.path.join(ROOT, "tables")

REL, OUT = {"R1", "R2"}, {"R4", "R5", "R6"}


def auroc(pos, neg):
    """Mann-Whitney AUROC, ties counted one half."""
    s = 0.0
    for p in pos:
        for n in neg:
            s += 1.0 if p > n else 0.5 if p == n else 0.0
    return s / (len(pos) * len(neg))


def overlap(pos, neg):
    """Outside targets that score at or above the lowest relative."""
    lo = min(pos)
    return sum(n >= lo for n in neg)


def summarise(name, pos, neg, **kw):
    return dict(signal=name, n_rel=len(pos), n_out=len(neg), auroc=auroc(pos, neg),
                overlap=overlap(pos, neg), rel_min=min(pos), out_max=max(neg),
                rel_med=sorted(pos)[len(pos) // 2], out_med=sorted(neg)[len(neg) // 2], **kw)


# ---------------------------------------------------------------- adversarial files
lad = [r for r in csv.DictReader(open(os.path.join(D, "ladder_full.csv"))) if r["kind"] == "model"]
cells = {(r["source_model"], r["victim_model"]): float(r["asr"])
         for r in csv.DictReader(open(os.path.join(D, "cells_main_20261208b.csv")))
         if (r["split"], r["method"], r["objective"], r["epsilon"], r["dataset"]) == ("test", "pgd", "O1", "4", "all")}
adv = []   # (ref, target, rung, ir, asr)
for r in lad:
    if r["rung"] in REL | OUT:
        adv.append((r["source"], r["target"], r["rung"], float(r["ir"]), cells[(r["source"], r["target"])]))
for r in csv.DictReader(open(os.path.join(D, "ladder_refC.csv"))):
    if r["rung"] in REL | OUT and r["ir_reported"] == "True":
        adv.append(("llama32v_11b", r["target"], r["rung"], float(r["ir"]), float(r["asr"])))

rows, per_ref = [], {}
for key, idx in (("AdvLineage IR", 3), ("Target ASR", 4)):
    pos = [a[idx] for a in adv if a[2] in REL]
    neg = [a[idx] for a in adv if a[2] in OUT]
    rows.append(summarise(key, pos, neg, inputs="adversarial files", paired=key.startswith("AdvLineage")))
    for ref in sorted({a[0] for a in adv}):
        p = [a[idx] for a in adv if a[0] == ref and a[2] in REL]
        n = [a[idx] for a in adv if a[0] == ref and a[2] in OUT]
        per_ref.setdefault(ref, {})[key] = summarise(key, p, n)

# ---------------------------------------------------------------- unmodified images
pe = []
for f in ("natural_errors_refA.csv", "natural_errors_refB.csv"):
    for r in csv.DictReader(open(os.path.join(D, f))):
        if r["rung"] in REL | OUT:
            pe.append((r["rung"], float(r["p_t_given_e"])))
kap = []
for line in open(os.path.join(T, "tabS10_kappa.tex")):
    m = re.match(r"\s*[^&]+&[^&]+&\s*(R\d)\s*&[^&]+&[^&]+&\s*([-\d.]+)\s*&\s*([-\d.]+)\s*&", line)
    if m and m.group(1) in REL | OUT:
        kap.append((m.group(1), float(m.group(2)), float(m.group(3))))
assert len(pe) == len(kap) == 18, (len(pe), len(kap))
rows.append(summarise("P(e_t|e_s)", [v for g, v in pe if g in REL], [v for g, v in pe if g in OUT],
                      inputs="unmodified images", paired=True))
rows.append(summarise("kappa", [a for g, a, b in kap if g in REL], [a for g, a, b in kap if g in OUT],
                      inputs="unmodified images", paired=True))
rows.append(summarise("AdvLineage kappa_adj", [b for g, a, b in kap if g in REL], [b for g, a, b in kap if g in OUT],
                      inputs="unmodified images", paired=True))

# ---------------------------------------------------------------- metadata rule
fam_out = [a for a in adv if a[2] in {"R4", "R5"}]
meta = dict(signal="same family", n_rel=sum(a[2] in REL for a in adv), n_out=sum(a[2] in OUT for a in adv),
            flagged_out=len(fam_out), flagged_out_ir_med=sorted(a[3] for a in fam_out)[len(fam_out) // 2],
            flagged_out_ir_max=max(a[3] for a in fam_out))

# threshold rule of the audit: retest when IR >= 0.5 (prespecified near-kin criterion)
thr = dict(fn=sum(a[3] < 0.5 for a in adv if a[2] in REL), fp=sum(a[3] >= 0.5 for a in adv if a[2] in OUT),
           n_rel=sum(a[2] in REL for a in adv), n_out=sum(a[2] in OUT for a in adv))
thr_asr = dict(fn=sum(a[4] < 0.5 for a in adv if a[2] in REL), fp=sum(a[4] >= 0.5 for a in adv if a[2] in OUT))

scores = {
    "AdvLineage IR": ([a[3] for a in adv if a[2] in REL], [a[3] for a in adv if a[2] in OUT]),
    "Target ASR": ([a[4] for a in adv if a[2] in REL], [a[4] for a in adv if a[2] in OUT]),
    "P(e_t|e_s)": ([v for g, v in pe if g in REL], [v for g, v in pe if g in OUT]),
    "kappa": ([a for g, a, b in kap if g in REL], [a for g, a, b in kap if g in OUT]),
    "AdvLineage kappa_adj": ([b for g, a, b in kap if g in REL], [b for g, a, b in kap if g in OUT]),
}
json.dump(dict(rows=rows, per_ref=per_ref, family_rule=meta, threshold_ir=thr, threshold_asr=thr_asr,
               scores={k: dict(rel=v[0], out=v[1]) for k, v in scores.items()}),
          open(os.path.join(D, "audit_compare.json"), "w"), indent=1)

def f3(x):
    return f"{x:.3f}"


S = {r["signal"]: r for r in rows}
lines = [
    r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llcccc@{}}",
    r"\toprule",
    r"Signal & Input & Pairs & AUROC & Overlap & Missed \\",
    r"\midrule",
    rf"AdvLineage $\widehat{{\mathrm{{IR}}}}$ (paired) & files & {S['AdvLineage IR']['n_rel']}/{S['AdvLineage IR']['n_out']}"
    rf" & {f3(S['AdvLineage IR']['auroc'])} & {S['AdvLineage IR']['overlap']} & {thr['fn']} \\",
    rf"Target $\widehat{{\mathrm{{ASR}}}}$ (unpaired) & files & {S['Target ASR']['n_rel']}/{S['Target ASR']['n_out']}"
    rf" & {f3(S['Target ASR']['auroc'])} & {S['Target ASR']['overlap']} & {thr_asr['fn']} \\",
    r"\addlinespace",
    rf"$P(e_t\mid e_s)$ & clean images & {S['P(e_t|e_s)']['n_rel']}/{S['P(e_t|e_s)']['n_out']}"
    rf" & {f3(S['P(e_t|e_s)']['auroc'])} & {S['P(e_t|e_s)']['overlap']} & -- \\",
    rf"$\kappa$ \cite{{geirhos2020error}} & clean images & {S['kappa']['n_rel']}/{S['kappa']['n_out']}"
    rf" & {f3(S['kappa']['auroc'])} & {S['kappa']['overlap']} & -- \\",
    rf"AdvLineage $\kappa_{{\mathrm{{adj}}}}$ & clean images & {S['AdvLineage kappa_adj']['n_rel']}/{S['AdvLineage kappa_adj']['n_out']}"
    rf" & {f3(S['AdvLineage kappa_adj']['auroc'])} & {S['AdvLineage kappa_adj']['overlap']} & -- \\",
    r"\addlinespace",
    rf"Same family name & metadata & {meta['n_rel']}/{meta['n_out']} & -- & {meta['flagged_out']} & 0 \\",
    r"\bottomrule",
    r"\end{tabular*}",
]
open(os.path.join(T, "tab_audit_compare.tex"), "w").write("\n".join(lines) + "\n")

for r in rows:
    print(f"{r['signal']:22s} rel={r['n_rel']:2d} out={r['n_out']:2d} AUROC={r['auroc']:.3f} overlap={r['overlap']:2d} "
          f"rel[min,med]=[{r['rel_min']:.3f},{r['rel_med']:.3f}] out[med,max]=[{r['out_med']:.3f},{r['out_max']:.3f}]")
for ref, d in per_ref.items():
    print(ref, {k: (round(v['auroc'], 3), v['overlap']) for k, v in d.items()})
print("family rule", meta)
print("IR>=0.5 rule", thr, "ASR>=0.5 rule", thr_asr)
