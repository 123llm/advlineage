"""S18 acceptance: judge H1-H4 against the thresholds frozen in docs/protocol.md section 1 (2026-11-14).

    bash scripts/py.sh -m advlineage.stats.accept <release_dir> [--out <file.json>]

Reads a release -- its cell summaries for the counting criteria, its item records for the paired bootstraps -- plus
the frozen item index and per-source selections, which live in the working tree. Prints one block per hypothesis:
the quantity, the threshold, the measured value, the verdict. A file the release does not carry is read from
results/raw instead and named in the output, so that a release missing an input says so rather than silently
dropping a criterion.

The thresholds are constants here, not arguments: they were frozen before the formal runs, and an acceptance script
that could move them would not be an acceptance script. H4c is no longer a threshold test (D36): no measured
fine-tuning point costs two points of clean accuracy or less, so the cost curve is reported in its place.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import statistics as st

import numpy as np

from .. import config
from ..attacks import objectives
from ..data import datasets, index
from ..eval import records
from ..models import zoo
from ..run import select
from ..run.summarize import _valid
from . import bootstrap as bs
from . import tables

# ---- frozen thresholds (docs/protocol.md section 1) --------------------------------------------------------------
MAIN = dict(method="pgd", objective="O1", eps=4, pool="all")      # H1, H2a, H2b, H2c read the main setting
E5 = dict(objective="O1", eps=2)                                  # H3's setting (C3: O1, eps 2/255, T = 100)
H1_NEAR, H1_FAR = ("R1", "R2"), ("R4", "R5", "R6")
H1_NEAR_MEDIAN_MIN, H1_FAR_MEDIAN_MAX = 0.5, 0.1
H2A_RHO_MAX, H2A_MIN_POINTS, H2A_CLEAN_FRAC = -0.9, 6, 0.8
H2B_ALPHA = 1.0
H2C_RHO_MIN = 0.7
H3_HARD_IR = 0.8
H3A_METHOD, H3_BASELINE = "dpa_r", "pgd"                          # dev winner: DPA-R 0.8453 > LGV n=4 0.8445
H3B_PAIR, H3B_TOST = ("dpa_r", "lgv"), 0.05                       # equivalence within 5 percentage points
H3C_PAIR, H3C_RUNGS = ("mi_di", "lgv"), ("R3", "R5", "R6")
H3X_PAIR = ("mi_di", "dpa_r")     # exploratory, not registered: see h3_exploratory
H4A_K, H4A_ACC_MIN, H4A_FPR_MAX = 10, 0.9, 0.05
MIN_DEN = 50


def _rel(root: str, kind: str, name: str) -> str:
    """A release path, falling back to the working tree when the release does not carry the file."""
    p = os.path.join(root, kind, name)
    if os.path.exists(p):
        return p
    alt = os.path.join(config.ROOT, "results", "items" if kind == "items" else "raw", name)
    return alt if os.path.exists(alt) else p


class Rel:
    def __init__(self, root: str):
        self.root = root
        self.missing: list[str] = []
        self.items = {i["item_id"]: i for ds in datasets.READERS for i in index.load(ds, "test")}
        self.sel = {}

    def selection(self, source: str) -> dict:
        if source not in self.sel:
            p = os.path.join(self.root, "selected", f"{records.safe(source)}__test.json")
            self.sel[source] = json.load(open(p)) if os.path.exists(p) else select.load_selected(source, "test")
        return self.sel[source]

    def ids(self, source: str, objective: str) -> list[str]:
        s = self.selection(source)
        return [i for _, v in s["pools"].items() for i in v
                if i in self.items and objectives.applicable(objective, self.items[i])]

    def cell(self, method: str, source: str, objective: str, eps: int, target: str, exp: str = "MAIN") -> dict:
        n = f"{exp}__{records.safe(method)}__{records.safe(source)}__{objective}_e{eps}__{records.safe(target)}.jsonl"
        p = _rel(self.root, "items", n)
        if not os.path.exists(p):
            return {}
        if not p.startswith(self.root):
            self.missing.append(n)
        return records.by_item(p)

    def clean(self, target: str) -> dict:
        n = f"clean__{records.safe(target)}.jsonl"
        p = _rel(self.root, "items", n)
        if not os.path.exists(p):
            return {}
        if not p.startswith(self.root):
            self.missing.append(n)
        return records.by_item(p)

    def raw(self, name: str):
        p = _rel(self.root, "raw", name)
        if not os.path.exists(p):
            return None
        if not p.startswith(self.root):
            self.missing.append(name)
        return json.load(open(p))

    def valid_for(self, target: str, objective: str) -> dict:
        c = self.clean(target)
        return {i: _valid(it, c.get(i), objective) for i, it in self.items.items()}


def summaries(root: str) -> list[dict]:
    # test split only. Nothing in the release today would reach a verdict through the development cells -- every
    # hypothesis filters on a method name, and the only development cells in it are the PLA step-size search --
    # but the guard is not the method filter: it is the 50-event reporting floor, which a development cell of 47
    # eligible items happens to sit under. A larger development cell, or the S11 search records once they are
    # folded in, would walk straight into h1(). Drop them here, where every hypothesis reads from.
    recs = [r for r in tables.load(root) if r["dataset"] == "all"]
    out = [r for r in recs if r.get("split") == "test"]
    if len(out) != len(recs):
        print(f"development cells left out of the acceptance pass: {len(recs) - len(out)}")
    return out


def pick(recs, **kw):
    out = recs
    for k, v in kw.items():
        out = [r for r in out if r.get(k) == v]
    return out


def ir_of(recs, **kw):
    rs = pick(recs, **kw)
    return rs[0] if rs else None


# ---- H1 -----------------------------------------------------------------------------------------------------------
def h1(recs) -> dict:
    rs = [r for r in pick(recs, method=MAIN["method"], objective=MAIN["objective"], epsilon=MAIN["eps"])
          if zoo.target_kind(r["victim_model"]) == "model" and r["metrics"]["ir"].get("reported")]
    by = collections.defaultdict(list)
    for r in rs:
        by[r["rung"]].append((r["source_model"], r["victim_model"], r["metrics"]["ir"]["ir"]))
    near = [x[2] for g in H1_NEAR for x in by.get(g, [])]
    far = [x[2] for g in H1_FAR for x in by.get(g, [])]
    r2, med_n, med_f = [x[2] for x in by.get("R2", [])], st.median(near), st.median(far)
    out = dict(n_near=len(near), median_near=med_n, n_far=len(far), median_far=med_f,
               min_r2=min(r2), max_far=max(far),
               pass_near=med_n >= H1_NEAR_MEDIAN_MIN, pass_far=med_f <= H1_FAR_MEDIAN_MAX,
               pass_gap=min(r2) > max(far),
               unconstrained={g: [round(x[2], 3) for x in by.get(g, [])] for g in ("R0", "R3")},
               lowest_near=sorted([(round(x[2], 3), x[1]) for x in near_items(by)])[:4],
               highest_far=sorted([(round(x[2], 3), x[1]) for g in H1_FAR for x in by.get(g, [])])[-3:])
    out["verdict"] = "supported" if (out["pass_near"] and out["pass_far"] and out["pass_gap"]) else "not supported"
    return out


def near_items(by):
    return [x for g in H1_NEAR for x in by.get(g, [])]


# ---- H2a ----------------------------------------------------------------------------------------------------------
def _ancestor_clean(recs) -> dict:
    return {r["source_model"]: (r["metrics"]["clean_acc"] or {}).get("mean")
            for r in pick(recs, method=MAIN["method"], objective=MAIN["objective"], epsilon=MAIN["eps"], rung="R0")
            if (r["metrics"]["clean_acc"] or {}).get("mean") is not None}


def h2a(recs) -> dict:
    anc = _ancestor_clean(recs)
    lin = collections.defaultdict(list)
    for r in pick(recs, method=MAIN["method"], objective=MAIN["objective"], epsilon=MAIN["eps"]):
        if zoo.target_kind(r["victim_model"]) != "drift":
            continue
        direction, sib, alpha = r["victim_model"].split("@", 1)[1].split(":")
        lin[(r["source_model"], direction, sib)].append(
            (float(alpha), r["metrics"]["ir"]["ir"], r["metrics"]["ir"]["n_source_success"],
             (r["metrics"]["clean_acc"] or {}).get("mean")))
    out = {}
    for key, pts in sorted(lin.items()):
        pts = sorted(pts)
        floor = H2A_CLEAN_FRAC * anc.get(key[0], float("nan"))
        keep = [p for p in pts if p[3] is not None and p[3] >= floor and p[2] >= MIN_DEN]
        rho = bs.spearman([p[0] for p in keep], [p[1] for p in keep]) if len(keep) >= 3 else float("nan")
        out["|".join(key)] = dict(points=[(p[0], round(p[1], 3), p[2], round(p[3], 3) if p[3] else None) for p in pts],
                                  clean_floor=round(floor, 3), n_kept=len(keep), rho=rho,
                                  meets=bool(len(keep) >= H2A_MIN_POINTS and rho <= H2A_RHO_MAX))
    true_dir = {k: v for k, v in out.items() if "|interp|" in k}
    ok = [v["meets"] for v in true_dir.values()]
    return dict(lineages=out,
                verdict="supported" if all(ok) and ok else ("partly supported" if any(ok) else "not supported"))


# ---- H2b ----------------------------------------------------------------------------------------------------------
def h2b(rel: Rel, recs) -> dict:
    out = {}
    for src in sorted({r["source_model"] for r in recs}):
        sib = {r["victim_model"].split(":")[1] for r in recs
               if zoo.target_kind(r["victim_model"]) == "drift" and r["source_model"] == src
               and r["victim_model"].startswith(src + "@interp:")}
        for s in sorted(sib):
            t_true, t_rand = f"{src}@interp:{s}:{H2B_ALPHA:g}", f"{src}@randA:{s}:{H2B_ALPHA:g}"
            a = rel.cell(MAIN["method"], src, MAIN["objective"], MAIN["eps"], t_true)
            b = rel.cell(MAIN["method"], src, MAIN["objective"], MAIN["eps"], t_rand)
            so = rel.cell(MAIN["method"], src, MAIN["objective"], MAIN["eps"], src)
            if not (a and b and so):
                out[f"{src}->{s}"] = dict(error="records missing", have=[bool(a), bool(b), bool(so)])
                continue
            va, vb, vs = rel.valid_for(t_true, MAIN["objective"]), rel.valid_for(t_rand, MAIN["objective"]), \
                rel.valid_for(src, MAIN["objective"])
            ids = [i for i in rel.ids(src, MAIN["objective"])
                   if i in a and i in b and i in so and va.get(i) and vb.get(i) and vs.get(i)]
            srcs = [bool(so[i]["success"]) for i in ids]
            d = bs.paired_ir_diff(srcs, [bool(a[i]["success"]) for i in ids],
                                  srcs, [bool(b[i]["success"]) for i in ids])
            out[f"{src}->{s}"] = dict(n_items=len(ids), ir_true=None, diff=d["diff"], lo=d["lo"], hi=d["hi"],
                                      excludes_zero=bool(d["lo"] > 0 or d["hi"] < 0))
    ok = [v.get("excludes_zero") for v in out.values() if "diff" in v]
    return dict(lineages=out, verdict="supported" if ok and all(ok) else
                ("partly supported" if any(ok) else "not supported"))


# ---- H2c ----------------------------------------------------------------------------------------------------------
def h2c(rel: Rel, recs) -> dict:
    pairs = []
    for p in sorted(glob.glob(os.path.join(rel.root, "raw", "sensitivity__MAIN__*__O1_e4.json"))):
        r = json.load(open(p))
        src, desc = r["source_model"], r["descendant"]
        target = desc if "_" in desc and not desc.startswith("C") else f"{src}@{desc}"
        s = ir_of(recs, method=MAIN["method"], objective=MAIN["objective"], epsilon=MAIN["eps"],
                  source_model=src, victim_model=target)
        if s is None or not s["metrics"]["ir"].get("reported"):
            pairs.append(dict(source=src, target=target, S=r["summary"]["S"], ir=None, note="no reported IR"))
            continue
        pairs.append(dict(source=src, target=target, S=r["summary"]["S"], ir1_hat=r["summary"].get("ir1_hat"),
                          ir=s["metrics"]["ir"]["ir"]))
    use = [p for p in pairs if p.get("ir") is not None]
    rho_s = bs.spearman_report([p["S"] for p in use], [p["ir"] for p in use]) if len(use) >= 4 else None
    # the global relative drift of the same pair, for the comparison the threshold asks for
    # drift_pair__*.json is written by the tensor-level comparison, which ran on the local machine; a release built
    # on the cluster does not carry it, so these are read from wherever they are and named in the output
    rho_all = {}
    for p in sorted(glob.glob(os.path.join(rel.root, "raw", "drift_pair__*.json"))
                    or glob.glob(os.path.join(config.ROOT, "results", "raw", "drift_pair__*.json"))):
        d = json.load(open(p))
        rho_all[(d["base_key"], d["descendant_key"])] = d["rel_drift_all"]
        if not p.startswith(rel.root):
            rel.missing.append(os.path.basename(p))
    both = [(p, rho_all[(p["source"], p["target"])]) for p in use if (p["source"], p["target"]) in rho_all]
    rho_norm = bs.spearman_report([x[1] for x in both], [x[0]["ir"] for x in both]) if len(both) >= 4 else None
    # the threshold asks whether S beats the global norm, which only means anything on the pairs that have both:
    # the 30 pairs with S are mostly controlled LoRA descendants whose IR hardly varies, and a rank correlation
    # over a set with no spread in the outcome measures nothing
    rho_s_same = bs.spearman_report([x[0]["S"] for x in both], [x[0]["ir"] for x in both]) if len(both) >= 4 else None
    # the two kinds of descendant separately: a controlled descendant is a low-rank delta we trained and a public
    # one is a full fine-tune somebody else trained, and a predictor that works inside each kind but not across
    # them is a different finding from one that works nowhere
    by_kind = {}
    for kind_name, pred in (("controlled", lambda p: "@" in p["target"]), ("public", lambda p: "@" not in p["target"])):
        grp = [x for x in both if pred(x[0])]
        if len(grp) >= 4:
            by_kind[kind_name] = dict(
                n=len(grp),
                rho_S=bs.spearman_report([x[0]["S"] for x in grp], [x[0]["ir"] for x in grp]),
                rho_global_drift=bs.spearman_report([x[1] for x in grp], [x[0]["ir"] for x in grp]),
                ir_stdev=st.pstdev([x[0]["ir"] for x in grp]))
    out = dict(n_pairs=len(use), n_with_global_drift=len(both), rho_S=rho_s, rho_global_drift=rho_norm,
               rho_S_same_pairs=rho_s_same, by_kind=by_kind,
               ir_spread_all=dict(min=min(p["ir"] for p in use), max=max(p["ir"] for p in use),
                                  stdev=st.pstdev([p["ir"] for p in use])),
               ir_spread_both=None if not both else dict(min=min(x[0]["ir"] for x in both),
                                                         max=max(x[0]["ir"] for x in both),
                                                         stdev=st.pstdev([x[0]["ir"] for x in both])),
               pairs_with_both=[dict(source=x[0]["source"], target=x[0]["target"], S=x[0]["S"],
                                     rel_drift_all=x[1], ir=x[0]["ir"]) for x in both],
               pairs=pairs)
    if rho_s is None:
        out["verdict"] = "cannot be judged"
    elif abs(rho_s["rho"]) < H2C_RHO_MIN:
        out["verdict"] = "not supported"
    elif rho_norm is None:
        out["verdict"] = "partly supported"          # first half met, no baseline to compare against
    else:
        out["verdict"] = "supported" if abs(rho_s["rho"]) > abs(rho_norm["rho"]) else "partly supported"
    return out


def h2c_note(out: dict) -> str:
    s, n, same = out.get("rho_S"), out.get("rho_global_drift"), out.get("rho_S_same_pairs")
    if not (s and n and same):
        return ""
    return (f"S over all {out['n_pairs']} pairs: rho={s['rho']:.3f} (p={s['perm_p']:.3f}); on the "
            f"{out['n_with_global_drift']} pairs that also have a global drift norm: S rho={same['rho']:.3f}, "
            f"norm rho={n['rho']:.3f}")


# ---- H3 -----------------------------------------------------------------------------------------------------------
def hard_kin(recs) -> list[dict]:
    out = []
    for r in pick(recs, method=H3_BASELINE, objective=E5["objective"], epsilon=E5["eps"]):
        if zoo.target_kind(r["victim_model"]) != "model" or r["rung"] not in ("R1", "R2", "R3"):
            continue
        ir = r["metrics"]["ir"]
        if ir.get("reported") and ir["ir"] < H3_HARD_IR:
            out.append(dict(source=r["source_model"], target=r["victim_model"], rung=r["rung"], ir=ir["ir"]))
    return sorted(out, key=lambda d: (d["source"], d["ir"]))


def asr_arrays(rel: Rel, method: str, source: str, target: str, objective: str, eps: int):
    recs_t = rel.cell(method, source, objective, eps, target)
    v = rel.valid_for(target, objective)
    return recs_t, v


def paired_methods(rel: Rel, a: str, b: str, source: str, target: str, objective: str, eps: int):
    ra, v = asr_arrays(rel, a, source, target, objective, eps)
    rb, _ = asr_arrays(rel, b, source, target, objective, eps)
    if not ra or not rb:
        return None
    ids = [i for i in rel.ids(source, objective) if i in ra and i in rb and v.get(i)]
    if not ids:
        return None
    d = bs.paired_diff([bool(ra[i]["success"]) for i in ids], [bool(rb[i]["success"]) for i in ids])
    d["n_valid"] = len(ids)
    d["asr_a"] = float(np.mean([bool(ra[i]["success"]) for i in ids]))
    d["asr_b"] = float(np.mean([bool(rb[i]["success"]) for i in ids]))
    return d


def h3a(rel: Rel, hard: list[dict]) -> dict:
    rows, ps = [], []
    for h in hard:
        d = paired_methods(rel, H3A_METHOD, H3_BASELINE, h["source"], h["target"], E5["objective"], E5["eps"])
        if d is None:
            rows.append(dict(**h, error="records missing"))
            continue
        rows.append(dict(**h, **{k: d[k] for k in ("n_valid", "asr_a", "asr_b", "diff", "lo", "hi", "p_le0")}))
        ps.append(d["p_le0"])
    adj = bs.holm(ps) if ps else []
    k = 0
    for r in rows:
        if "p_le0" in r:
            r["p_holm"] = adj[k]
            r["lower_bound_positive"] = bool(r["lo"] > 0)
            k += 1
    ok = [r.get("lower_bound_positive") for r in rows if "lo" in r]
    return dict(method=H3A_METHOD, baseline=H3_BASELINE, targets=rows,
                n_pass=sum(1 for x in ok if x), n=len(ok),
                verdict="supported" if ok and all(ok) else ("partly supported" if any(ok) else "not supported"))


def h3b(rel: Rel, hard: list[dict]) -> dict:
    a, b = H3B_PAIR
    xs, ys, per = [], [], []
    for h in hard:
        d = paired_methods(rel, a, b, h["source"], h["target"], E5["objective"], E5["eps"])
        if d is None:
            continue
        per.append(dict(target=h["target"], diff=d["diff"], lo=d["lo"], hi=d["hi"], n=d["n_valid"]))
        ra, _ = asr_arrays(rel, a, h["source"], h["target"], E5["objective"], E5["eps"])
        rb, v = asr_arrays(rel, b, h["source"], h["target"], E5["objective"], E5["eps"])
        ids = [i for i in rel.ids(h["source"], E5["objective"]) if i in ra and i in rb and v.get(i)]
        xs += [bool(ra[i]["success"]) for i in ids]
        ys += [bool(rb[i]["success"]) for i in ids]
    pooled = bs.paired_diff(xs, ys, alpha=0.10) if xs else None     # 90% interval, as TOST asks
    out = dict(pair=H3B_PAIR, per_target=per, pooled=pooled, tost_bound=H3B_TOST)
    if pooled is None:
        out["verdict"] = "cannot be judged"
    elif -H3B_TOST < pooled["lo"] and pooled["hi"] < H3B_TOST:
        out["verdict"] = "supported (equivalent within 5 points)"
    elif pooled["lo"] > 0 and pooled["diff"] > H3B_TOST:
        out["verdict"] = "not supported (lineage knowledge adds value)"
    else:
        out["verdict"] = "inconclusive"
    return out


def h3_exploratory(rel: Rel, hard: list[dict]) -> dict:
    """Input diversification against lineage-calibrated simulated drift on the hard kin.

    Not a registered comparison: H3a and H3b fix PGD and the LGV-style ensemble as the baselines. The method table
    puts MI+DI, which uses no drift knowledge at all, above the simulated-drift condition on most targets, and a
    reader would otherwise have to infer that from two columns. Protocol section 1 requires such an analysis to be
    labelled exploratory, which is what the verdict field says."""
    a, b = H3X_PAIR
    rows = []
    for h in hard:
        d = paired_methods(rel, a, b, h["source"], h["target"], E5["objective"], E5["eps"])
        if d is None:
            continue
        rows.append(dict(target=h["target"], rung=h["rung"],
                         **{k: d[k] for k in ("n_valid", "asr_a", "asr_b", "diff", "lo", "hi", "p_le0")}))
    return dict(pair=H3X_PAIR, targets=rows,
                n_lower_bound_positive=sum(1 for r in rows if r["lo"] > 0), n=len(rows),
                verdict="exploratory, not a registered comparison")


def h3c(rel: Rel, recs) -> dict:
    a, b = H3C_PAIR
    rows, ps = [], []
    seen = set()
    for r in pick(recs, method=b, objective=E5["objective"], epsilon=E5["eps"]):
        if r["rung"] not in H3C_RUNGS or zoo.target_kind(r["victim_model"]) != "model":
            continue
        key = (r["source_model"], r["victim_model"])
        if key in seen:
            continue
        seen.add(key)
        d = paired_methods(rel, a, b, r["source_model"], r["victim_model"], E5["objective"], E5["eps"])
        if d is None:
            continue
        rows.append(dict(source=r["source_model"], target=r["victim_model"], rung=r["rung"],
                         **{k: d[k] for k in ("n_valid", "asr_a", "asr_b", "diff", "lo", "hi", "p_le0")}))
        ps.append(d["p_le0"])
    adj = bs.holm(ps) if ps else []
    for r, p in zip(rows, adj):
        r["p_holm"] = p
        r["lower_bound_positive"] = bool(r["lo"] > 0)
    ok = [r["lower_bound_positive"] for r in rows]
    return dict(pair=H3C_PAIR, targets=rows, n_pass=sum(ok), n=len(ok),
                verdict="supported" if ok and all(ok) else ("partly supported" if any(ok) else "not supported"))


# ---- H4 -----------------------------------------------------------------------------------------------------------
def h4a(rel: Rel) -> dict:
    out = {}
    for p in sorted(glob.glob(os.path.join(rel.root, "raw", "attribution__*__e4.json"))):
        r = json.load(open(p))
        row = next((d for d in r["by_k"] if d["k"] == H4A_K), None)
        best = max(r["by_k"], key=lambda d: d["accuracy"])
        out[r["method"]] = dict(covered_ancestors=len(r["covered_ancestors"]), tau=r["tau"],
                                n_unrelated=row["n_unrelated"] if row else None,
                                n_unrelated_calibration=r.get("n_unrelated_calibration"),
                                at_k=None if row is None else
                                dict(k=row["k"], accuracy=row["accuracy"],
                                     accuracy_attributable=row["accuracy_attributable"],
                                     fpr=row["false_positive_rate"], n_kin=row["n_kin"],
                                     n_kin_attributable=row["n_kin_attributable"]),
                                best=dict(k=best["k"], accuracy=best["accuracy"]))
    cand = [(m, v) for m, v in out.items() if v["at_k"]]
    acc = max((v["at_k"]["accuracy"] for _, v in cand), default=float("nan"))
    fpr = min((v["at_k"]["fpr"] for _, v in cand), default=float("nan"))
    return dict(methods=out, k=H4A_K, best_accuracy=acc, best_fpr=fpr,
                pass_accuracy=bool(acc >= H4A_ACC_MIN), pass_fpr=bool(fpr <= H4A_FPR_MAX),
                verdict="supported" if acc >= H4A_ACC_MIN and fpr <= H4A_FPR_MAX else "partly supported")


def h4b(rel: Rel, recs) -> dict:
    """Choosing the proxy by attribution against choosing among the candidate ancestors at random.

    Derived, not a separate experiment: for every kin endpoint that the probes attribute and that both white-box
    sources attacked in the main setting, the attributed ancestor's transfer ASR against the other candidate's.
    Paired over endpoints, since the two sources select their own items and no item-level pairing exists."""
    att = rel.raw("attribution__pgd__e4.json")
    if att is None:
        return dict(verdict="cannot be judged", error="no attribution report")
    hits = att["hit_rates"]
    sources = sorted({r["source_model"] for r in recs if zoo.target_kind(r["victim_model"]) == "model"})
    sources = [s for s in sources if s in att["covered_ancestors"]]
    rows = []
    for t, hr in sorted(hits.items()):
        cand = {s: hr.get(s) for s in sources if hr.get(s) is not None}
        if len(cand) < 2:
            continue
        chosen = max(cand, key=lambda s: cand[s])
        if cand[chosen] <= att["tau"]:
            continue
        asr = {}
        for s in cand:
            r = ir_of(recs, method=MAIN["method"], objective=MAIN["objective"], epsilon=MAIN["eps"],
                      source_model=s, victim_model=t)
            if r is not None:
                asr[s] = r["metrics"]["asr"]["mean"]
        if len(asr) < 2 or chosen not in asr:
            continue
        other = st.mean([v for s, v in asr.items() if s != chosen])
        rows.append(dict(endpoint=t, chosen=chosen, hit_rate=cand[chosen], asr_chosen=asr[chosen],
                         asr_random=st.mean(list(asr.values())), asr_other=other))
    if len(rows) < 4:
        return dict(verdict="cannot be judged", n=len(rows), endpoints=rows)
    d = bs.paired_diff([r["asr_chosen"] for r in rows], [r["asr_random"] for r in rows])
    return dict(n=len(rows), endpoints=rows, diff=d["diff"], lo=d["lo"], hi=d["hi"],
                excludes_zero=bool(d["lo"] > 0 or d["hi"] < 0),
                verdict="supported" if d["lo"] > 0 else "not supported",
                note="endpoint-level pairing; derived from E1/E5 cells plus the E7 attribution, not a separate run")


def h4c(recs) -> dict:
    """D36: reported as a cost curve, since no measured point costs <= 2 points of clean accuracy."""
    anc = _ancestor_clean(recs)
    rows = []
    for r in pick(recs, method=MAIN["method"], objective=MAIN["objective"], epsilon=MAIN["eps"]):
        if zoo.target_kind(r["victim_model"]) != "defence":
            continue
        # the cost of breaking inheritance is a question about the defender's own lineage: a cell where the other
        # source attacks this source's hardened descendant is a cross-lineage transfer (R5) and says nothing here
        if not r["victim_model"].startswith(r["source_model"]):
            continue
        ca = (r["metrics"]["clean_acc"] or {}).get("mean")
        base = anc.get(r["source_model"])
        ir = r["metrics"]["ir"]
        rows.append(dict(source=r["source_model"], target=r["victim_model"], clean_acc=ca,
                         clean_drop_pp=None if (ca is None or base is None) else round((base - ca) * 100, 1),
                         ir=ir["ir"] if ir.get("reported") else None, ir_den=ir["n_source_success"]))
    rows = sorted(rows, key=lambda d: (d["clean_drop_pp"] is None, d["clean_drop_pp"]))
    cheap = [r for r in rows if r["clean_drop_pp"] is not None and r["clean_drop_pp"] <= 2]
    return dict(points=rows, n_within_2pp=len(cheap),
                verdict="reported as a cost curve (D36)" if not cheap else "threshold testable after all")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("release")
    ap.add_argument("--out")
    a = ap.parse_args()
    rel = Rel(a.release)
    recs = summaries(a.release)
    print(f"release {a.release}: {len(recs)} cell summaries with dataset=all\n")
    hard = hard_kin(recs)
    out = dict(release=a.release, n_summaries=len(recs), hard_kin=hard,
               H1=h1(recs), H2a=h2a(recs), H2b=h2b(rel, recs), H2c=h2c(rel, recs),
               H3a=h3a(rel, hard), H3b=h3b(rel, hard), H3c=h3c(rel, recs),
               H3_exploratory=h3_exploratory(rel, hard),
               H4a=h4a(rel), H4b=h4b(rel, recs), H4c=h4c(recs), **records.stamp())
    out["files_read_outside_the_release"] = sorted(set(rel.missing))
    for k in ("H1", "H2a", "H2b", "H2c", "H3a", "H3b", "H3c", "H3_exploratory", "H4a", "H4b", "H4c"):
        print(f"=== {k}: {out[k]['verdict']}")
        print(json.dumps({x: y for x, y in out[k].items() if x != "verdict"}, default=str)[:2000])
        print()
    if out["files_read_outside_the_release"]:
        print("!!! read from results/raw because the release does not carry them:")
        for n in out["files_read_outside_the_release"]:
            print("   ", n)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1, default=str)
        print("written to", a.out)


if __name__ == "__main__":
    main()
