"""Re-analyses added during revision, computed from the released cell summaries.

Everything here reads `figures/data/*_20261208b.csv`, which are exports of the release the paper reports,
and writes `figures/data/revision_reanalysis.json` plus two LaTeX tables.

    python tables/review_reanalysis.py

Four things are computed that the first version of the paper did not report:

  1. a cluster bootstrap for the two group medians of the ladder, resampling independent training histories
     rather than targets, and the same medians over descendants alone (deployment variants removed);
  2. the conditioning diagnostic: the inheritance rate beside the target's own event rate, which says how much
     the condition in (3) of the main text removes in this panel;
  3. Wilson intervals for the cells whose bootstrap interval is degenerate (rate 0 or 1);
  4. the rank correlations of Section 6.2 with the sibling release removed from the descendant set.
"""
from __future__ import annotations

import csv
import json
import math
import os
import random
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "figures", "data")
REL = "20261208b"
SEED = 20261110

SIBLING = "qwen3vl_4b_thinking"          # R3, not a descendant: see Table 1


# ---------------------------------------------------------------- helpers

def wilson(k: int, n: int, z: float = 1.959963985) -> tuple[float, float]:
    """Wilson score interval; defined at k = 0 and k = n, where the percentile bootstrap is degenerate."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1.0 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return float("nan")
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def pearson(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((x - mb) ** 2 for x in b))
    if sa == 0 or sb == 0:
        return float("nan")
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)


def spearman(a, b):
    return pearson(rank(a), rank(b))


def perm_p(a, b, reps=10000, seed=SEED):
    rng = random.Random(seed)
    obs = abs(spearman(a, b))
    bb = list(b)
    hit = 1
    for _ in range(reps):
        rng.shuffle(bb)
        if abs(spearman(a, bb)) >= obs - 1e-12:
            hit += 1
    return hit / (reps + 1)


def loo_range(a, b):
    out = []
    for i in range(len(a)):
        aa = a[:i] + a[i + 1:]
        bb = b[:i] + b[i + 1:]
        out.append(spearman(aa, bb))
    return min(out), max(out)


# ---------------------------------------------------------------- data

def load_cells():
    with open(os.path.join(DATA, f"cells_main_{REL}.csv"), newline="") as fh:
        return list(csv.DictReader(fh))


def main_cells(rows):
    """The ladder population of Section 6.1: test split, PGD, O1, 4/255, pooled datasets, released models."""
    out = []
    for r in rows:
        if (r["split"] == "test" and r["method"] == "pgd" and r["objective"] == "O1"
                and r["epsilon"] == "4" and r["dataset"] == "all" and r["target_kind"] == "model"):
            out.append(r)
    return out


def cluster_of(source: str, target: str, rung: str) -> str:
    """One independent training history per cluster.

    A reference and its deployment variants are one cluster; the controlled fine-tunes of one reference share a
    base checkpoint and training data, so they are one cluster; every public release is its own cluster and is
    the same cluster when it is evaluated from both references.
    """
    base = source.split("#")[0]
    if target.split("#")[0] == base:                       # the reference itself or a deployment variant of it
        return f"self:{base}"
    if "@" in target:                                      # controlled fine-tune, drift point or defence
        return f"controlled:{base}"
    return f"public:{target.split('#')[0]}"                # a released model, quantized or not


# ---------------------------------------------------------------- analyses

def ladder(cells):
    near, far = [], []
    for r in cells:
        if not r["ir"] or not r["ir_den"]:
            continue
        den = int(r["ir_den"])
        if den < 50:
            continue
        rec = dict(source=r["source_model"], target=r["victim_model"], rung=r["rung"],
                   ir=float(r["ir"]), asr=float(r["asr"]), den=den,
                   cluster=cluster_of(r["source_model"], r["victim_model"], r["rung"]))
        if r["rung"] in ("R1", "R2"):      # as in Section 6.1: R0 is the reference against itself
            near.append(rec)
        elif r["rung"] in ("R4", "R5", "R6"):
            far.append(rec)
    return near, far


def cluster_bootstrap(recs, reps=10000, seed=SEED):
    by = defaultdict(list)
    for r in recs:
        by[r["cluster"]].append(r["ir"])
    keys = sorted(by)
    rng = random.Random(seed)
    meds = []
    for _ in range(reps):
        draw = []
        for _ in range(len(keys)):
            draw.extend(by[keys[rng.randrange(len(keys))]])
        meds.append(median(draw))
    meds.sort()
    return meds[int(0.025 * reps)], meds[int(0.975 * reps)], len(keys)


def conditioning(cells):
    """IR beside the target's own event rate, and the reference's event rate on the same setting."""
    out = []
    for r in cells:
        if not r["ir"] or not r["ir_den"] or int(r["ir_den"]) < 50:
            continue
        ir, asr = float(r["ir"]), float(r["asr"])
        out.append(dict(source=r["source_model"], target=r["victim_model"], rung=r["rung"],
                        ir=ir, asr=asr, diff=ir - asr, ratio=(ir / asr if asr > 0 else float("nan")),
                        den=int(r["ir_den"]), n=int(r["num_valid"])))
    return out


def reference_rate(cells):
    out = {}
    for r in cells:
        if r["rung"] == "R0" and r["source_model"] == r["victim_model"]:
            out[r["source_model"]] = float(r["asr"])
    return out


def drift():
    with open(os.path.join(DATA, f"pairs_drift_{REL}.csv"), newline="") as fh:
        rows = list(csv.DictReader(fh))
    def block(sel, label):
        ir = [float(r["ir"]) for r in sel]
        dn = [float(r["rel_drift_all"]) for r in sel]
        se = [float(r["sensitivity_S"]) for r in sel]
        d = dict(label=label, n=len(sel),
                 rho_drift=spearman(dn, ir), p_drift=perm_p(dn, ir),
                 rho_sens=spearman(se, ir), p_sens=perm_p(se, ir))
        if len(sel) > 3:
            d["loo_drift"] = loo_range(dn, ir)
            d["loo_sens"] = loo_range(se, ir)
        return d
    all30 = rows
    desc = [r for r in rows if r["target"] != SIBLING]
    pub = [r for r in rows if r["kind"] == "public"]
    pubd = [r for r in pub if r["target"] != SIBLING]
    ctrl = [r for r in rows if r["kind"] == "controlled"]
    return [block(all30, "all pairs, as first reported (includes the sibling)"),
            block(desc, "descendants only (sibling removed)"),
            block(pub, "public, as first reported"),
            block(pubd, "public descendants (sibling removed)"),
            block(ctrl, "controlled fine-tunes")], rows


def newcombe(k1, n1, k2, n2, z: float = 1.959963985):
    """Difference of two proportions on overlapping but not identical item sets (Newcombe's method 10).

    The two endpoints of a matched-norm comparison screen different items, so no paired interval is available
    from cell summaries; treating them as independent is the conservative choice.
    """
    l1, u1 = wilson(k1, n1, z)
    l2, u2 = wilson(k2, n2, z)
    p1, p2 = k1 / n1, k2 / n2
    return ((p1 - p2) - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2),
            (p1 - p2) + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))


def trajectory(cells, source: str, descendant: str, ref_clean: float):
    """Points along one interpolation path, with the prespecified clean-accuracy screen marked."""
    out = []
    for r in cells:
        v = r["victim_model"]
        if not (r["split"] == "test" and r["method"] == "pgd" and r["objective"] == "O1"
                and r["epsilon"] == "4" and r["dataset"] == "all" and r["target_kind"] == "drift"):
            continue
        if r["source_model"] != source or f":{descendant}:" not in v:
            continue
        if not r["ir"] or not r["ir_den"]:
            continue
        kind, _, rest = v.split("@", 1)[1].partition(":")
        alpha = float(rest.rsplit(":", 1)[1])
        den = int(r["ir_den"])
        out.append(dict(kind=kind, alpha=alpha, ir=float(r["ir"]), den=den, k=round(float(r["ir"]) * den),
                        clean=float(r["clean_acc"]), passes=float(r["clean_acc"]) >= 0.8 * ref_clean,
                        below_floor=den < 50))
    return sorted(out, key=lambda d: (d["kind"], d["alpha"]))


def contrasts(traj):
    """Measured direction against (a) the norm-matched control at the same alpha, (b) the control point whose
    retained clean accuracy is closest to the measured point's."""
    by = defaultdict(dict)
    for p in traj:
        by[p["kind"]][p["alpha"]] = p
    meas = by.get("interp", {})
    out = []
    for kind in ("randA", "randB"):
        ctrl = by.get(kind, {})
        if not ctrl:
            continue
        for a, m in sorted(meas.items()):
            if m["below_floor"]:
                continue
            same = ctrl.get(a)
            if same and not same["below_floor"]:
                lo, hi = newcombe(m["k"], m["den"], same["k"], same["den"])
                out.append(dict(control=kind, match="same alpha", alpha=a, passes=m["passes"],
                                ir=100 * m["ir"], ir_ctrl=100 * same["ir"], ctrl_alpha=a,
                                clean=100 * m["clean"], clean_ctrl=100 * same["clean"],
                                diff=100 * (m["ir"] - same["ir"]), lo=100 * lo, hi=100 * hi))
            cand = [c for c in ctrl.values() if not c["below_floor"]]
            if cand:
                near = min(cand, key=lambda c: abs(c["clean"] - m["clean"]))
                lo, hi = newcombe(m["k"], m["den"], near["k"], near["den"])
                out.append(dict(control=kind, match="matched clean accuracy", alpha=a, passes=m["passes"],
                                ir=100 * m["ir"], ir_ctrl=100 * near["ir"], ctrl_alpha=near["alpha"],
                                clean=100 * m["clean"], clean_ctrl=100 * near["clean"],
                                diff=100 * (m["ir"] - near["ir"]), lo=100 * lo, hi=100 * hi))
    return out


def condition_contrasts(rows, eps="2", obj="O1"):
    """Every target each pair of conditions was run on, not only the five selected on the test rates.

    Point estimates only: a paired interval needs the item-level records, which the released archive carries.
    """
    table = defaultdict(dict)
    for r in rows:
        if (r["split"] == "test" and r["objective"] == obj and r["epsilon"] == eps
                and r["dataset"] == "all" and r["target_kind"] == "model" and r["rung"] == "R2"):
            table[(r["source_model"], r["victim_model"])][r["method"]] = float(r["asr"])
    out = {}
    for a, b in (("dpa_r", "pgd"), ("lgv", "pgd"), ("dpa_r", "lgv"), ("mi_di", "pgd")):
        d = [100 * (v[a] - v[b]) for v in table.values() if a in v and b in v]
        if not d:
            continue
        hard = [100 * (v[a] - v[b]) for k, v in table.items()
                if a in v and b in v and v["pgd"] < 0.8]
        out[f"{a}-{b}"] = dict(n=len(d), median=median(d), lo=min(d), hi=max(d),
                               n_hard=len(hard), median_hard=median(hard) if hard else float("nan"))
    return out


def degenerate(cells):
    """Cells whose percentile bootstrap interval collapses, with the Wilson interval instead."""
    out = []
    for r in cells:
        if not r["ir"] or not r["ir_den"] or int(r["ir_den"]) < 50:
            continue
        ir, den = float(r["ir"]), int(r["ir_den"])
        k = round(ir * den)
        if k in (0, den):
            lo, hi = wilson(k, den)
            out.append(dict(source=r["source_model"], target=r["victim_model"], rung=r["rung"],
                            ir=ir, den=den, boot=[float(r["ir_lo"]), float(r["ir_hi"])], wilson=[lo, hi]))
    return out


def ablation_intervals():
    """Wilson intervals for Table 7(a): rates printed with the eligible-item count of their column."""
    tab = {
        "PGD":              dict(ref=95.7, c3=82.3, interp=74.5, sib=26.5),
        "LGV ensemble":     dict(ref=93.5, c3=86.2, interp=74.0, sib=32.2),
        "Simulated (R)":    dict(ref=94.1, c3=87.3, interp=72.9, sib=30.7),
        "Known drift (K)":  dict(ref=96.2, c3=87.5, interp=76.5, sib=31.3),
        "All three":        dict(ref=90.3, c3=79.8, interp=71.1, sib=31.3),
        "no profile match": dict(ref=94.7, c3=86.6, interp=74.3, sib=30.1),
    }
    n = dict(ref=494, c3=441, interp=439, sib=339)
    out = {}
    for name, row in tab.items():
        out[name] = {c: [round(100 * x, 1) for x in wilson(round(row[c] / 100 * n[c]), n[c])] for c in n}
    out["_n"] = n
    return out


# ---------------------------------------------------------------- report

def main():
    cells = load_cells()
    mc = main_cells(cells)
    near, far = ladder(mc)
    res = {}

    res["ladder"] = dict(
        n_near=len(near), n_far=len(far),
        median_near=100 * median([r["ir"] for r in near]),
        median_far=100 * median([r["ir"] for r in far]),
        lowest_near=100 * min(r["ir"] for r in near),
        highest_far=100 * max(r["ir"] for r in far),
    )
    lo, hi, k = cluster_bootstrap(near)
    res["ladder"]["cluster_ci_near"] = [100 * lo, 100 * hi]
    res["ladder"]["clusters_near"] = k
    lo, hi, k = cluster_bootstrap(far)
    res["ladder"]["cluster_ci_far"] = [100 * lo, 100 * hi]
    res["ladder"]["clusters_far"] = k

    r2 = [r for r in near if r["rung"] == "R2"]
    res["ladder"]["median_R2_only"] = 100 * median([r["ir"] for r in r2])
    res["ladder"]["n_R2"] = len(r2)
    lo, hi, k = cluster_bootstrap(r2)
    res["ladder"]["cluster_ci_R2"] = [100 * lo, 100 * hi]
    res["ladder"]["clusters_R2"] = k

    cond = conditioning(mc)
    res["conditioning"] = dict(
        reference_event_rate={k: 100 * v for k, v in reference_rate(mc).items()},
        near_median_diff=100 * median([c["diff"] for c in cond if c["rung"] in ("R1", "R2")]),
        near_max_abs_diff=100 * max(abs(c["diff"]) for c in cond if c["rung"] in ("R1", "R2")),
        far_median_diff=100 * median([c["diff"] for c in cond if c["rung"] in ("R4", "R5", "R6")]),
        far_max_abs_diff=100 * max(abs(c["diff"]) for c in cond if c["rung"] in ("R4", "R5", "R6")),
        all_median_ratio=median([c["ratio"] for c in cond]),
        all_max_ratio=max(c["ratio"] for c in cond),
        rows=sorted(cond, key=lambda c: -abs(c["diff"]))[:10],
    )

    blocks, pairs = drift()
    res["drift"] = blocks
    res["drift_sibling_row"] = [r for r in pairs if r["target"] == SIBLING]
    res["n_public_descendants"] = sum(1 for r in pairs if r["kind"] == "public" and r["target"] != SIBLING)

    tb = trajectory(cells, "qwen3vl_4b_instruct", "qwen3vl_4b_thinking", 0.988)
    ta = trajectory(cells, "qwen25vl_7b", "pixelreasoner_7b", 0.988)
    res["trajectory_B"] = tb
    res["trajectory_A"] = ta
    res["contrasts_B"] = contrasts(tb)
    res["condition_contrasts"] = condition_contrasts(cells)

    res["degenerate_cells"] = degenerate(mc)
    res["ablation_wilson"] = ablation_intervals()

    with open(os.path.join(DATA, "revision_reanalysis.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)

    L = res["ladder"]
    print(f"ladder: near n={L['n_near']} median={L['median_near']:.1f} "
          f"cluster95={L['cluster_ci_near'][0]:.1f}-{L['cluster_ci_near'][1]:.1f} over {L['clusters_near']} clusters")
    print(f"        far  n={L['n_far']} median={L['median_far']:.1f} "
          f"cluster95={L['cluster_ci_far'][0]:.1f}-{L['cluster_ci_far'][1]:.1f} over {L['clusters_far']} clusters")
    print(f"        R2 only n={L['n_R2']} median={L['median_R2_only']:.1f} "
          f"cluster95={L['cluster_ci_R2'][0]:.1f}-{L['cluster_ci_R2'][1]:.1f}")
    C = res["conditioning"]
    print("reference event rate:", {k: round(v, 1) for k, v in C["reference_event_rate"].items()})
    print(f"IR - ASR_t: near median {C['near_median_diff']:+.1f} pp (max |diff| {C['near_max_abs_diff']:.1f}), "
          f"far median {C['far_median_diff']:+.1f} pp (max |diff| {C['far_max_abs_diff']:.1f})")
    for b in res["drift"]:
        print(f"drift[{b['label']}] n={b['n']} rho_drift={b['rho_drift']:+.3f} (p={b['p_drift']:.3f}) "
              f"rho_sens={b['rho_sens']:+.3f} (p={b['p_sens']:.3f})")
    print("public descendants excluding the sibling:", res["n_public_descendants"])
    print("degenerate bootstrap cells:", len(res["degenerate_cells"]))
    print("\ntrajectory towards the sibling (screen = 80% of the reference's 98.8% clean accuracy):")
    for p in res["trajectory_B"]:
        print(f"  {p['kind']:7s} a={p['alpha']:<4} ir={100*p['ir']:5.1f} clean={100*p['clean']:5.1f} "
              f"{'pass' if p['passes'] else 'FAILS SCREEN':12s} {'(below floor)' if p['below_floor'] else ''}")
    print("contrasts, measured direction minus control:")
    for c in res["contrasts_B"]:
        print(f"  {c['control']} {c['match']:22s} a={c['alpha']:<4} {'screen pass' if c['passes'] else 'screen fail'}"
              f"  {c['ir']:5.1f} vs {c['ir_ctrl']:5.1f} (a={c['ctrl_alpha']}, clean {c['clean']:.1f} vs "
              f"{c['clean_ctrl']:.1f})  diff {c['diff']:+6.1f} [{c['lo']:+6.1f},{c['hi']:+6.1f}]")
    print("\ncondition contrasts over every R2 target run at 2/255, point estimates:")
    for k, v in res["condition_contrasts"].items():
        print(f"  {k:12s} n={v['n']:2d} median {v['median']:+5.1f} range [{v['lo']:+5.1f},{v['hi']:+5.1f}] "
              f"| hard subset n={v['n_hard']} median {v['median_hard']:+5.1f}")


if __name__ == "__main__":
    main()
