"""Second-round re-analyses, computed from per-item records (no new generations).

Run inside WSL with the experiment code importable:

    PYTHONPATH=/path/to/advlineage/code python3 \
        tables/revision3_reanalysis.py <release_root> <natural_items_A> <natural_items_B>

<release_root> is a copy of release main_20261208b holding at least items/MAIN__pgd__*, items/clean__* and
selected/. The natural-error directories are the unpacked `results_natural/items` of the two archives in
results/release/. Output: figures/data/revision3.json and figures/data/ladder_full.csv.

Three analyses:
  1. Inheritance on the common item set: for each reference, the items eligible for every ladder target with a
     reported rate; the rates are recomputed on that one set so that differences in eligibility cannot move them.
  2. The full ladder: every target at 4/255 with the parseable-incorrect-answer event, deployment variants, the
     sibling release and the three defences included, so that the ladder can be read as one ordering.
  3. Naturally occurring errors with the shared difficulty of an item removed: error consistency (Cohen's kappa
     on the error indicators) and a Mantel-Haenszel odds ratio stratified by how many other models of the same
     unit err on the item.
"""
from __future__ import annotations

import glob
import json
import math
import os
import random
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "figures", "data")
sys.path.insert(0, HERE)
SEED = 20261110
MIN_DEN = 50
SOURCES = ("qwen25vl_7b", "qwen3vl_4b_instruct")

from advlineage.data import datasets, index          # noqa: E402
from advlineage.attacks import objectives            # noqa: E402
from advlineage.models import zoo                    # noqa: E402
from advlineage.eval import records                  # noqa: E402
from advlineage.run.summarize import _valid          # noqa: E402

import natural_errors as ne                          # noqa: E402


def median(xs):
    s = sorted(xs)
    n = len(s)
    return float("nan") if n == 0 else (s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2]))


def wilson(k, n, z=1.959963985):
    if n == 0:
        return (float("nan"), float("nan"))
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else float("nan")


def perm_p(a, b, reps=10000, seed=SEED):
    rng = random.Random(seed)
    obs = abs(spearman(a, b))
    bb = list(b)
    hit = 0
    for _ in range(reps):
        rng.shuffle(bb)
        hit += abs(spearman(a, bb)) >= obs - 1e-12
    return (hit + 1) / (reps + 1)


# ------------------------------------------------------------------ 1 and 2: the perturbed ladder

def unsafe(s: str) -> str:
    return s.replace("+", ":")


def ladder(rel_root: str):
    items = {i["item_id"]: i for ds in datasets.READERS for i in index.load(ds, "test")}
    out = {}
    for src in SOURCES:
        sel = json.load(open(os.path.join(rel_root, "selected", f"{records.safe(src)}__test.json")))
        ids = [i for _, v in sel["pools"].items() for i in v
               if i in items and objectives.applicable("O1", items[i])]
        clean_s = records.by_item(os.path.join(rel_root, "items", f"clean__{records.safe(src)}.jsonl"))
        pre = f"MAIN__pgd__{records.safe(src)}__O1_e4__"
        src_rec = records.by_item(os.path.join(rel_root, "items", pre + records.safe(src) + ".jsonl"))
        rows = []
        for p in sorted(glob.glob(os.path.join(rel_root, "items", pre + "*.jsonl"))):
            tname = os.path.basename(p)[len(pre):-6]
            tid = unsafe(tname)
            kind = zoo.target_kind(tid)
            if kind == "drift":
                continue
            try:
                rung = zoo.rung(src, tid)
            except Exception:  # noqa
                continue
            tgt = records.by_item(p)
            clean_t = records.by_item(os.path.join(rel_root, "items", f"clean__{tname}.jsonl"))
            paired = [i for i in ids if i in tgt and i in src_rec
                      and _valid(items[i], clean_t.get(i), "O1") and _valid(items[i], clean_s.get(i), "O1")]
            den = [i for i in paired if src_rec[i]["success"]]
            k = sum(bool(tgt[i]["success"]) for i in den)
            rows.append(dict(source=src, target=tid, kind=kind, rung=rung, den=len(den), k=k,
                             ir=k / len(den) if den else float("nan"), den_ids=set(den), tgt=tgt))
        out[src] = rows
    return out


def common_set(rows):
    """Items that are paired source events for every reported model target of one reference."""
    rep = [r for r in rows if r["kind"] == "model" and r["den"] >= MIN_DEN]
    common = set.intersection(*[r["den_ids"] for r in rep])
    res = []
    for r in rep:
        k = sum(bool(r["tgt"][i]["success"]) for i in common)
        res.append(dict(target=r["target"], rung=r["rung"], ir_all=r["ir"], den_all=r["den"],
                        ir_common=k / len(common) if common else float("nan"), k_common=k))
    # the same with the one smallest eligible set left out, which is where the intersection collapses
    return common, res


def groups(rows, key):
    near = [r[key] for r in rows if r["rung"] in ("R1", "R2")]
    far = [r[key] for r in rows if r["rung"] in ("R4", "R5", "R6")]
    return dict(near_median=median(near), near_min=min(near), far_median=median(far), far_max=max(far),
                n_near=len(near), n_far=len(far))


# ------------------------------------------------------------------ 3: naturally occurring errors

def natural(dir_a: str, dir_b: str):
    out = {}
    for key, d in (("qwen25vl_7b", dir_a), ("qwen3vl_4b_instruct", dir_b)):
        recs = {os.path.basename(p)[len("clean__"):-6]: ne.load(p)
                for p in glob.glob(os.path.join(d, "clean__*.jsonl"))}
        rungs = ne.RUNGS[key]
        ref = recs[key]
        others = [m for m in recs if m != key]
        res = []
        for t in others:
            if t not in rungs:
                continue
            tgt = recs[t]
            rest = [m for m in recs if m not in (key, t)]
            ids = [i for i in ref if i in tgt and not ref[i].get("parse_failed") and not tgt[i].get("parse_failed")]
            es = [not ref[i]["correct"] for i in ids]
            et = [not tgt[i]["correct"] for i in ids]
            n = len(ids)
            ps, pt = sum(es) / n, sum(et) / n
            cobs = sum(a == b for a, b in zip(es, et)) / n
            cexp = ps * pt + (1 - ps) * (1 - pt)
            kappa = (cobs - cexp) / (1 - cexp)
            # difficulty of item i: how many of the other models of this unit answer it incorrectly (parsed only)
            strata = defaultdict(lambda: [0, 0, 0, 0])      # a: both err, b: s only, c: t only, d: neither
            for i, a, b in zip(ids, es, et):
                diff = sum(1 for m in rest if i in recs[m] and not recs[m][i].get("parse_failed")
                           and not recs[m][i]["correct"])
                cell = strata[diff]
                cell[0 if (a and b) else 1 if a else 2 if b else 3] += 1
            num = den = 0.0
            for a_, b_, c_, d_ in strata.values():
                tot = a_ + b_ + c_ + d_
                if tot:
                    num += a_ * d_ / tot
                    den += b_ * c_ / tot
            or_mh = num / den if den else float("inf")
            # within-stratum agreement beyond chance, pooled (a difficulty-adjusted kappa)
            po = pe = w = 0.0
            for a_, b_, c_, d_ in strata.values():
                tot = a_ + b_ + c_ + d_
                if tot < 2:
                    continue
                p1, p2 = (a_ + b_) / tot, (a_ + c_) / tot
                po += (a_ + d_)
                pe += tot * (p1 * p2 + (1 - p1) * (1 - p2))
                w += tot
            kappa_adj = ((po - pe) / w) / (1 - pe / w) if w and pe < w else float("nan")
            acc_t = 1 - pt
            res.append(dict(target=t, rung=rungs[t], n=n, kappa=kappa, kappa_adj=kappa_adj, or_mh=or_mh,
                            log_or_mh=math.log(or_mh) if 0 < or_mh < float("inf") else float("nan"),
                            clean_acc_t=acc_t, acc_gap=abs(acc_t - (1 - ps)), n_other=len(rest)))
        out[key] = res
    pooled = out["qwen25vl_7b"] + out["qwen3vl_4b_instruct"]
    kin = [r for r in pooled if r["rung"] == "R2"]
    far = [r for r in pooled if r["rung"] in ("R4", "R5", "R6")]
    sib = [r for r in pooled if r["rung"] == "R3"]
    summ = {}
    for k in ("kappa", "kappa_adj", "log_or_mh"):
        summ[k] = dict(kin_median=median([r[k] for r in kin]), kin_min=min(r[k] for r in kin),
                       kin_max=max(r[k] for r in kin),
                       far_median=median([r[k] for r in far]), far_min=min(r[k] for r in far),
                       far_max=max(r[k] for r in far),
                       sibling=[r[k] for r in sib])
    rungnum = [int(r["rung"][1]) for r in pooled]
    for k in ("kappa", "kappa_adj"):
        xs = [r[k] for r in pooled]
        summ[k]["rho_rung"] = spearman(rungnum, xs)
        summ[k]["p_rung"] = perm_p(rungnum, xs)
        summ[k]["rho_gap"] = spearman([r["acc_gap"] for r in pooled], xs)
        summ[k]["p_gap"] = perm_p([r["acc_gap"] for r in pooled], xs)
    return out, summ


def main():
    rel_root, dir_a, dir_b = sys.argv[1:4]
    lad = ladder(rel_root)
    js = dict(common={}, ladder={}, natural={})
    csv_rows = []
    for src, rows in lad.items():
        common, res = common_set(rows)
        js["common"][src] = dict(n_common=len(common), targets=res,
                                 all=groups(res, "ir_all"), on_common=groups(res, "ir_common"))
        rep = [r for r in rows if r["den"] >= MIN_DEN]
        js["ladder"][src] = [dict(target=r["target"], kind=r["kind"], rung=r["rung"], den=r["den"], k=r["k"],
                                  ir=r["ir"], lo=wilson(r["k"], r["den"])[0], hi=wilson(r["k"], r["den"])[1])
                             for r in rep]
        for r in rep:
            csv_rows.append((src, r["target"], r["kind"], r["rung"], r["den"], r["k"], r["ir"]))
    nat, summ = natural(dir_a, dir_b)
    js["natural"] = dict(per_target=nat, summary=summ)
    with open(os.path.join(DATA, "revision3.json"), "w") as f:
        json.dump(js, f, indent=1, default=float)
    with open(os.path.join(DATA, "ladder_full.csv"), "w") as f:
        f.write("source,target,kind,rung,den,k,ir\n")
        for r in csv_rows:
            f.write(",".join(str(x) for x in r[:6]) + f",{r[6]:.6f}\n")
    # console summary
    for src in SOURCES:
        c = js["common"][src]
        print(f"[{src}] common items {c['n_common']}: all {c['all']}  common {c['on_common']}")
        for t in c["targets"]:
            print(f"   {t['rung']} {t['target']:44s} {100*t['ir_all']:6.1f} -> {100*t['ir_common']:6.1f}")
        for r in js["ladder"][src]:
            if r["kind"] != "model":
                print(f"   [{r['kind']}] {r['rung']} {r['target']:40s} {100*r['ir']:6.1f} ({r['den']})")
    print(json.dumps(summ, indent=1, default=float))
    for key in nat:
        for r in nat[key]:
            print(f"  {key[:6]} {r['rung']} {r['target']:28s} n={r['n']:4d} kappa={r['kappa']:.3f} "
                  f"adj={r['kappa_adj']:.3f} ORmh={r['or_mh']:.2f} acc={r['clean_acc_t']:.3f}")


if __name__ == "__main__":
    main()
