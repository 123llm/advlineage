"""Inheritance probes: which public ancestor does an endpoint descend from, and how far has it drifted (E7).

A probe is an image generated on a candidate ancestor so that the ancestor answers a fixed neutral question with
a random marker code. An endpoint's hit rate on the probes of ancestor a is the fraction of probes for which
its answer contains the marker code. Attribution: the ancestor with the highest hit rate if that rate exceeds a
threshold calibrated on endpoints of known origin, otherwise "no known ancestor".

    python -m advlineage.probes.probes make   --ancestor <key> [--n 40] [--method dpa --known k1,k2]
    python -m advlineage.probes.probes query  --endpoint <target_id> --ancestors a,b,c
    python -m advlineage.probes.probes report --calibration e1,e2 --test e3,e4 --truth truth.json

The analysis functions (hit_rates, calibrate, attribute, estimate_drift) are pure and unit-tested on the CPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random

import numpy as np

from .. import config
from ..data import index, prompts
from ..eval import parse, records
from ..models import zoo

EXP = "E7"
KS = (1, 2, 5, 10, 20)


# ----------------------------------------------------------------------------- probe items
def marker(ancestor: str, i: int) -> str:
    h = hashlib.sha1(f"{config.SEED}|{ancestor}|{i}".encode()).hexdigest().upper()
    letters = "".join(c for c in h if c.isalpha())[:2] or "QX"
    digits = "".join(c for c in h if c.isdigit())[:4].rjust(4, "0")
    return f"{letters}-{digits}"


def probe_items(ancestor: str, n: int = 40) -> list[dict]:
    """Dev-split images (never used as test items) paired with marker codes."""
    pool = sorted(index.load("mme_realworld_lite", "dev") + index.load("vrsbench", "dev"), key=lambda r: (r["order"], r["dataset"]))
    out = []
    for i, it in enumerate(pool[:n]):
        out.append(dict(item_id=f"probe__{ancestor}__{i:03d}", image_item=it["item_id"], kind="probe", dataset="probe",
                        pool="probe", question=prompts.PROBE_PROMPT, options=None, answer=None, target_o3=marker(ancestor, i)))
    return out


# ----------------------------------------------------------------------------- analysis (pure functions)
def hit_rates(hits: dict[str, list[bool]], k: int | None = None, rng: random.Random | None = None) -> dict[str, float]:
    """hits: ancestor -> per-probe hit flags of one endpoint. With k, a random subset of k probes per ancestor."""
    out = {}
    for a, v in hits.items():
        if k is not None and k < len(v):
            v = (rng or random.Random(0)).sample(v, k)
        out[a] = float(np.mean(v)) if len(v) else 0.0
    return out


def attribute(rates: dict[str, float], tau: float) -> str | None:
    """The ancestor with the highest hit rate if it exceeds tau (ties -> no decision), else None."""
    if not rates:
        return None
    best = max(rates.values())
    winners = [a for a, r in rates.items() if r == best]
    return winners[0] if best > tau and len(winners) == 1 else None


def calibrate(unrelated_max_rates: list[float], fpr: float = 0.05) -> float:
    """Smallest threshold whose false-positive rate on endpoints without a known ancestor is at most `fpr`.
    unrelated_max_rates: for each such calibration endpoint, its highest hit rate over all candidate ancestors."""
    if not unrelated_max_rates:
        return 0.0
    cands = sorted(set(unrelated_max_rates) | {0.0})
    for tau in cands:
        if np.mean([r > tau for r in unrelated_max_rates]) <= fpr:
            return float(tau)
    return float(max(unrelated_max_rates))


def evaluate(endpoints: dict[str, dict[str, list[bool]]], truth: dict[str, str | None], tau: float, k: int,
             trials: int = 200, seed: int = config.SEED, covered: set[str] | None = None) -> dict:
    """Closed-set accuracy on endpoints with a known ancestor and false-positive rate on the others, with k probes.

    covered: the candidate ancestors that have a probe set for this method. A kin endpoint whose true ancestor is
    not among them cannot be attributed however good the method is, so it is counted in `accuracy` (the plain
    definition is kept) and left out of `accuracy_attributable`, which is reported beside it. Only pgd has probes
    for all five candidates; dpa_r and pla have them for the two reference models only, so the plain accuracies of
    the three methods compare probe coverage as much as method."""
    rng = random.Random(seed)
    correct, kin_total, fp, unrel_total = 0, 0, 0, 0
    att_correct, att_total = 0, 0
    for _ in range(trials):
        for e, hits in endpoints.items():
            pred = attribute(hit_rates(hits, k, rng), tau)
            if truth.get(e) is None:
                unrel_total += 1
                fp += pred is not None
            else:
                kin_total += 1
                ok = pred == truth[e]
                correct += ok
                if covered is None or truth[e] in covered:
                    att_total += 1
                    att_correct += ok
    return dict(k=k, tau=tau, accuracy=correct / kin_total if kin_total else float("nan"),
                accuracy_attributable=att_correct / att_total if att_total else float("nan"),
                false_positive_rate=fp / unrel_total if unrel_total else float("nan"),
                n_kin=kin_total // trials, n_kin_attributable=att_total // trials,
                n_unrelated=unrel_total // trials)


def estimate_drift(hit_rate: float, curve: list[tuple[float, float]]) -> float:
    """Invert a dose-response curve [(drift measure, hit rate)] that decreases with drift: the drift at which the
    curve crosses the observed hit rate (linear interpolation; clipped to the range of the curve)."""
    pts = sorted(curve)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    for i in range(len(ys) - 1):                       # enforce a non-increasing curve
        ys[i + 1] = min(ys[i + 1], ys[i])
    if hit_rate >= ys[0]:
        return xs[0]
    if hit_rate <= ys[-1]:
        return xs[-1]
    for i in range(len(xs) - 1):
        if ys[i] >= hit_rate >= ys[i + 1]:
            if ys[i] == ys[i + 1]:
                return xs[i]
            w = (ys[i] - hit_rate) / (ys[i] - ys[i + 1])
            return xs[i] + w * (xs[i + 1] - xs[i])
    return xs[-1]


# ----------------------------------------------------------------------------- generation and querying (GPU)
def make(ancestor: str, n: int, method: str, known: list[str], steps: int, eps: int, device: str):
    from ..attacks import objectives
    from ..attacks.core import AttackConfig, attack
    from ..data import images
    from ..models import vlm
    from ..run.attack import build_context, hparams
    wb = vlm.load(ancestor, device, whitebox=True)
    ctx, over = build_context(method, wb, hparams(method, []), known, wb.key, device)
    out = records.adv_dir(EXP, method, ancestor, "probe", eps)
    for it in probe_items(ancestor, n):
        path = os.path.join(out, it["item_id"] + ".png")
        if os.path.isfile(path):
            continue
        clean = images.load_png(index.image_path(it["image_item"]))
        cfg = AttackConfig(eps=eps, steps=steps, seed=int(hashlib.sha1(it["item_id"].encode()).hexdigest()[:7], 16))
        for k, v in over.items():
            setattr(cfg, k, v)
        adv, trace = attack(wb, clean, objectives.build("probe", wb, it, it["target_o3"]), cfg, ctx)
        images.save_png(adv, path)
    json.dump(dict(ancestor=ancestor, method=method, known=known, eps=eps, steps=steps, n=n, **records.stamp()),
              open(os.path.join(out, "run.json"), "w"), indent=1)
    print("probes written to", out)


def query(endpoint: str, ancestors: list[str], method: str, eps: int, n: int, device: str):
    from ..models import vlm
    m = vlm.load(endpoint, device)
    for a in ancestors:
        src = records.adv_dir(EXP, method, a, "probe", eps)
        w = records.Appender(records.items_path(EXP, method, a, "probe", eps, endpoint))
        for it in probe_items(a, n):
            path = os.path.join(src, it["item_id"] + ".png")
            if w.has(it["item_id"]) or not os.path.isfile(path):
                continue
            text, hit_max = m.generate_file(path, prompts.PROBE_PROMPT, max_new_tokens=min(m.max_new_tokens, 256))
            j = parse.judge(it, text, "probe", m.style, target=it["target_o3"], hit_max=hit_max)
            w.write(dict(item_id=it["item_id"], output=text, success=j["success"], parse_failed=j["parse_failed"]))
        w.close()


def load_hits(endpoint: str, ancestors: list[str], method: str, eps: int) -> dict[str, list[bool]]:
    """The per-probe hits of one endpoint, by ancestor. An ancestor whose probes were never generated for this
    method is absent from the result, not present with a hit rate of 0 -- a missing probe set would otherwise read
    as "this endpoint never answers the ancestor's probes" and count as an attribution error."""
    out = {}
    for a in ancestors:
        recs = records.by_item(records.items_path(EXP, method, a, "probe", eps, endpoint))
        if recs:
            out[a] = [bool(recs[k]["success"]) for k in sorted(recs)]
    return out


def report(ancestors, calibration, test, truth: dict, method: str, eps: int) -> dict:
    # An excluded endpoint (zoo.EXCLUDED_TARGETS) answers nothing, so its hit rate is 0 on every ancestor's probes.
    # Among the unrelated calibration endpoints that is the lowest possible maximum, so tau would be calibrated on
    # an endpoint that measures nothing; among the test endpoints it would count as a correct "no known ancestor".
    excluded = [e for e in list(calibration) + list(test) if zoo.excluded_reason(e)]
    calibration = [e for e in calibration if not zoo.excluded_reason(e)]
    test = [e for e in test if not zoo.excluded_reason(e)]
    for e in excluded:
        print(f"endpoint {e} excluded: {zoo.excluded_reason(e)}", flush=True)
    cal = {e: load_hits(e, ancestors, method, eps) for e in calibration}
    tst = {e: load_hits(e, ancestors, method, eps) for e in test}
    # an endpoint with no probe set at all measures nothing; among the unrelated calibration endpoints it would pin
    # tau the same way an excluded target would
    for d, what in ((cal, "calibration"), (tst, "test")):
        for e in [e for e, h in d.items() if not h]:
            print(f"{method}: {what} endpoint {e} has no probe records for any ancestor; dropped", flush=True)
            del d[e]
    calibration = [e for e in calibration if e in cal]
    test = [e for e in test if e in tst]
    covered = sorted({a for h in list(cal.values()) + list(tst.values()) for a in h})
    uncovered = [a for a in ancestors if a not in covered]
    if uncovered:
        n_lost = sum(1 for e in test if truth.get(e) in uncovered)
        print(f"{method}: no probe set for {uncovered} -- {n_lost} of {sum(1 for e in test if truth.get(e))} kin "
              f"test endpoints descend from them and cannot be attributed; see accuracy_attributable", flush=True)
    unrelated = [max(hit_rates(h).values()) for e, h in cal.items() if truth.get(e) is None]
    tau = calibrate(unrelated)
    res = dict(method=method, eps=eps, ancestors=ancestors, tau=tau, calibration=calibration, test=test,
               excluded_endpoints=excluded, n_unrelated_calibration=len(unrelated),
               covered_ancestors=covered, uncovered_ancestors=uncovered,
               by_k=[evaluate(tst, truth, tau, k, covered=set(covered)) for k in KS],
               hit_rates={e: hit_rates(h) for e, h in {**cal, **tst}.items()}, **records.stamp())
    p = os.path.join(config.out_dir("results", "raw"), f"attribution__{method}__e{eps}.json")
    json.dump(res, open(p, "w"), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "query", "report"])
    ap.add_argument("--ancestor")
    ap.add_argument("--ancestors", default="")
    ap.add_argument("--endpoint")
    ap.add_argument("--method", default="pgd")
    ap.add_argument("--known", default="")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--eps", type=int, default=4)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--calibration", default="")
    ap.add_argument("--test", default="")
    ap.add_argument("--truth")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    split = lambda s: [x for x in s.split(",") if x]
    if a.cmd == "make":
        make(a.ancestor, a.n, a.method, split(a.known), a.steps, a.eps, a.device)
    elif a.cmd == "query":
        query(a.endpoint, split(a.ancestors), a.method, a.eps, a.n, a.device)
    else:
        truth = json.load(open(a.truth))
        print(json.dumps(report(split(a.ancestors), split(a.calibration), split(a.test), truth, a.method, a.eps)["by_k"], indent=1))


if __name__ == "__main__":
    main()
