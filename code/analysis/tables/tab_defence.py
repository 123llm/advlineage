"""Defence table (revision 4) and figures/data/rev4.json.

Inputs
  results/gm_check/gm_check_summary.csv   PGD white-box check on B, B2, B3 (third revision)
  results/rev4/rev4_summary*.json         cluster summary: APGD white-box, FARE (B4) clean + blind inheritance
Outputs
  tables/tab_defence.tex, figures/data/rev4.json (read by breaking_cost.py and ladder_inheritance.py)
Cells whose run has not finished are printed as \\pend{--}.
"""
import csv
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GM = os.path.join(ROOT, "results", "gm_check", "gm_check_summary.csv")
SUMS = sorted(glob.glob(os.path.join(ROOT, "results", "rev4", "rev4_summary*.json")), key=os.path.getmtime)
OUT = os.path.join(HERE, "tab_defence.tex")
JS = os.path.join(ROOT, "figures", "data", "rev4.json")

# rows that do not change in this revision (clean points given up, inheritance of reference files)
FIXED = {"Reference": (0.0, None), "B1": (17.4, 87.7), "B2": (37.6, 2.7), "B3": (39.6, 2.1)}
PEND = r"\pend{--}"


def load_summary():
    """Merge summaries in time order, so a later file overrides an earlier one key by key."""
    out = {"white": {}, "b4": {}, "loss": {}}
    for p in SUMS:
        d = json.load(open(p))
        for tag, sets in d.get("white", {}).items():
            out["white"].setdefault(tag, {}).update(sets)
        if d.get("b4", {}).get("clean", {}).get("n"):
            out["b4"] = d["b4"]
        out["loss"].update(d.get("loss", {}))
    return out


def pgd():
    res = {}
    for r in csv.DictReader(open(GM)):
        if r["source"] != "this check" and not r["source"].startswith("project MAIN"):
            continue
        res[(r["model"], int(r["eps_255"]), int(r["steps"]))] = 100 * int(r["event"]) / int(r["n"])
    return res


def main():
    S = load_summary()
    P = pgd()
    white = {"Reference": S["white"].get("B", {}), "B2": S["white"].get("B2", {}),
             "B3": S["white"].get("B3", {}), "B4 (FARE)": S["white"].get("B4", {})}

    def ap(tag, eps, T):
        c = white[tag].get(f"apgd_e{eps}_T{T}")
        return f"{100 * c['event'] / c['n']:.0f}" if c and c["n"] else PEND

    def pg(tag, eps, T):
        key = {"Reference": "B", "B4 (FARE)": "B4"}.get(tag, tag)
        if key == "B4":
            c = white[tag].get(f"pgd_e{eps}_T{T}")
            return f"{100 * c['event'] / c['n']:.0f}" if c and c["n"] else PEND
        v = P.get((key, eps, T))
        return f"{v:.0f}" if v is not None else "--"

    b4 = S["b4"]
    js = {"defence": {t: {"clean_drop_pp": FIXED[t][0]} for t in ("B2", "B3")}, "white": {}}
    if b4.get("clean", {}).get("n"):
        drop = 100 * (b4["clean"]["acc_B"] - b4["clean"]["acc_B4"])
        e4 = b4.get("blind_e4", {})
        fixed_b4 = (drop, 100 * e4["ir"] if e4.get("ir") is not None else None)
        js["defence"]["B4"] = {"clean_drop_pp": drop, "ir": e4.get("ir"), "blind_asr": e4.get("asr"),
                               "n_clean": b4["clean"]["n"]}
    else:
        fixed_b4 = None

    L = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}", r"\toprule",
         r"Variant & Clean given up & IR & \multicolumn{2}{c}{PGD} & \multicolumn{2}{c}{APGD} \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}", r" & (pp) & & 100 & 500 & 100 & 500 \\", r"\midrule"]
    for tag in ["Reference", "B1", "B2", "B3", "B4 (FARE)"]:
        if tag == "B4 (FARE)":
            cg, irv = (f"{fixed_b4[0]:.1f}", f"{fixed_b4[1]:.1f}" if fixed_b4[1] is not None else PEND) \
                if fixed_b4 else (PEND, PEND)
        else:
            cg = f"{FIXED[tag][0]:.1f}"
            irv = "--" if FIXED[tag][1] is None else f"{FIXED[tag][1]:.1f}"
        if tag == "B1":
            cells = ["--"] * 4
        else:
            cells = [pg(tag, 4, 100), pg(tag, 4, 500), ap(tag, 4, 100), ap(tag, 4, 500)]
            if tag == "Reference":
                cells[1], cells[3] = "--", "--"
        L.append(" & ".join([tag, cg, irv] + cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular*}", ""]
    open(OUT, "w", newline="\n").write("\n".join(L))
    print(open(OUT).read())

    # white-box best event rate at 4/255, 100 iterations (PGD or APGD), for breaking_cost.py
    for tag, key in [("B2", "B2"), ("B3", "B3"), ("B4 (FARE)", "B4")]:
        vals = [float(x) for x in (pg(tag, 4, 100), ap(tag, 4, 100)) if x not in ("--", PEND)]
        if vals:
            js["white"][key] = {"best_e4_T100": max(vals) / 100}   # fraction
    if js["white"]:
        json.dump(js, open(JS, "w"), indent=1)
        print("wrote", JS, json.dumps(js))


if __name__ == "__main__":
    main()
