"""Gradient-masking check (referee request on Table 7b): draw the fixed item subset.

Eligible = items with a record in the original E8 informed cell (MAIN dpa_k-B2 / dpa_k-B3, O1, eps 4) whose
clean answer is correct for that target (summarize.py validity).  The subset is drawn once from the items eligible
for BOTH B2 and B3, so the two defences (and the undefended reference B, where its clean answer is also correct)
are attacked on the same item ids.  Read-only on the project tree.
"""
import json
import random
import sys

R = "/path/to/work/advlineage/code/results/items/"
SEED = 20261110
OUT = sys.argv[1]


def rd(p):
    d = {}
    for l in open(p, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            d[r["item_id"]] = r
    return d


elig, orig = {}, {}
for D in ("B2", "B3"):
    t = rd(R + f"MAIN__dpa_k-{D}__qwen3vl_4b_instruct__O1_e4__qwen3vl_4b_instruct@{D}.jsonl")
    c = rd(R + f"clean__qwen3vl_4b_instruct@{D}.jsonl")
    elig[D] = sorted(i for i in t if c.get(i, {}).get("correct"))
    orig[D] = t
both = sorted(set(elig["B2"]) & set(elig["B3"]))
ids = sorted(random.Random(SEED).sample(both, 100))
cB = rd(R + "clean__qwen3vl_4b_instruct.jsonl")
validB = [i for i in ids if cB.get(i, {}).get("correct")]
summary = dict(seed=SEED, n_eligible=dict(B2=len(elig["B2"]), B3=len(elig["B3"]), both=len(both)),
               item_ids=ids, valid_for_B=validB,
               note="drawn with random.Random(seed).sample(sorted(eligible_B2 & eligible_B3), 100), then sorted")
for D in ("B2", "B3"):
    s = [orig[D][i] for i in ids]
    summary[f"orig_dpa_k_{D}_on_subset"] = dict(n=len(s), event=sum(r["success"] for r in s),
                                                 unparseable=sum(r["parse_failed"] for r in s),
                                                 correct=sum(bool(r["correct"]) for r in s))
    full = [orig[D][i] for i in elig[D]]
    summary[f"orig_dpa_k_{D}_full_cell"] = dict(n=len(full), event=sum(r["success"] for r in full))
for tag, eps in (("B", 4), ("B", 8)):
    t = rd(R + f"MAIN__pgd__qwen3vl_4b_instruct__O1_e{eps}__qwen3vl_4b_instruct.jsonl")
    s = [t[i] for i in validB if i in t]
    summary[f"orig_pgd_B_e{eps}_on_subset"] = dict(n=len(s), event=sum(r["success"] for r in s),
                                                   unparseable=sum(r["parse_failed"] for r in s),
                                                   correct=sum(bool(r["correct"]) for r in s))
for D in ("B2", "B3"):          # transfer from the undefended source (Table 7b 'uninformed' context)
    t = rd(R + f"MAIN__pgd__qwen3vl_4b_instruct__O1_e4__qwen3vl_4b_instruct@{D}.jsonl")
    s = [t[i] for i in ids if i in t]
    summary[f"orig_pgd_transfer_B_to_{D}_e4_on_subset"] = dict(n=len(s), event=sum(r["success"] for r in s))
json.dump(summary, open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k not in ("item_ids", "valid_for_B")}, indent=1))
print("valid for B:", len(validB))
