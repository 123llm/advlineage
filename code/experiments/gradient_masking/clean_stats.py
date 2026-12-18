import json, collections
R="/path/to/work/advlineage/code/"
sel=json.load(open(R+"data_index/selected/qwen3vl_4b_instruct__test.json"))
ids={i for v in sel["pools"].values() for i in v}
items=json.load(open("/path/to/work/gm_check/items_gm.json"))["item_ids"]
def rd(p):
    d={}
    for l in open(p):
        if l.strip():
            r=json.loads(l); d[r["item_id"]]=r
    return d
for t in ["qwen3vl_4b_instruct","qwen3vl_4b_instruct@B1","qwen3vl_4b_instruct@B2","qwen3vl_4b_instruct@B3"]:
    c=rd(R+"results/items/clean__%s.jsonl"%t)
    q=[c[i] for i in ids if i in c and "describe" not in i and c[i].get("correct") is not None]
    print(t, "clean correct on B selection:", sum(bool(r["correct"]) for r in q), "/", len(q))
    sub=[c[i] for i in items]
    print("   subset parsed answers:", collections.Counter(str(r["parsed"]) for r in sub).most_common(6))
print("datasets in subset:", collections.Counter(i.split("__")[0] for i in items))
