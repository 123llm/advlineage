"""Record pipeline on synthetic data (CPU): select -> summarize -> release -> tables; drift sensitivity; JS divergence."""
import json
import os
import shutil
import tempfile

import numpy as np
import torch

from advlineage import config
from advlineage.attacks import objectives
from advlineage.data import datasets
from advlineage.drift import functional, sensitivity
from advlineage.eval import records
from advlineage.models import adapters
from advlineage.run import select, summarize
from advlineage.stats import release, tables

S, T = "qwen25vl_7b", "deepeyes_7b"


def _write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_select_summarize_release_tables():
    old = config.ROOT
    tmp = tempfile.mkdtemp()
    try:
        shutil.copytree(os.path.join(old, "configs"), os.path.join(tmp, "configs"))
        config.ROOT = tmp
        items = [dict(item_id=f"mme_realworld_lite__{i:010x}", dataset="mme_realworld_lite", pool="general", kind="mcq",
                      split="test", order=i, image_key=str(i), image_ref={}, question="q", options=["a", "b", "c", "d"],
                      answer="A", meta={}, target_o2="B", target_o3=None) for i in range(12)]
        for name in datasets.READERS:
            _write(os.path.join(tmp, "data_index", f"{name}.jsonl"), items if name == "mme_realworld_lite" else [])
        ids = [it["item_id"] for it in items]
        clean = lambda ok: [dict(item_id=i, output="A" if k in ok else "C", correct=k in ok, parse_failed=False, success=None) for k, i in enumerate(ids)]
        _write(records.clean_path(S), clean(set(range(10))))                 # source answers items 0-9 correctly
        _write(records.clean_path(T), clean(set(range(8))))                  # target answers items 0-7 correctly
        sel = select.select(S, "test", dict(general=10, rs=0, caption=0))
        assert sel["pools"]["general"] == ids[:10]
        json.dump(sel, open(select.selected_path(S, "test"), "w"))
        rec = lambda succ: [dict(item_id=i, output="x", parsed="C" if k in succ else "A", parse_failed=False,
                                 success=k in succ, correct=k not in succ) for k, i in enumerate(ids[:10])]
        _write(records.items_path("E1", "pgd", S, "O1", 4, S), rec({0, 1, 2, 3, 4, 5, 6, 7}))       # source: 8 of 10
        _write(records.items_path("E1", "pgd", S, "O1", 4, T), rec({0, 1, 2, 3, 9}))                 # target
        _write(records.items_path("E1", "noise", S, "O1", 4, T), rec({0}))
        adv = records.adv_dir("E1", "pgd", S, "O1", 4)
        json.dump(dict(config_hash="abc", attack=dict(seed=1)), open(os.path.join(adv, "run.json"), "w"))
        out = summarize.summarize("E1", "pgd", S, "O1", 4, T, "test")
        r = [x for x in out if x["dataset"] == "all"][0]
        assert r["rung"] == "R2" and r["num_samples"] == 10 and r["num_valid"] == 8        # valid for the target: 0-7
        m = r["metrics"]
        assert abs(m["asr"]["mean"] - 4 / 8) < 1e-9                                         # successes 0-3 among 0-7
        assert m["ir"]["n_source_success"] == 8 and abs(m["ir"]["ir"] - 4 / 8) < 1e-9
        assert abs(m["net_asr"]["diff"] - (4 / 8 - 1 / 8)) < 1e-9
        assert not m["ir"]["reported"]                                                      # denominator below 50
        assert sorted(summarize.scan()) == sorted([("E1", "pgd", S, "O1", 4, S), ("E1", "pgd", S, "O1", 4, T)])
        own = [x for x in summarize.summarize("E1", "pgd", S, "O1", 4, S, "test") if x["dataset"] == "all"][0]
        assert own["rung"] == "R0" and abs(own["metrics"]["asr"]["mean"] - 0.8) < 1e-9 and abs(own["metrics"]["ir"]["ir"] - 1.0) < 1e-9
        # A cell with records, but none for a selected item, writes no summary: the metrics would all be nan and
        # release.make() copies whatever file it finds. ids[10] is in the index but outside the selection.
        T2 = "qwen2vl_7b"
        _write(records.clean_path(T2), clean(set(range(8))))
        _write(records.items_path("E1", "pgd", S, "O1", 4, T2),
               [dict(item_id=ids[10], output="x", parsed="C", parse_failed=False, success=True, correct=False)])
        assert summarize.summarize("E1", "pgd", S, "O1", 4, T2, "test") == []
        assert not os.path.exists(records.summary_path("E1", "pgd", T2, "all", "test", S, "O1", 4))
        dest = os.path.join(tmp, "release")
        root = release.make("r1", dest)
        assert release.verify(root) == [] and os.path.isfile(os.path.join(root, "hard_kin.json"))
        man = json.load(open(os.path.join(root, "MANIFEST.json")))
        assert man["n_summaries"] >= 3
        tables.main(root, os.path.join(tmp, "tables"))
        tex = open(os.path.join(tmp, "tables", f"tab3_ladder__{S}.tex")).read()
        assert r"\begin{tabular*}{\textwidth}" in tex and r"\resizebox" not in tex and "DeepEyes-7B" in tex   # the ladder prints release names, not zoo keys
        try:
            release.make("r1", dest)
            raise AssertionError("a release must not be overwritten")
        except SystemExit:
            pass
    finally:
        config.ROOT = old
        shutil.rmtree(tmp, ignore_errors=True)


def test_js_divergence():
    lp = np.log(np.array([[0.5, 0.5, 0.0 + 1e-30], [0.9, 0.05, 0.05]]))
    assert np.allclose(functional.js_divergence(lp, lp), 0, atol=1e-12)
    a = np.log(np.array([[1.0 - 2e-30, 1e-30, 1e-30]]))
    b = np.log(np.array([[1e-30, 1.0 - 2e-30, 1e-30]]))
    assert abs(float(functional.js_divergence(a, b)[0]) - np.log(2)) < 1e-6          # disjoint supports: ln 2


def test_directional_derivative_matches_finite_difference():
    from test_attacks_toy import ITEM, ToyWB
    wb = ToyWB()
    host = adapters.AdapterHost(wb.model)
    names = adapters.select_names(host, components=("llm",))
    delta = host.new_lora(names, rank=2, device="cpu", init_b_zero=False, seed=11)
    gmap = {n: ("L1" if n.startswith("layers.0") else "L2") for n in names}
    obj = objectives.build("O2", wb, ITEM)
    x = torch.rand(3, 32, 32)
    d = sensitivity.directional(wb, host, delta, gmap, obj, x)
    assert host.active is None and host.group_scale is None
    h = 1e-3

    def margin_at(scale):
        host.set(delta, scale)
        try:
            return float(obj.compute(x)[1])
        finally:
            host.set(None)
    fd = (margin_at(h) - margin_at(-h)) / (2 * h)
    assert abs(sum(d["dmargin"].values()) - fd) < 5e-3 * max(1.0, abs(fd))
    assert set(d["dmargin"]) == {"L1", "L2"} and abs(d["margin"] - margin_at(0.0)) < 1e-6
    agg = sensitivity.aggregate([dict(margin=2.0, dloss={"L1": -1.0}, dmargin={"L1": -1.0}),
                                 dict(margin=1.0, dloss={"L1": 3.0}, dmargin={"L1": -3.0}),
                                 dict(margin=-1.0, dloss={"L1": 1.0}, dmargin={"L1": 1.0})])
    assert agg["n"] == 2 and abs(agg["S"] - (0.5 + 3.0) / 2) < 1e-9 and abs(agg["ir1_hat"] - 0.5) < 1e-9
    host.detach()
