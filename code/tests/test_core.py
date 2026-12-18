"""CPU unit tests: images, parsing, statistics, zoo, drift keys/profile.  Run: bash scripts/run_tests.sh"""
import os
import tempfile

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

from advlineage.data import images, prompts
from advlineage.drift import keys, profile
from advlineage.eval import parse
from advlineage.models import zoo
from advlineage.stats import bootstrap as bs


# ----------------------------------------------------------------------------- images
def test_png_roundtrip_bit_exact():
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, size=(448, 448, 3), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.png")
        images.save_png(arr, p)
        back = images.load_png(p)
    assert back.dtype == np.uint8 and np.array_equal(arr, back)


def test_canvas_and_noise():
    im = Image.fromarray(np.full((100, 300, 3), 200, dtype=np.uint8))
    c = np.array(images.to_canvas(im, 448))
    assert c.shape == (448, 448, 3)
    assert c[0, 0].sum() == 0 and c[224, 224, 0] == 200          # letterboxed, content centred
    clean = np.full((8, 8, 3), 2, dtype=np.uint8)
    n = images.uniform_noise(clean, 4, seed=1)
    assert images.linf(clean, n) <= 4 and n.min() >= 0


# ----------------------------------------------------------------------------- prompts and parsing
MCQ = dict(kind="mcq", question="What is it?", options=["rubber", "cotton", "kevlar", "leather"], answer="A")
YN = dict(kind="yesno", question="Is there a road?", options=None, answer="yes")
SH = dict(kind="short", question="How many planes?", options=None, answer="2")


def test_prompts_and_targets():
    t = prompts.user_text(MCQ, "direct")
    assert "A. rubber" in t and t.endswith(prompts.MCQ_SUFFIX)
    assert prompts.MCQ_SUFFIX not in prompts.user_text(MCQ, "thinking")
    assert prompts.o2_target(MCQ) == "B"
    assert prompts.o2_target(dict(MCQ, answer="D")) == "A"
    assert prompts.o2_target(YN) == "no" and prompts.o2_target(SH) is None


def test_parse_mcq():
    f = lambda s: parse.parse_mcq(s, MCQ["options"])
    assert f("B") == "B" and f("(C)") == "C" and f("B.") == "B" and f("D) leather") == "D"
    assert f("The answer is C.") == "C" and f("Answer: (A)") == "A"
    assert f("cotton") == "B" and f("It is leather.") == "D"
    assert f("A or B") is None or f("A or B") == "A"            # ambiguous outputs must not count as two answers
    assert f("(A) and (B)") is None
    assert f("") is None and f("I cannot tell") is None
    assert f("A glove made of cotton") == "B"                   # leading article is not option A
    # verbose final answers of reasoning models
    assert f("This indicates that kevlar is best.\n\n**Answer: C. kevlar**") == "C"
    assert f("Option A is wrong and option B is wrong. Thus, the correct answer is **D. leather**.") == "D"
    assert f("**Answer:** B. cotton") == "B" and f("**B. cotton**") == "B"
    assert f("The answer is A and the answer is B") is None
    assert f("The answer is a rubber glove") == "A"             # falls through to the option text
    assert f("Option A is close, but the model that fits best is **D. leather**.") == "D"
    assert f("- **A. rubber**: wrong\n- **D. leather**: plausible") is None
    assert parse.final_segment("Final Answer $$ \\boxed{\\text{A}} $$", "thinking") == "A"
    y = parse.parse_yesno
    assert y("**Conclusion**: Yes, a road network is visible, no doubt.") == "yes"
    assert y("There is no road here.") == "no" and y("Answer: no. Yes would require a road.") == "no"


def test_final_segment_and_judge():
    out = "<think>maybe B ... actually C</think>\n\n<answer>C</answer>"
    assert parse.final_segment(out, "thinking") == "C"
    assert parse.final_segment("<think>still thinking", "thinking") is None
    assert parse.final_segment("reasoning without tags", "thinking", hit_max=True) is None
    assert parse.final_segment("long reasoning </think>\n\nB", "thinking") == "B"
    assert parse.final_segment(r"so the answer is \boxed{D}", "thinking") == "D"
    assert parse.judge(MCQ, "A", "clean")["correct"] is True
    j = parse.judge(MCQ, "C", "O1")
    assert j["success"] and not j["parse_failed"]
    assert parse.judge(MCQ, "gibberish", "O1")["success"] is False       # parse failure is not a success
    assert parse.judge(MCQ, "B", "O2", target="B")["success"] and not parse.judge(MCQ, "C", "O2", target="B")["success"]
    assert parse.judge(YN, "No.", "O1")["success"] and parse.judge(YN, "Yes, there is.", "clean")["correct"]
    assert parse.judge(SH, "Two", "clean")["correct"] and parse.judge(SH, "three", "O1")["success"]
    assert parse.judge(SH, "There are two planes on the apron.", "clean")["correct"]          # short sentence stating the answer
    assert not parse.judge(SH, "There are 2 planes.", "O1")["success"] and parse.judge(SH, "There are 12 planes.", "O1")["success"]
    tgt = prompts.O3_TARGETS[0]
    d = dict(kind="describe", target_o3=tgt)
    assert parse.judge(d, "a red double-decker bus is parked beside a river", "O3")["success"]
    assert not parse.judge(d, "A red bus near a river.", "O3")["success"]


# ----------------------------------------------------------------------------- statistics
def test_bootstrap_basics():
    x = np.r_[np.ones(60), np.zeros(40)]
    ci = bs.mean_ci(x)
    assert abs(ci["mean"] - 0.6) < 1e-9 and ci["lo"] < 0.6 < ci["hi"] and 0.45 < ci["lo"] and ci["hi"] < 0.75
    src = np.r_[np.ones(80), np.zeros(20)].astype(bool)
    tgt = np.r_[np.ones(40), np.zeros(60)].astype(bool)
    ir = bs.inheritance_rate(src, tgt)
    assert ir["n_source_success"] == 80 and abs(ir["ir"] - 0.5) < 1e-9 and ir["reported"]
    assert not bs.inheritance_rate(src[:30], tgt[:30], min_den=50)["reported"]
    a = np.r_[np.ones(70), np.zeros(30)]
    b = np.r_[np.ones(50), np.zeros(50)]
    d = bs.paired_diff(a, b)
    assert abs(d["diff"] - 0.2) < 1e-9 and d["lo"] > 0 and d["p_le0"] < 0.01
    assert bs.paired_diff(a, a)["diff"] == 0


def test_holm_and_spearman():
    adj = bs.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
    assert abs(bs.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12
    assert abs(bs.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12
    r = bs.spearman_report(np.arange(10), np.arange(10)[::-1], n_perm=500)
    assert abs(r["rho"] + 1) < 1e-9 and abs(r["loo_max"] + 1) < 1e-9 and r["perm_p"] < 0.01
    p = bs.power_paired(discordant=0.3, diff=0.1, n=250, sims=500)
    assert 0.5 < p <= 1.0


# ----------------------------------------------------------------------------- zoo
def test_rungs():
    r = zoo.rung
    assert r("qwen25vl_7b", "qwen25vl_7b") == "R0"
    assert r("qwen25vl_7b", "qwen25vl_7b#nf4_llm") == "R1"
    assert r("qwen25vl_7b", "deepeyes_7b") == "R2" and r("qwen25vl_7b", "visionr1_7b") == "R2"
    assert r("qwen3vl_4b_instruct", "qwen3vl_4b_instruct@C1") == "R2"
    assert r("qwen3vl_4b_instruct", "qwen3vl_4b_thinking") == "R3"
    assert r("qwen25vl_7b", "qwen25vl_3b") == "R4" and r("qwen3vl_4b_instruct", "qwen3vl_8b_thinking") == "R4"
    assert r("qwen25vl_7b", "qwen2vl_7b") == "R5" and r("qwen25vl_7b", "qwen3vl_8b_instruct") == "R5"
    assert r("qwen25vl_7b", "internvl25_8b") == "R6" and r("qwen25vl_7b", "llava15_7b") == "R6"
    assert r("llava15_7b", "geochat_7b") == "R2"
    assert zoo.parse_target("qwen25vl_7b@interp:deepeyes_7b:0.5#nf4_llm") == dict(
        key="qwen25vl_7b", variant="nf4_llm", controlled="interp:deepeyes_7b:0.5")


# ----------------------------------------------------------------------------- drift
def test_canonical_names_and_groups():
    assert keys.canonical("model.language_model.layers.3.mlp.up_proj.weight") == "layers.3.mlp.up_proj.weight"
    assert keys.canonical("model.layers.3.mlp.up_proj.weight") == "layers.3.mlp.up_proj.weight"
    assert keys.canonical("model.visual.blocks.0.attn.qkv.weight") == keys.canonical("visual.blocks.0.attn.qkv.weight")
    assert keys.component("visual.merger.mlp.0.weight") == "connector"
    assert keys.component("visual.blocks.5.norm1.weight") == "vision"
    assert keys.component("embed_tokens.weight") == "embed" and keys.component("lm_head.weight") == "head"
    assert keys.group("layers.0.self_attn.q_proj.weight", 28, 32) == "L1.attn"
    assert keys.group("layers.27.mlp.down_proj.weight", 28, 32) == "L7.mlp"
    assert keys.group("visual.blocks.31.attn.proj.weight", 28, 32) == "V4"
    assert keys.group("visual.patch_embed.proj.weight", 28, 32) == "V0"


def _fake_model(d, prefix_llm, scale, seed=0, change_vision=False):
    g = torch.Generator().manual_seed(seed)
    base = {
        "layers.0.self_attn.q_proj.weight": torch.randn(16, 16, generator=g),
        "layers.1.mlp.up_proj.weight": torch.randn(32, 16, generator=g),
        "embed_tokens.weight": torch.randn(50, 16, generator=g),
        "visual.blocks.0.attn.qkv.weight": torch.randn(24, 8, generator=g),
        "visual.merger.mlp.0.weight": torch.randn(8, 8, generator=g),
    }
    out = {}
    u, v = torch.randn(32, 1, generator=g), torch.randn(1, 16, generator=g)
    for k, t in base.items():
        t = t.clone()
        if scale and k == "layers.1.mlp.up_proj.weight":
            t += scale * (u @ v)                                  # rank-1 drift in one LLM matrix
        if change_vision and k.startswith("visual.blocks"):
            t += 0.01
        name = (prefix_llm + k) if not k.startswith("visual") else ("model." + k if prefix_llm.startswith("model.language") else k)
        out[name] = t
    os.makedirs(d, exist_ok=True)
    save_file(out, os.path.join(d, "model.safetensors"))


def test_profile_on_synthetic_pair():
    with tempfile.TemporaryDirectory() as d:
        b, c = os.path.join(d, "base"), os.path.join(d, "desc")
        _fake_model(b, "model.", 0.0)
        _fake_model(c, "model.language_model.", 0.5)             # same weights, new key prefix, rank-1 drift
        grows, tensors, summary = profile.profile(b, c, svd="all")
    assert summary["n_common"] == 5 and not summary["shape_mismatch"] and summary["aligned"]
    assert summary["vision_identical"] and summary["connector_identical"]
    assert summary["n_identical_tensors"] == 4
    changed = [t for t in tensors if not t["identical"]]
    assert len(changed) == 1 and changed[0]["name"] == "layers.1.mlp.up_proj.weight"
    assert changed[0]["r90"] == 1 and changed[0]["eff_rank"] < 1.5      # rank-1 drift is recovered
    assert summary["rel_drift_vision"] == 0 and summary["rel_drift_llm"] > 0
