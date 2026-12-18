"""target_kind(): E4's drift points and E8's defences must not enter the kinship-ladder tables (they carry
rung R2 like any controlled descendant, so grouping by rung alone would mix them with the real descendants),
and neither must a target excluded because its records measure nothing (zoo.EXCLUDED_TARGETS) or a cell of the
dev-split hyperparameter search, which the release carries as evidence and the paper does not report."""
import json

from advlineage.models import zoo

A = "qwen25vl_7b"
B = "qwen3vl_4b_instruct"
SIB = "qwen3vl_4b_thinking"


def test_released_models_variants_and_finetuned_descendants_are_ladder_members():
    for t in (B, f"{B}#fp16", f"{B}#nf4_llm", f"{B}@C1", f"{B}@C12", "gelab_zero_4b", "qwen3vl_8b_thinking",
              "llava15_7b"):
        assert zoo.target_kind(t) == "model", t


def test_e4_drift_directions_are_not_ladder_members():
    for spec in (f"interp:{SIB}:0.25", f"interp:{SIB}:3", f"randA:{SIB}:1", f"randB:{SIB}:2",
                 f"only-llm:{SIB}:1", f"only-vision:{SIB}:1", f"only-embhead:{SIB}:1"):
        t = f"{B}@{spec}"
        assert zoo.target_kind(t) == "drift", t
        assert zoo.rung(B, t) == "R2", t          # the rung itself does not separate them


def test_e8_defences_are_not_ladder_members():
    for t in (f"{B}@B1", f"{B}@B2", f"{B}@B3", f"{B}@C3#nf4_llm"):
        assert zoo.target_kind(t) == "defence", t


def test_ladder_rows_drop_drift_and_defence_targets():
    from advlineage.stats import tables

    def rec(target, rung, split="test"):
        return dict(source_model=B, victim_model=target, rung=rung, objective="O1", epsilon=4, dataset="all",
                    method="pgd", split=split)

    recs = [rec(f"{B}@C3", "R2"), rec(f"{B}@interp:{SIB}:1", "R2"), rec(f"{B}@B1", "R2"),
            rec("qwen3vl_8b_thinking", "R4"), rec(f"{B}@C7", "R2", split="dev")]
    kept = [r["victim_model"] for r in tables.ladder_rows(recs, B, "O1", 4)]
    # @C7 is an ordinary descendant and would sort straight after @C3: it is dropped for being a dev cell, which
    # the release carries as evidence for the frozen hyperparameters and the paper never reports
    assert kept == [f"{B}@C3", "qwen3vl_8b_thinking"], kept


def test_excluded_target_is_named_with_a_reason():
    assert zoo.excluded_reason("internvl25_8b")                 # source A's broken R6 target
    assert zoo.excluded_reason("internvl25_8b#int8_llm")        # a variant of the same weights goes with it
    assert zoo.excluded_reason("internvl25_8b@C1")
    for t in (A, B, f"{B}@C3", "internvl3_8b", "llava15_7b"):
        assert zoo.excluded_reason(t) is None, t


def test_tables_load_drops_summaries_on_an_excluded_target(tmp_path):
    from advlineage.stats import tables

    raw = tmp_path / "raw"
    raw.mkdir()
    for name, victim in (("E1__pgd__O1__e4__x.json", "llava15_7b"), ("E1__pgd__O1__e4__y.json", "internvl25_8b")):
        (raw / name).write_text(json.dumps(dict(source_model=A, victim_model=victim, rung="R6", objective="O1",
                                                epsilon=4, dataset="all", method="pgd")))
    assert [r["victim_model"] for r in tables.load(str(tmp_path))] == ["llava15_7b"]
