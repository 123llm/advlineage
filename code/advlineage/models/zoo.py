"""Model zoo: specs from configs/models.yaml and the kinship rung of a (source, target) pair.

A target is addressed by a "target id":
    <key>                       the model as released, bf16
    <key>#<variant>             deployment variant (fp16, fp32, nf4_llm, nf4_all, int8_llm)
    <key>@<descendant-spec>     controlled descendant built from <key> (see drift/controlled.py), e.g.
                                qwen3vl_4b_instruct@C1, qwen25vl_7b@interp:deepeyes_7b:0.5
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .. import config

RUNGS = ("R0", "R1", "R2", "R3", "R4", "R5", "R6")


@dataclass
class ModelSpec:
    key: str
    family: str
    generation: str
    size: str
    lineage: str | None
    role: str
    post_training: str = "none"
    loader: str = "hf_chat"
    reasoning: bool = False
    grid: int | None = None
    local: bool = True
    extra: dict = field(default_factory=dict)

    @property
    def path(self) -> str:
        mp = config.paths()["models"]
        if self.key not in mp:
            raise KeyError(f"no path for model '{self.key}' on machine '{config.machine_name()}' (configs/paths*.yaml)")
        return mp[self.key]


def spec(key: str) -> ModelSpec:
    m = config.models_cfg()["models"][key]
    known = {"family", "generation", "size", "lineage", "role", "post_training", "loader", "reasoning", "grid", "local"}
    return ModelSpec(key=key, family=m["family"], generation=str(m["generation"]), size=str(m["size"]),
                     lineage=m.get("lineage"), role=m.get("role", "ancestor"), post_training=m.get("post_training", "none"),
                     loader=m.get("loader", "hf_chat"), reasoning=bool(m.get("reasoning", False)), grid=m.get("grid"),
                     local=m.get("local", True), extra={k: v for k, v in m.items() if k not in known})


def all_keys() -> list[str]:
    return list(config.models_cfg()["models"])


def parse_target(target_id: str) -> dict:
    """Split a target id into base key, deployment variant and controlled-descendant spec."""
    key, variant, ctrl = target_id, "bf16", None
    if "@" in key:
        key, ctrl = key.split("@", 1)
    if "#" in key:
        key, variant = key.split("#", 1)
    elif ctrl and "#" in ctrl:
        ctrl, variant = ctrl.split("#", 1)
    return dict(key=key, variant=variant, controlled=ctrl)


def variants() -> dict:
    return {v["name"]: v for v in config.models_cfg()["deployment_variants"]}


def rung(source_id: str, target_id: str) -> str:
    """Kinship rung of the target relative to the source (master prompt section 2.2)."""
    s, t = parse_target(source_id), parse_target(target_id)
    ss, ts = spec(s["key"]), spec(t["key"])
    if s["key"] == t["key"]:
        if t["controlled"] != s["controlled"]:
            return "R2"                                   # controlled descendant of the same weights
        return "R0" if t["variant"] == s["variant"] else "R1"
    if ss.lineage is not None and ss.lineage == ts.lineage:
        if ss.role == "sibling" and ts.role == "sibling":
            return "R3"
        return "R2"
    if ss.family == ts.family:
        return "R4" if ss.generation == ts.generation else "R5"
    return "R6"


def is_kin(source_id: str, target_id: str) -> bool:
    return rung(source_id, target_id) in ("R0", "R1", "R2", "R3")


# Targets excluded from every reported number, with the reason. A target is excluded only when its records cannot
# measure anything -- never because of what they show. Its records stay in the release as evidence, and the
# exclusion is on the base key, so a deployment variant or a controlled descendant of the same weights goes with it.
EXCLUDED_TARGETS = {
    "internvl25_8b": "its language tower is InternLM2, whose remote code is written against the tuple KV cache and "
                     "the custom 4D masks of transformers 4.3x and so returns noise under the frozen 5.14 stack: "
                     "of 700 clean answers 695 are empty and none is correct, so no item is valid for this target "
                     "(protocol section 3) and every cell on it is empty",
}


def excluded_reason(target_id: str) -> str | None:
    """Why this target is excluded from reported numbers, or None if it is reported."""
    return EXCLUDED_TARGETS.get(parse_target(target_id)["key"])


# controlled-descendant prefixes that are not released or fine-tuned models: the measured drift directions of E4
# (interpolation towards a sibling, the two equal-norm random controls, the per-module restrictions) and the
# defences of E8 (protocol section 7, drift/finetune.py DEFENSE).
DRIFT_SPECS = ("interp:", "randA:", "randB:", "only-llm:", "only-vision:", "only-embhead:")
DEFENCE_SPECS = ("B1", "B2", "B3")


def target_kind(target_id: str) -> str:
    """"model" (released weights, a deployment variant, or a controlled fine-tuned descendant C1-C12),
    "drift" (an E4 point on a drift direction) or "defence" (an E8 hardened model).

    All three get a kinship rung, and E4's points and E8's defences are rung R2 like any controlled descendant,
    so a table that groups by rung alone would list them beside the real descendants of the ladder (protocol
    section 2). They belong to their own experiments, so the ladder and method tables take "model" only.
    """
    t = parse_target(target_id)
    ctrl = t["controlled"]
    if ctrl is None:
        return "model"
    if ctrl.startswith(DRIFT_SPECS):
        return "drift"
    if ctrl in DEFENCE_SPECS:
        return "defence"
    if t["variant"] != "bf16":
        return "defence"            # a descendant loaded in another precision is E8's re-quantisation
    return "model"
