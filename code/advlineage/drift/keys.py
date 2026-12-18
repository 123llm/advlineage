"""Tensor-name canonicalisation and module groups.

Checkpoints of the same architecture saved by different transformers versions use different prefixes
("model.layers.0..." vs "model.language_model.layers.0...", "visual..." vs "model.visual..."). All drift
computations work on canonical names so that base and descendant tensors can be matched.
"""
from __future__ import annotations

import glob
import os
import re

from safetensors import safe_open

VISION_PAT = re.compile(r"(^|\.)(visual|vision_tower|vision_model)\.")
CONNECTOR_PAT = re.compile(r"(merger|multi_modal_projector|mm_projector|mlp1\.)")


def canonical(name: str) -> str:
    n = name.replace("model.visual.", "visual.")
    n = re.sub(r"^model\.(language_model\.)?", "", n)
    n = re.sub(r"^language_model\.(model\.)?", "", n)
    return n


def component(cname: str) -> str:
    """vision | connector | embed | head | llm | other (from a canonical name)."""
    if CONNECTOR_PAT.search(cname):
        return "connector"
    if VISION_PAT.search(cname):
        return "vision"
    if "embed_tokens" in cname:
        return "embed"
    if cname.startswith("lm_head") or ".lm_head" in cname:
        return "head"
    if re.search(r"(^|\.)layers\.\d+\.", cname) or cname in ("norm.weight", "norm.bias"):
        return "llm"
    return "other"


def layer_index(cname: str) -> int | None:
    m = re.search(r"(?:blocks|layers|layer)\.(\d+)\.", cname)
    return int(m.group(1)) if m else None


def sublayer(cname: str) -> str:
    if re.search(r"(self_attn|attn)\.", cname):
        return "attn"
    if re.search(r"mlp\.|linear_fc|fc[12]", cname):
        return "mlp"
    if "norm" in cname or re.search(r"ln_", cname):
        return "norm"
    return "other"


def group(cname: str, n_llm: int, n_vis: int, llm_bins: int = 7, vis_bins: int = 4) -> str:
    """Module group label used in drift profiles: V1..V4, C, E, L1..L7 (with .attn/.mlp/.norm), H, O."""
    comp = component(cname)
    if comp == "connector":
        return "C"
    if comp == "embed":
        return "E"
    if comp == "head":
        return "H"
    li = layer_index(cname)
    if comp == "vision":
        if li is None or n_vis <= 0:
            return "V0"                      # patch / position embeddings
        return f"V{min(vis_bins, li * vis_bins // n_vis + 1)}"
    if comp == "llm":
        if li is None or n_llm <= 0:
            return "L.final_norm"
        return f"L{min(llm_bins, li * llm_bins // n_llm + 1)}.{sublayer(cname)}"
    return "O"


def coarse(group_label: str) -> str:
    """Collapse a group label to vision / connector / embed / llm / head / other."""
    c = group_label[0]
    return {"V": "vision", "C": "connector", "E": "embed", "L": "llm", "H": "head"}.get(c, "other")


def file_index(model_dir: str) -> dict[str, tuple[str, str]]:
    """canonical name -> (file path, original key) for every tensor in the model directory."""
    out = {}
    for f in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with safe_open(f, framework="pt") as h:
            for k in h.keys():
                out[canonical(k)] = (f, k)
    return out


def depth(index: dict) -> tuple[int, int]:
    """(number of LLM layers, number of vision blocks) from a file index."""
    n_llm = n_vis = 0
    for c in index:
        li = layer_index(c)
        if li is None:
            continue
        if component(c) == "llm":
            n_llm = max(n_llm, li + 1)
        elif component(c) == "vision":
            n_vis = max(n_vis, li + 1)
    return n_llm, n_vis
