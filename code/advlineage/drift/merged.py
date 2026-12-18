"""Merged copies of controlled descendants, for deployment variants of them (E8 re-quantization).

A controlled delta cannot be added to 4-bit or 8-bit weights, so a target such as
    qwen3vl_4b_instruct@C3#nf4_llm
is built by merging C3 into the bf16 weights once, saving the result as a full checkpoint under ckpt/merged/, and
loading that checkpoint with the variant's quantisation. Non-weight files (tokenizer, processor, chat template) are
copied from the base model.
"""
from __future__ import annotations

import os
import shutil

from .. import config
from ..eval import records

WEIGHT_FILES = (".safetensors", ".bin", ".index.json")
WRITTEN = {"config.json", "generation_config.json"}


def merged_dir(base_key: str, spec: str) -> str:
    return os.path.join(config.ROOT, "ckpt", "merged", base_key, records.safe(spec))


def ensure(base_key: str, spec: str, device: str = "cuda") -> str:
    d = merged_dir(base_key, spec)
    if os.path.isfile(os.path.join(d, "DONE")):
        return d
    import torch
    from ..models import vlm, zoo
    m = vlm.load(f"{base_key}@{spec}", device)            # bf16 base with the controlled delta merged in
    os.makedirs(d, exist_ok=True)
    m.model.save_pretrained(d, safe_serialization=True)
    src = zoo.spec(base_key).path
    for fn in os.listdir(src):
        p = os.path.join(src, fn)
        if os.path.isfile(p) and not fn.endswith(WEIGHT_FILES) and fn not in WRITTEN:
            shutil.copy2(p, os.path.join(d, fn))
    with open(os.path.join(d, "DONE"), "w") as f:
        f.write(f"{base_key}@{spec}\n")
    del m
    torch.cuda.empty_cache()
    return d
