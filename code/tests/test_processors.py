"""Processor checks on CPU (processor configs only, no model weights):
- at the 448x448 canvas the official Qwen-family processors do not resize;
- the differentiable pipeline reproduces the official pixel_values;
- gradients reach the input image.
Skipped for models whose directory is missing on this machine."""
import os

import numpy as np
import torch
from PIL import Image

from advlineage import config
from advlineage.models.preprocess import QwenVisionSpec, qwen_preprocess

QWEN_KEYS = ["qwen25vl_7b", "deepeyes_7b", "minio3_7b", "visionr1_7b", "vlaa_thinker_7b", "pixelreasoner_7b",
             "qwen2vl_7b", "qwen3vl_4b_instruct", "qwen3vl_4b_thinking", "qwen3vl_8b_thinking"]


def _image(size, seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(size, size, 3), dtype=np.uint8)


def _check(key, size):
    from transformers import AutoProcessor
    path = config.paths()["models"].get(key)
    if not path or not os.path.isdir(path):
        return None
    ip = AutoProcessor.from_pretrained(path).image_processor
    spec = QwenVisionSpec.from_hf_processor(ip)
    arr = _image(size)
    ref = ip(images=[Image.fromarray(arr)], return_tensors="pt")
    x01 = (torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0).requires_grad_(True)
    pv, grid = qwen_preprocess(x01, spec)
    assert torch.equal(grid, ref["image_grid_thw"]), (key, grid, ref["image_grid_thw"])
    err = float((pv.detach() - ref["pixel_values"].float()).abs().max())
    assert err < 1e-4, (key, size, err)
    pv.sum().backward()
    assert x01.grad is not None and float(x01.grad.abs().sum()) > 0
    return spec, tuple(int(v) for v in grid[0]), err


def test_no_resize_at_448_and_exact_values():
    seen = 0
    for key in QWEN_KEYS:
        out = _check(key, 448)
        if out is None:
            continue
        spec, grid, err = out
        seen += 1
        assert not spec.needs_resize(448, 448), (key, spec)
        assert grid == (1, 448 // spec.patch_size, 448 // spec.patch_size), (key, grid)
        print(f"{key}: factor={spec.factor} min={spec.min_pixels} max={spec.max_pixels} grid={grid} max_err={err:.2e}")
    if seen == 0:
        import pytest
        pytest.skip("no Qwen model directory in configs/paths.yaml")
    assert seen >= 2


def test_896_and_resize_branch():
    for key in ("qwen25vl_7b", "qwen3vl_4b_instruct"):
        out = _check(key, 896)
        if out is not None:
            assert not out[0].needs_resize(896, 896)
        out = _check(key, 300)             # 300 is not a multiple of 28 or 32: exercises the resize surrogate
        if out is not None:
            assert out[0].needs_resize(300, 300)
