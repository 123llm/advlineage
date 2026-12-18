"""Differentiable image pipeline for the Qwen2-VL / Qwen2.5-VL / Qwen3-VL processors.

Forward exact, backward proxy: the forward value equals what the official processor produces for the uint8
image that would be saved to disk; gradients flow through a float surrogate (straight-through rounding).

Source: re-implemented after the author's LVLM2 project (code/tpa/processors/qwen_diff.py), which copies
`smart_resize` from transformers.models.qwen2_vl.image_processing_qwen2_vl (transformers 5.14.1). Only the
part needed here is kept (no crop/zoom operators). With the 448x448 canvas no resize happens for patch grids
of 28 and 32; the resize branch exists for other sizes and is checked by tests/test_processors.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torchvision.transforms.v2.functional as tvF
from torchvision.transforms import InterpolationMode


def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    if max(height, width) / min(height, width) > 200:
        raise ValueError("absolute aspect ratio must be smaller than 200")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def ste_round_uint8(x255: torch.Tensor) -> torch.Tensor:
    """Round to the uint8 grid in the forward pass, identity gradient in the backward pass."""
    q = x255.clamp(0, 255).round()
    return x255 + (q - x255).detach()


def to_uint8(x01: torch.Tensor) -> torch.Tensor:
    return (x01.detach() * 255.0).round().clamp(0, 255).to(torch.uint8)


@dataclass
class QwenVisionSpec:
    patch_size: int = 14
    merge_size: int = 2
    temporal_patch_size: int = 2
    min_pixels: int = 56 * 56
    max_pixels: int = 14 * 14 * 4 * 1280
    image_mean: tuple = (0.48145466, 0.4578275, 0.40821073)
    image_std: tuple = (0.26862954, 0.26130258, 0.27577711)
    interpolation: InterpolationMode = InterpolationMode.BICUBIC

    @classmethod
    def from_hf_processor(cls, image_processor):
        size = getattr(image_processor, "size", None) or {}
        get = (lambda k: size.get(k)) if isinstance(size, dict) else (lambda k: getattr(size, k, None))
        return cls(
            patch_size=image_processor.patch_size,
            merge_size=image_processor.merge_size,
            temporal_patch_size=image_processor.temporal_patch_size,
            min_pixels=get("shortest_edge") or getattr(image_processor, "min_pixels", None) or cls.min_pixels,
            max_pixels=get("longest_edge") or getattr(image_processor, "max_pixels", None) or cls.max_pixels,
            image_mean=tuple(image_processor.image_mean),
            image_std=tuple(image_processor.image_std),
        )

    @property
    def factor(self) -> int:
        return self.patch_size * self.merge_size

    def resized_hw(self, h: int, w: int) -> tuple[int, int]:
        return smart_resize(h, w, self.factor, self.min_pixels, self.max_pixels)

    def needs_resize(self, h: int, w: int) -> bool:
        return self.resized_hw(h, w) != (h, w)


def _resize_like_hf(x01: torch.Tensor, out_hw, interpolation) -> torch.Tensor:
    """Float surrogate of the HF torchvision-backend resize; forward value = exact uint8 CPU result. Returns [0, 255]."""
    y = tvF.resize((x01 * 255.0).unsqueeze(0), list(out_hw), interpolation=interpolation, antialias=True).squeeze(0)
    exact = tvF.resize(to_uint8(x01).cpu().unsqueeze(0), list(out_hw), interpolation=interpolation,
                       antialias=True).squeeze(0).to(device=y.device, dtype=y.dtype)
    return y + (exact - y).detach()


def qwen_preprocess(x01: torch.Tensor, spec: QwenVisionSpec) -> tuple[torch.Tensor, torch.Tensor]:
    """x01: float (3, H, W) in [0, 1], may require grad.
    Returns (pixel_values [grid_h * grid_w, 3 * T * P * P], image_grid_thw [1, 3])."""
    _, h, w = x01.shape
    rh, rw = spec.resized_hw(h, w)
    img = _resize_like_hf(x01, (rh, rw), spec.interpolation) if (rh, rw) != (h, w) else ste_round_uint8(x01 * 255.0)
    img = img / 255.0
    mean = torch.tensor(spec.image_mean, device=img.device, dtype=img.dtype).view(3, 1, 1)
    std = torch.tensor(spec.image_std, device=img.device, dtype=img.dtype).view(3, 1, 1)
    img = (img - mean) / std
    p, m, t = spec.patch_size, spec.merge_size, spec.temporal_patch_size
    gh, gw = rh // p, rw // p
    patches = img.unsqueeze(0).reshape(1, 3, gh // m, m, p, gw // m, m, p)
    patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7)
    flat = patches.unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, t, -1, -1).reshape(1, gh * gw, 3 * t * p * p)
    grid = torch.tensor([[1, gh, gw]], dtype=torch.long, device=x01.device)
    return flat.squeeze(0), grid
