"""Image grid, uint8 <-> tensor conversion and lossless PNG I/O.

All adversarial images live on the uint8 grid of the unified canvas (default 448x448). Files are PNG
(lossless): what is saved is bit-identical to what the victim's processor reads back.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

GRID = 448  # 448 = 28*16 = 32*14: common multiple of the Qwen2.5-VL (28) and Qwen3-VL (32) patch grids


def to_canvas(img: Image.Image, size: int = GRID) -> Image.Image:
    """Aspect-preserving resize so that the longer side equals `size`, centred on a black size x size canvas."""
    img = img.convert("RGB")
    w, h = img.size
    s = size / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    if (nw, nh) != (w, h):
        img = img.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(img, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def save_png(arr: np.ndarray, path: str) -> None:
    """arr: uint8 (H, W, 3)."""
    assert arr.dtype == np.uint8 and arr.ndim == 3 and arr.shape[2] == 3, (arr.dtype, arr.shape)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG", optimize=False)


def load_png(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8)


def linf(a: np.ndarray, b: np.ndarray) -> int:
    """L-infinity distance in grey levels between two uint8 images."""
    return int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max())


def uniform_noise(clean: np.ndarray, eps_levels: int, seed: int) -> np.ndarray:
    """Noise control: independent uniform integer noise in [-eps, eps] per pixel and channel, clipped to [0, 255]."""
    rng = np.random.default_rng(seed)
    n = rng.integers(-eps_levels, eps_levels + 1, size=clean.shape, dtype=np.int16)
    return np.clip(clean.astype(np.int16) + n, 0, 255).astype(np.uint8)
