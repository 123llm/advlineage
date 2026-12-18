"""Model wrappers.

VLM            evaluation-only wrapper: official processor + free generation on a saved PNG.
QwenWhiteBox   adds the differentiable path for Qwen2-VL / Qwen2.5-VL / Qwen3-VL sources (teacher-forced
               logits with gradient w.r.t. the uint8-grid image).

Loading conventions (transformers 5.14, checked in the author's LVLM2 project):
- AutoModelForImageTextToText + AutoProcessor; `dtype=` keyword; attn_implementation="sdpa".
- bitsandbytes skip patterns use re.match semantics, hence the leading ".*".
- generation with use_cache=True (some descendants ship use_cache=false, ~50x slower).
Prompt profiles follow each model's official inference format, without tool calls (protocol section 3).
"""
from __future__ import annotations

import contextlib
import os

import torch
from PIL import Image

from .. import config
from ..data import prompts
from . import zoo
from .preprocess import QwenVisionSpec, qwen_preprocess, to_uint8

VLAA_SYSTEM = ("You are VL-Thinking🤔, a helpful assistant with excellent reasoning ability. A user asks you a question, "
               "and you should try to solve it. You should first think about the reasoning process in the mind and then "
               "provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> "
               "and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer "
               "here </answer>")          # UCSC-VLAA/VLAA-Thinking inference.py (as recorded in LVLM2 docs/smoke.md)
MINIO3_NO_TOOL_SYSTEM = ("You are a helpful assistant. Answer the user's question based on the image provided. Output "
                         "your thinking process within the <think> and </think> tags. Once the final answer is "
                         "confirmed, put it within <answer> and </answer>.")   # Mini-o3 system prompt, zoom sentences removed

# answer style: "direct" -> answer-format suffix appended; "thinking" -> the model's own reasoning format
THINK_TOKENS = 4096     # S6 smoke: with 2048, 1-2 of 8 Qwen3-VL-4B-Thinking answers were cut off inside the reasoning
PROFILES = {
    "vlaa_thinker_7b": dict(style="thinking", system=VLAA_SYSTEM, max_new_tokens=THINK_TOKENS),
    "minio3_7b": dict(style="thinking", system=MINIO3_NO_TOOL_SYSTEM, max_new_tokens=THINK_TOKENS),
    "visionr1_7b": dict(style="thinking", system=None, max_new_tokens=THINK_TOKENS),
    "qwen3vl_4b_thinking": dict(style="thinking", system=None, max_new_tokens=THINK_TOKENS),
    "qwen3vl_8b_thinking": dict(style="thinking", system=None, max_new_tokens=THINK_TOKENS),
    "glm41v_9b_thinking": dict(style="thinking", system=None, max_new_tokens=THINK_TOKENS),
    # supplementary descendants (D10) that answer after a reasoning chain; prompts as released (no extra system)
    "xreasoner_7b": dict(style="thinking", system=None, max_new_tokens=THINK_TOKENS),
    "cosmos_reason1_7b": dict(style="thinking", system=None, max_new_tokens=THINK_TOKENS),
    "octomed_4b": dict(style="thinking", system=None, max_new_tokens=THINK_TOKENS),
    "spatial_ssrl_4b": dict(style="thinking", system=None, max_new_tokens=THINK_TOKENS),
    # reference C's reasoning descendants (PR revision): plain question, the model's own staged format
    "llavacot_11b": dict(style="thinking", system=None, max_new_tokens=THINK_TOKENS),
    "llamav_o1_11b": dict(style="thinking", system=None, max_new_tokens=THINK_TOKENS),
    "mulberry_llama_11b": dict(style="thinking", system=None, max_new_tokens=THINK_TOKENS),
}
DEFAULT_PROFILE = dict(style="direct", system=None, max_new_tokens=64)
SKIP_VISION = [r".*visual", r".*vision_tower", r".*vision_model", r".*multi_modal_projector", r".*mlp1", "lm_head"]


def profile(key: str) -> dict:
    return dict(DEFAULT_PROFILE, **PROFILES.get(key, {}))


def _load_kwargs(variant: dict, device: str) -> dict:
    kw = dict(device_map={"": device})
    q = variant.get("quant")
    if q:
        from transformers import BitsAndBytesConfig
        skip = SKIP_VISION if variant.get("skip_modules") else ["lm_head"]
        if q == "nf4":
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=skip)
        elif q == "int8":
            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip)
        else:
            raise ValueError(q)
        kw["dtype"] = torch.bfloat16
    else:
        kw["dtype"] = getattr(torch, variant.get("dtype", "bfloat16"))
    return kw


class VLM:
    """Evaluation wrapper for one target id (see models/zoo.py for the id syntax)."""

    whitebox = False

    def __init__(self, target_id: str, device: str = "cuda", path: str | None = None):
        self.target_id = target_id
        self.parts = zoo.parse_target(target_id)
        self.spec = zoo.spec(self.parts["key"])
        self.key = self.spec.key
        self.variant = zoo.variants()[self.parts["variant"]]
        self.device = device
        self.path = path or self.spec.path
        prof = profile(self.key)
        self.style, self.system, self.max_new_tokens = prof["style"], prof["system"], prof["max_new_tokens"]
        if self.parts["controlled"]:
            # Controlled descendants keep the base model's prompt and answer style, but get the reasoning budget:
            # S11 pilot showed interpolations toward a reasoning sibling start emitting <think> at alpha 0.75 and
            # were cut off at 64 tokens. Models that answer directly stop at EOS, so the budget costs them nothing.
            self.max_new_tokens = max(self.max_new_tokens, THINK_TOKENS)
        merged_copy = bool(self.parts["controlled"] and self.variant.get("quant"))
        if merged_copy:              # a delta cannot be added to quantised weights: load a merged bf16 checkpoint
            from ..drift import merged
            self.path = merged.ensure(self.parts["key"], self.parts["controlled"], device)
        self._load()
        if self.parts["controlled"] and not merged_copy:
            from ..drift import controlled
            self.controlled_info = controlled.apply(self.model, self.key, self.parts["controlled"])
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------------ loading
    def _load(self):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(self.path)
        kw = _load_kwargs(self.variant, self.device)
        try:
            self.model = AutoModelForImageTextToText.from_pretrained(self.path, attn_implementation="sdpa", **kw)
        except (TypeError, ValueError):
            self.model = AutoModelForImageTextToText.from_pretrained(self.path, **kw)
        self.tok = self.processor.tokenizer
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token

    @property
    def model_dtype(self):
        return next(p for p in self.model.parameters() if p.is_floating_point()).dtype

    # ------------------------------------------------------------------ prompts
    def user_text(self, item: dict) -> str:
        return prompts.user_text(item, self.style)

    def messages(self, user_text: str) -> list[dict]:
        msgs = []
        if self.system:
            msgs.append({"role": "system", "content": [{"type": "text", "text": self.system}]})
        msgs.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]})
        return msgs

    def chat_text(self, user_text: str) -> str:
        return self.processor.apply_chat_template(self.messages(user_text), tokenize=False, add_generation_prompt=True)

    def encode(self, pil: Image.Image, user_text: str) -> dict:
        enc = self.processor(text=[self.chat_text(user_text)], images=[pil], return_tensors="pt")
        out = {}
        for k, v in enc.items():
            if torch.is_tensor(v):
                v = v.to(self.device)
                if v.is_floating_point():
                    v = v.to(self.model_dtype)
            out[k] = v
        return out

    # ------------------------------------------------------------------ free generation (file level)
    @torch.no_grad()
    def generate(self, pil: Image.Image, user_text: str, max_new_tokens: int | None = None) -> tuple[str, bool]:
        """Greedy generation. Returns (text, hit_max)."""
        mnt = max_new_tokens or self.max_new_tokens
        enc = self.encode(pil, user_text)
        out = self.model.generate(**enc, max_new_tokens=mnt, do_sample=False, temperature=None, top_p=None, top_k=None,
                                  use_cache=True, pad_token_id=self.tok.pad_token_id)
        new = out[0, enc["input_ids"].shape[1]:]
        text = self.tok.decode(new, skip_special_tokens=True)
        eos = {self.tok.eos_token_id, self.tok.pad_token_id}
        hit_max = int(new.numel()) >= mnt and int(new[-1]) not in eos
        return text, hit_max

    def generate_file(self, png_path: str, user_text: str, max_new_tokens: int | None = None) -> tuple[str, bool]:
        with Image.open(png_path) as im:
            return self.generate(im.convert("RGB"), user_text, max_new_tokens)


class LlavaVLM(VLM):
    """LLaVA-1.5-hf style checkpoints (also GeoChat-hf): plain prompt when the processor ships no chat template."""

    def chat_text(self, user_text: str) -> str:
        if getattr(self.processor, "chat_template", None):
            return super().chat_text(user_text)
        return f"USER: <image>\n{user_text} ASSISTANT:"


class InstructBlipVLM(VLM):
    def _load(self):
        from transformers import InstructBlipForConditionalGeneration, InstructBlipProcessor
        self.processor = InstructBlipProcessor.from_pretrained(self.path)
        self.model = InstructBlipForConditionalGeneration.from_pretrained(self.path, **_load_kwargs(self.variant, self.device))
        self.tok = self.processor.tokenizer

    def encode(self, pil, user_text):
        enc = self.processor(images=pil, text=user_text, return_tensors="pt")
        return {k: (v.to(self.device).to(self.model_dtype) if torch.is_tensor(v) and v.is_floating_point()
                    else (v.to(self.device) if torch.is_tensor(v) else v)) for k, v in enc.items()}

    @torch.no_grad()
    def generate(self, pil, user_text, max_new_tokens=None):
        mnt = max_new_tokens or self.max_new_tokens
        out = self.model.generate(**self.encode(pil, user_text), max_new_tokens=mnt, do_sample=False, num_beams=1)
        text = self.processor.batch_decode(out, skip_special_tokens=True)[0].strip()
        return text, False


@contextlib.contextmanager
def _remote_class_with_post_init(path: str):
    """Yield the checkpoint's remote AutoModel class, made to call `post_init()` at the end of `__init__`.

    transformers 5.x fills the model-level properties (`all_tied_weights_keys`, the keep-in-fp32 and no-split
    module sets, the parallel plans) in `PreTrainedModel.post_init()`, and `from_pretrained` reads them while it
    places and finalises the weights. Every built-in model and InternVL2.5-8B's bundled `modeling_internvl_chat.py`
    end `__init__` with `self.post_init()`; InternVL3-8B's copy of that file does not, so its load died on the
    missing `all_tied_weights_keys` (first in the allocator warm-up, then in `_move_missing_keys_from_meta_to_device`).
    Adding the call InternVL2.5 makes gives InternVL3 the same load path; the weights still all come from the
    checkpoint (`tie_word_embeddings: false`, `lm_head` is in its weight index). A class that already calls
    `post_init()` is yielded unchanged.
    """
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    cls = get_class_from_dynamic_module(cfg.auto_map["AutoModel"], path)
    original = cls.__init__
    if "post_init" in original.__code__.co_names:
        yield cls
        return

    def init(self, *a, **kw):
        original(self, *a, **kw)
        self.post_init()

    cls.__init__ = init
    print(f"[internvl] {cls.__name__}.__init__ does not call post_init(); calling it after __init__", flush=True)
    try:
        yield cls
    finally:
        cls.__init__ = original


class InternVLChat(VLM):
    """Original InternVL checkpoints (model_type internvl_chat, remote code): official dynamic tiling + model.chat."""

    def _load(self):
        from transformers import AutoTokenizer
        cfg_path = os.path.join(self.path, "config.json")
        import json
        self._remote = json.load(open(cfg_path)).get("model_type") == "internvl_chat"
        if not self._remote:
            return super()._load()
        kw = _load_kwargs(self.variant, self.device)
        dtype = kw.pop("dtype")
        with _remote_class_with_post_init(self.path) as cls:
            self.model = cls.from_pretrained(self.path, torch_dtype=dtype, **kw)
        self.tok = AutoTokenizer.from_pretrained(self.path, trust_remote_code=True, use_fast=False)
        self.processor = None

    @staticmethod
    def _tiles(pil: Image.Image, size: int = 448, max_num: int = 12):
        """Official InternVL dynamic_preprocess (closest aspect-ratio grid + thumbnail) and ImageNet normalisation."""
        import torchvision.transforms as T
        from torchvision.transforms.functional import InterpolationMode
        w, h = pil.size
        ar = w / h
        ratios = sorted({(i, j) for n in range(1, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1)
                         if 1 <= i * j <= max_num}, key=lambda x: x[0] * x[1])
        best, best_diff = (1, 1), float("inf")
        for r in ratios:
            d = abs(ar - r[0] / r[1])
            if d < best_diff or (d == best_diff and w * h > 0.5 * size * size * r[0] * r[1]):
                best, best_diff = r, d
        tw, th = size * best[0], size * best[1]
        resized = pil.resize((tw, th))
        tiles = [resized.crop(((i % best[0]) * size, (i // best[0]) * size, (i % best[0] + 1) * size, (i // best[0] + 1) * size))
                 for i in range(best[0] * best[1])]
        if len(tiles) != 1:
            tiles.append(pil.resize((size, size)))
        tf = T.Compose([T.Lambda(lambda im: im.convert("RGB")), T.Resize((size, size), interpolation=InterpolationMode.BICUBIC),
                        T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        return torch.stack([tf(t) for t in tiles])

    @torch.no_grad()
    def generate(self, pil, user_text, max_new_tokens=None):
        if not self._remote:
            return super().generate(pil, user_text, max_new_tokens)
        mnt = max_new_tokens or self.max_new_tokens
        pv = self._tiles(pil).to(self.device).to(self.model_dtype)
        text = self.model.chat(self.tok, pv, "<image>\n" + user_text, dict(max_new_tokens=mnt, do_sample=False))
        return text, False


class QwenWhiteBox(VLM):
    """Qwen2-VL / Qwen2.5-VL / Qwen3-VL with gradient w.r.t. the image.

    x01 is a float tensor (3, H, W) in [0, 1] on the model device. The forward pass sees the image rounded to
    the uint8 grid (straight-through), i.e. exactly the image that would be written to disk.
    """

    whitebox = True

    def __init__(self, target_id: str, device: str = "cuda", path: str | None = None):
        super().__init__(target_id, device, path)
        self.vspec = QwenVisionSpec.from_hf_processor(self.processor.image_processor)
        self._prefix_cache: dict = {}
        self.exact_reference = True       # substitute the official processor values in the forward pass
        self.last_pv_maxerr = 0.0
        if torch.cuda.is_available() and device.startswith("cuda"):
            cap = float(os.environ.get("ADVLIN_VRAM_GB", "0"))
            if cap > 0:       # WSL spills to host memory beyond physical VRAM; cap the allocator so it fails instead
                total = torch.cuda.get_device_properties(0).total_memory
                torch.cuda.set_per_process_memory_fraction(min(1.0, cap * 2 ** 30 / total))

    # ------------------------------------------------------------------ token-level helpers
    def _prefix(self, user_text: str, hw: tuple[int, int]) -> dict:
        key = (user_text, hw)
        if key not in self._prefix_cache:
            dummy = Image.new("RGB", (hw[1], hw[0]))
            enc = self.processor(text=[self.chat_text(user_text)], images=[dummy], return_tensors="pt")
            # keep every text-side tensor the processor returns (Qwen3-VL also needs mm_token_type_ids for M-RoPE)
            self._prefix_cache[key] = {k: v.to(self.device) for k, v in enc.items()
                                       if torch.is_tensor(v) and k != "pixel_values"}
            if len(self._prefix_cache) > 64:
                self._prefix_cache.pop(next(iter(self._prefix_cache)))
        return self._prefix_cache[key]

    def target_ids(self, text: str, close_turn: bool = True) -> torch.Tensor:
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        if close_turn:
            end = self.tok.convert_tokens_to_ids("<|im_end|>")
            ids = ids + [end if end is not None and end >= 0 else self.tok.eos_token_id]
        return torch.tensor(ids, dtype=torch.long, device=self.device)

    def first_token_ids(self, answer: str) -> list[int]:
        """Token ids with which the model may start emitting `answer` (case and leading-space variants)."""
        out = set()
        for v in {answer, answer.lower(), answer.capitalize(), answer.upper()}:
            for s in (v, " " + v):
                ids = self.tok(s, add_special_tokens=False)["input_ids"]
                if ids:
                    out.add(ids[0])
        return sorted(out)

    def pixel_values(self, x01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pv, grid = qwen_preprocess(x01, self.vspec)
        if self.exact_reference:
            pil = Image.fromarray(to_uint8(x01).permute(1, 2, 0).cpu().numpy())
            ref = self.processor.image_processor(images=[pil], return_tensors="pt")
            assert torch.equal(ref["image_grid_thw"].to(grid.device), grid), "grid mismatch between diff path and processor"
            r = ref["pixel_values"].to(device=pv.device, dtype=pv.dtype)
            self.last_pv_maxerr = float((pv.detach() - r).abs().max())
            assert self.last_pv_maxerr < 1e-4, f"diff processor misaligned: {self.last_pv_maxerr}"
            pv = pv + (r - pv).detach()
        return pv.to(self.model_dtype), grid

    # ------------------------------------------------------------------ differentiable forward
    def logits(self, x01: torch.Tensor, user_text: str, target: torch.Tensor | None = None) -> torch.Tensor:
        """Logits (float32) at the positions that predict the answer.
        target=None -> [1, V] for the first answer token; target ids -> [len(target), V] under teacher forcing."""
        pre = self._prefix(user_text, tuple(x01.shape[-2:]))
        pv, grid = self.pixel_values(x01)
        ids, mask = pre["input_ids"], pre["attention_mask"]
        extra = {k: v for k, v in pre.items() if k not in ("input_ids", "attention_mask", "image_grid_thw")}
        n_t = 0 if target is None else int(target.numel())
        if n_t:
            ids = torch.cat([ids, target.view(1, -1)], dim=1)
            mask = torch.cat([mask, torch.ones(1, n_t, dtype=mask.dtype, device=mask.device)], dim=1)
            for k, v in extra.items():        # per-token tensors: the appended answer tokens are text (type 0)
                if v.ndim == 2 and v.shape[1] == pre["input_ids"].shape[1]:
                    extra[k] = torch.cat([v, torch.zeros(1, n_t, dtype=v.dtype, device=v.device)], dim=1)
        out = self.model(input_ids=ids, attention_mask=mask, pixel_values=pv, image_grid_thw=grid, use_cache=False, **extra)
        lg = out.logits[0]
        start = lg.shape[0] - n_t - 1
        return lg[start:start + max(n_t, 1)].float()

    def from_png(self, png_path: str) -> torch.Tensor:
        from ..data import images
        arr = images.load_png(png_path)
        return torch.from_numpy(arr).permute(2, 0, 1).to(self.device).float() / 255.0


class MllamaWhiteBox(QwenWhiteBox):
    """Llama-3.2-Vision (MllamaForConditionalGeneration) with gradient w.r.t. the image (reference C, PR revision).

    On the 448x448 canvas the official MllamaImageProcessor chooses one 560x560 tile (aspect-ratio id 1), upsamples
    bilinearly, normalises with the CLIP mean/std and pads the tile axis to max_image_tiles = 4 with zeros. The
    float surrogate does the same in torch; as in the Qwen path, the forward value is replaced by the official
    processor's output for the uint8 image (straight-through), so the model sees exactly the saved file. The PIL and
    torch bilinear kernels differ by about one grey level, which affects the gradient proxy only.
    """

    whitebox = True
    TILE = 560

    def __init__(self, target_id: str, device: str = "cuda", path: str | None = None):
        VLM.__init__(self, target_id, device, path)
        ip = self.processor.image_processor
        self.mean = torch.tensor(ip.image_mean, device=device).view(3, 1, 1)
        self.std = torch.tensor(ip.image_std, device=device).view(3, 1, 1)
        self.max_tiles = int(getattr(ip, "max_image_tiles", 4))
        self._prefix_cache: dict = {}
        self.exact_reference = True
        self.last_pv_maxerr = 0.0

    def target_ids(self, text: str, close_turn: bool = True) -> torch.Tensor:
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        if close_turn:
            ids = ids + [self.tok.convert_tokens_to_ids("<|eot_id|>")]
        return torch.tensor(ids, dtype=torch.long, device=self.device)

    def pixel_values(self, x01: torch.Tensor) -> torch.Tensor:
        import torchvision.transforms.v2.functional as tvF
        from torchvision.transforms import InterpolationMode
        from .preprocess import ste_round_uint8
        assert tuple(x01.shape[-2:]) == (448, 448), "the white-box Mllama path is written for the 448 canvas"
        img = ste_round_uint8(x01 * 255.0)
        y = tvF.resize(img.unsqueeze(0), [self.TILE, self.TILE], interpolation=InterpolationMode.BILINEAR,
                       antialias=True).squeeze(0) / 255.0
        tile = (y - self.mean.to(y.dtype)) / self.std.to(y.dtype)
        pad = torch.zeros(self.max_tiles - 1, 3, self.TILE, self.TILE, device=tile.device, dtype=tile.dtype)
        pv = torch.cat([tile.unsqueeze(0), pad], dim=0).view(1, 1, self.max_tiles, 3, self.TILE, self.TILE)
        if self.exact_reference:
            pil = Image.fromarray(to_uint8(x01).permute(1, 2, 0).cpu().numpy())
            ref = self.processor.image_processor(images=[pil], return_tensors="pt")
            assert int(ref["aspect_ratio_ids"].flatten()[0]) == 1, "expected a single 560x560 tile"
            r = ref["pixel_values"].to(device=pv.device, dtype=pv.dtype)
            self.last_pv_maxerr = float((pv.detach() - r).abs().max())
            assert self.last_pv_maxerr < 0.05, f"diff processor misaligned: {self.last_pv_maxerr}"
            pv = pv + (r - pv).detach()
        return pv.to(self.model_dtype)

    def logits(self, x01: torch.Tensor, user_text: str, target: torch.Tensor | None = None) -> torch.Tensor:
        pre = self._prefix(user_text, tuple(x01.shape[-2:]))
        pv = self.pixel_values(x01)
        ids, mask, cam = pre["input_ids"], pre["attention_mask"], pre["cross_attention_mask"]
        n_t = 0 if target is None else int(target.numel())
        if n_t:
            ids = torch.cat([ids, target.view(1, -1)], dim=1)
            mask = torch.cat([mask, torch.ones(1, n_t, dtype=mask.dtype, device=mask.device)], dim=1)
            cam = torch.cat([cam, cam[:, -1:].expand(-1, n_t, -1, -1)], dim=1)   # answer tokens see the image as the prompt end does
        out = self.model(input_ids=ids, attention_mask=mask, pixel_values=pv, aspect_ratio_ids=pre["aspect_ratio_ids"],
                         aspect_ratio_mask=pre["aspect_ratio_mask"], cross_attention_mask=cam, use_cache=False)
        lg = out.logits[0]
        start = lg.shape[0] - n_t - 1
        return lg[start:start + max(n_t, 1)].float()


LOADERS = {
    "qwen25vl": QwenWhiteBox, "qwen2vl": QwenWhiteBox, "qwen3vl": QwenWhiteBox, "mllama": MllamaWhiteBox,
    "llava": LlavaVLM, "instructblip": InstructBlipVLM, "internvl": InternVLChat, "glm4v": VLM, "hf_chat": VLM,
}


def load(target_id: str, device: str = "cuda", whitebox: bool = False) -> VLM:
    spec = zoo.spec(zoo.parse_target(target_id)["key"])
    cls = LOADERS.get(spec.loader, VLM)
    if whitebox and not getattr(cls, "whitebox", False):
        raise ValueError(f"{target_id}: no white-box path for loader '{spec.loader}'")
    return cls(target_id, device)
