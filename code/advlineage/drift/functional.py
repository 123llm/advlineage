"""Functional drift D_f between a base model and a kin model on clean probe items (FEASIBILITY section 1.4).

Two passes, one model in memory at a time:
    python -m advlineage.drift.functional dump --model <target_id> --ref <ref_id> [--n 200] [--positions 16]
    python -m advlineage.drift.functional compare --ref <ref_id> --model <target_id>

`dump` for the reference itself (model == ref) generates the greedy continuation of each probe item and stores
it; every model then stores its next-token log-probabilities at those positions with the reference continuation
as forced prefix. `compare` computes the mean Jensen-Shannon divergence over positions and items.
Probe items are dev-split question items, which are never attacked in the test experiments.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from .. import config
from ..data import index
from ..eval import records
from ..models import vlm

PROBE_SETS = ("mme_realworld_lite", "mathvista", "vrsbench", "earthvqa")


def probe_items(n: int) -> list[dict]:
    per = max(1, n // len(PROBE_SETS))
    out = []
    for ds in PROBE_SETS:
        out += sorted(index.load(ds, "dev"), key=lambda r: r["order"])[-per:]     # the last dev items: least likely
    return out[:n]                                                                 # to be used by dev selections


def cache_dir(ref: str) -> str:
    return config.out_dir("ckpt", "df_cache", records.safe(ref))


@torch.no_grad()
def dump(model_id: str, ref_id: str, n: int, positions: int, device: str):
    m = vlm.load(model_id, device)
    m.system = None                       # same chat text for base and kin: no model-specific system prompt
    d = cache_dir(ref_id)
    tok_file = os.path.join(d, "ref_tokens.json")
    is_ref = model_id == ref_id
    ref_tokens = {} if is_ref else json.load(open(tok_file))
    out = {}
    for it in probe_items(n):
        from PIL import Image
        with Image.open(index.image_path(it)) as im:
            enc = m.encode(im.convert("RGB"), _direct_text(it))
        if is_ref:
            gen = m.model.generate(**enc, max_new_tokens=positions, do_sample=False, temperature=None, top_p=None, top_k=None,
                                   use_cache=True, pad_token_id=m.tok.pad_token_id)
            cont = gen[0, enc["input_ids"].shape[1]:]
            ref_tokens[it["item_id"]] = cont.tolist()
        cont = torch.tensor(ref_tokens[it["item_id"]], dtype=torch.long, device=device)
        if cont.numel() == 0:
            continue
        ids = torch.cat([enc["input_ids"], cont.view(1, -1)], dim=1)
        mask = torch.cat([enc["attention_mask"], torch.ones(1, cont.numel(), dtype=enc["attention_mask"].dtype, device=device)], dim=1)
        kw = {k: v for k, v in enc.items() if k not in ("input_ids", "attention_mask")}
        for k, v in kw.items():           # per-token tensors (Qwen3-VL mm_token_type_ids): appended tokens are text (0)
            if torch.is_tensor(v) and v.ndim == 2 and v.shape[1] == enc["input_ids"].shape[1]:
                kw[k] = torch.cat([v, torch.zeros(1, cont.numel(), dtype=v.dtype, device=v.device)], dim=1)
        lg = m.model(input_ids=ids, attention_mask=mask, use_cache=False, **kw).logits[0]
        start = lg.shape[0] - cont.numel() - 1
        lp = torch.log_softmax(lg[start:start + cont.numel()].float(), dim=-1)
        out[it["item_id"]] = lp.to(torch.float16).cpu().numpy()
    if is_ref:
        json.dump(ref_tokens, open(tok_file, "w"))
    np.savez_compressed(os.path.join(d, f"logp__{records.safe(model_id)}.npz"), **out)
    print(f"{model_id}: stored {len(out)} probe items under {d}")


def _direct_text(item: dict) -> str:
    """Probe prompts always use the direct-answer suffix so that base and kin are compared on identical inputs."""
    from ..data import prompts
    return prompts.user_text(item, "direct")


def js_divergence(lp: np.ndarray, lq: np.ndarray) -> np.ndarray:
    """Row-wise Jensen-Shannon divergence (nats) between two arrays of log-probabilities [T, V]."""
    p, q = np.exp(lp.astype(np.float64)), np.exp(lq.astype(np.float64))
    p /= p.sum(-1, keepdims=True)
    q /= q.sum(-1, keepdims=True)
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        out = np.zeros_like(a)
        out[mask] = a[mask] * (np.log(a[mask]) - np.log(b[mask]))
        return out.sum(-1)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def compare(ref_id: str, model_id: str) -> dict:
    d = cache_dir(ref_id)
    a = np.load(os.path.join(d, f"logp__{records.safe(ref_id)}.npz"))
    b = np.load(os.path.join(d, f"logp__{records.safe(model_id)}.npz"))
    per_item, top1 = [], []
    for k in a.files:
        if k not in b.files or a[k].shape != b[k].shape:
            continue
        per_item.append(float(js_divergence(a[k], b[k]).mean()))
        top1.append(float((a[k].argmax(-1) == b[k].argmax(-1)).mean()))
    res = dict(reference=ref_id, model=model_id, n_items=len(per_item), d_f=float(np.mean(per_item)) if per_item else float("nan"),
               d_f_median=float(np.median(per_item)) if per_item else float("nan"),
               top1_agreement=float(np.mean(top1)) if top1 else float("nan"), **records.stamp())
    p = os.path.join(config.out_dir("results", "raw"), f"functional__{records.safe(ref_id)}__{records.safe(model_id)}.json")
    json.dump(res, open(p, "w"), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dump", "compare"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--positions", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.cmd == "dump":
        dump(a.model, a.ref, a.n, a.positions, a.device)
    else:
        print(json.dumps(compare(a.ref, a.model), indent=1))


if __name__ == "__main__":
    main()
