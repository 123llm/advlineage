"""Relative weight drift of a self-trained descendant, from its delta file and the base model.

    python -m advlineage.drift.delta_norm <base_key> <name> [<name> ...]

profile.py compares two model directories, and a controlled descendant is a base model plus a low-rank delta, so
its drift was never profiled: of the 30 model pairs with a drift sensitivity, only the 14 public ones had a global
relative drift, which is why H2c's comparison ran on 6 pairs instead of 30 (docs/results_acceptance.md).

Same definition as profile.py, so the numbers are comparable with the files it wrote: the numerator is the squared
Frobenius norm of the delta, taken from its factors as tr(B^T B A A^T) without materialising BA, and the
denominator is the base's squared norm over the canonical tensor set profile.py sums over. Writes
drift_pair__{base}__{base}@{name}.json with the keys profile.py uses, which is what stats/accept.py reads.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

from .. import config
from ..models.adapters import Delta
from . import keys
from .controlled import controlled_path
from .profile import CHUNK_ROWS, _Files


def base_sq(base_dir: str) -> dict[str, float]:
    """Canonical tensor name -> ||W||_F^2, streamed one chunk at a time."""
    bi = keys.file_index(base_dir)
    files = _Files()
    out = {}
    for c in sorted(bi):
        s = files.slice(*bi[c])
        shape = list(s.get_shape())
        if not shape:
            out[c] = float(s[...].float() ** 2)
            continue
        tot = 0.0
        for i in range(0, shape[0], CHUNK_ROWS):
            tot += float(s[i:i + CHUNK_ROWS].float().double().pow(2).sum())
        out[c] = tot
    return out


def delta_sq(path: str) -> tuple[dict[str, float], dict]:
    d = Delta.load(path)
    return {n: float(d.sq_norm(n)) for n in d.names()}, d.meta


def summarise(base_key: str, desc_key: str, bsq: dict, dsq: dict, meta: dict, path: str) -> dict:
    def rel(pred):
        num = sum(v for n, v in dsq.items() if pred(n))
        den = sum(v for n, v in bsq.items() if pred(n))
        return math.sqrt(num / den) if den > 0 else float("nan")

    def comp(name, want):
        return keys.component(name) == want

    unknown = sorted(n for n in dsq if n not in bsq)
    touched = [n for n in dsq if n in bsq]
    return dict(
        base=base_key, descendant=path, n_base=len(bsq), n_desc=len(bsq), n_common=len(bsq),
        only_base=[], only_desc=[], shape_mismatch=[],
        n_identical_tensors=len(bsq) - len(touched),
        rel_drift_all=rel(lambda n: True),
        rel_drift_llm=rel(lambda n: comp(n, "llm")),
        rel_drift_vision=rel(lambda n: comp(n, "vision")),
        rel_drift_connector=rel(lambda n: comp(n, "connector")),
        rel_drift_embed=rel(lambda n: comp(n, "embed")),
        rel_drift_head=rel(lambda n: comp(n, "head")),
        vision_identical=not any(comp(n, "vision") for n in touched),
        connector_identical=not any(comp(n, "connector") for n in touched),
        aligned=not unknown,
        n_delta_tensors=len(dsq), delta_names_not_in_base=unknown[:20], delta_meta=meta,
        svd="none", source="delta_norm", timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
        code_commit=config.code_commit(), base_key=base_key, descendant_key=desc_key,
        machine=config.machine_name(),
    )


def main(argv):
    base_key, names = argv[0], argv[1:]
    mp = config.paths()["models"]
    print(f"base {base_key}: streaming {mp[base_key]}", flush=True)
    bsq = base_sq(mp[base_key])
    print(f"   {len(bsq)} tensors, total squared norm {sum(bsq.values()):.6e}", flush=True)
    out = config.out_dir("results", "raw")
    for n in names:
        p = controlled_path(base_key, n)
        if not os.path.isfile(p):
            print(f"!!! {n}: {p} not found")
            continue
        dsq, meta = delta_sq(p)
        desc_key = f"{base_key}@{n}"
        s = summarise(base_key, desc_key, bsq, dsq, meta, p)
        f = os.path.join(out, f"drift_pair__{base_key}__{desc_key}.json")
        json.dump(s, open(f, "w", encoding="utf-8"), indent=1)
        print(f"{desc_key}: {len(dsq)} tensors touched, rel_all={s['rel_drift_all']:.3e} "
              f"llm={s['rel_drift_llm']:.3e} vision={s['rel_drift_vision']:.3e} "
              f"embed={s['rel_drift_embed']:.3e} head={s['rel_drift_head']:.3e} "
              f"rank={meta.get('rank')} parts={meta.get('parts')} -> {os.path.basename(f)}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
