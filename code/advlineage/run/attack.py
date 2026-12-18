"""Generate adversarial images on a white-box source and save them as PNG.

    python -m advlineage.run.attack --exp E1 --source qwen25vl_7b --method pgd --objective O1 --eps 4 --split test
        [--steps 300] [--known k1,k2,...] [--hp key=value ...] [--shard i/n] [--limit N]

Methods: pgd | mi_di | sea_fts | rna | pla | lgv | dpa | dpa_k | dpa_r | dpa_w | dpa_noprofile | dpa_random |
         dpa_vision | dpa_llm | noise (uniform noise control, no model)
--known lists the descendants whose drift the attacker may use (leave-one-out: never the evaluated target).
Hyper-parameters come from configs/exp/hparams.yaml (frozen after the dev search) and can be overridden by --hp.
Resumable: items whose PNG exists are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import yaml

from .. import config
from ..attacks import contexts, dpa, objectives
from ..attacks.core import AttackConfig, WeightContext, attack
from ..data import datasets, images, index
from ..eval import records
from ..models import adapters, vlm
from . import select

DEFAULT_HP = dict(
    sea_fts=dict(sigma=0.3),
    rna=dict(sigma=0.03),
    pla=dict(beta=1e-4, clip=5e-3),
    mi_di=dict(momentum=1.0, diversity_prob=0.5, diversity_min_scale=0.9),
    lgv=dict(n=8, rank=16),
    dpa=dict(rank=16, n_simulated=8, kappa=1.0, alpha_max=1.5, eta=0.25, mix="1:1:1"),
)


def hparams(method: str, overrides: list[str]) -> dict:
    base = "dpa" if method.startswith("dpa") else method
    hp = dict(DEFAULT_HP.get(base, {}))
    p = os.path.join(config.ROOT, "configs", "exp", "hparams.yaml")
    if os.path.isfile(p):
        hp.update((yaml.safe_load(open(p)) or {}).get(base, {}))
    for kv in overrides or []:
        k, v = kv.split("=", 1)
        hp[k] = v if ":" in v else yaml.safe_load(v)      # "1:1:1" must stay a string (YAML reads it as a number)
    return hp


def build_context(method: str, wb, hp: dict, known: list[str], source_key: str, device) -> tuple[WeightContext, AttackConfig | None]:
    """Returns (context, attack-config overrides)."""
    if method == "pgd":
        return WeightContext(), {}
    if method == "mi_di":
        return WeightContext(), dict(momentum=hp["momentum"], diversity_prob=hp["diversity_prob"], diversity_min_scale=hp["diversity_min_scale"])
    if method == "pla":
        return contexts.PLA(wb.model, beta=hp["beta"], clip=hp["clip"]), {}
    host = adapters.AdapterHost(wb.model)
    if method == "sea_fts":
        return contexts.WeightNoise(host, hp["sigma"], ("vision", "connector"), "sea_fts"), {}
    if method == "rna":
        return contexts.WeightNoise(host, hp["sigma"], ("vision", "connector", "llm"), "rna"), {}
    if method == "lgv":
        ds = []
        for i in range(hp["n"]):
            p = dpa.adapter_path("sim", source_key, f"s{i}", hp["rank"])
            if os.path.isfile(p):
                ds.append(adapters.Delta.load(p).to(device=device, dtype=wb.model_dtype))
        return contexts.AdapterEnsemble(host, ds, name="lgv"), {}
    if method.startswith("dpa"):
        if not known:
            raise SystemExit("DPA needs --known (descendants whose drift is available to the attacker)")
        comps = dict(dpa_vision=("vision", "connector"), dpa_llm=("llm",)).get(method, ("llm", "connector", "vision"))
        prior = dpa.build_prior(host, source_key, known, rank=hp["rank"], kappa=hp["kappa"], n_simulated=hp["n_simulated"],
                                device=device, dtype=wb.model_dtype, profile_match=(method != "dpa_noprofile"),
                                random_directions=(method == "dpa_random"), components=comps)
        mix = tuple(int(v) for v in str(hp["mix"]).split(":"))
        mix = dict(dpa_k=(1, 0, 0), dpa_r=(0, 1, 0), dpa_w=(0, 0, 1)).get(method, mix)
        print("prior:", dpa.describe(prior), flush=True)
        return contexts.DriftPrior(host, prior, mix=mix, alpha_max=hp["alpha_max"], eta=hp["eta"]), {}
    raise SystemExit(f"unknown method {method}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--objective", required=True)
    ap.add_argument("--eps", type=int, default=4)
    ap.add_argument("--split", default="test")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--step-size", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--known", default="")
    ap.add_argument("--tag", default="", help="suffix of the method name in file paths, e.g. the left-out descendant")
    ap.add_argument("--hp", nargs="*")
    ap.add_argument("--shard")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--items-file", help="JSON file with an item_ids list; keeps only those items")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    sel = select.load_selected(a.source, a.split)
    ids = {i for v in sel["pools"].values() for i in v}
    items = sorted((it for ds in datasets.READERS for it in index.load(ds, a.split)
                    if it["item_id"] in ids and objectives.applicable(a.objective, it)), key=lambda r: r["item_id"])
    if a.items_file:
        keep = set(json.load(open(a.items_file, encoding="utf-8"))["item_ids"])
        items = [it for it in items if it["item_id"] in keep]
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        items = items[i::n]
    if a.limit:
        items = items[:a.limit]
    method_name = a.method + (f"-{a.tag}" if a.tag else "")
    out = records.adv_dir(a.exp, method_name, a.source, a.objective, a.eps)
    todo = [it for it in items if not os.path.isfile(os.path.join(out, it["item_id"] + ".png"))]
    print(f"{method_name} on {a.source}: {len(todo)} of {len(items)} items -> {out}", flush=True)
    if not todo:
        return
    known = [k for k in a.known.split(",") if k]
    hp = hparams(a.method, a.hp)
    cfg = AttackConfig(eps=a.eps, steps=a.steps, step_size=a.step_size, seed=a.seed)
    run_cfg = dict(exp=a.exp, method=a.method, tag=a.tag, source=a.source, objective=a.objective, split=a.split,
                   known=known, hparams=hp, attack=cfg.to_dict(), canvas=images.GRID)

    if a.method == "noise":
        for it in todo:
            clean = images.load_png(index.image_path(it))
            seed = (a.seed + int(it["item_id"].rsplit("__", 1)[1], 16)) % (2 ** 32)
            images.save_png(images.uniform_noise(clean, a.eps, seed), os.path.join(out, it["item_id"] + ".png"))
        json.dump(dict(run_cfg, config_hash=config.config_hash(run_cfg), **records.stamp()), open(os.path.join(out, "run.json"), "w"), indent=1)
        print("noise control written", flush=True)
        return

    wb = vlm.load(a.source, a.device, whitebox=True)
    source_key = wb.key
    ctx, over = build_context(a.method, wb, hp, known, source_key, a.device)
    for k, v in over.items():
        setattr(cfg, k, v)
    run_cfg["attack"] = cfg.to_dict()
    run_cfg["context"] = ctx.describe()
    json.dump(dict(run_cfg, config_hash=config.config_hash(run_cfg), **records.stamp()), open(os.path.join(out, "run.json"), "w"), indent=1)
    meta = open(os.path.join(out, "meta.jsonl"), "a", encoding="utf-8")
    t_all = time.time()
    for n, it in enumerate(todo):
        clean = images.load_png(index.image_path(it))
        obj = objectives.build(a.objective, wb, it)
        cfg.seed = (a.seed + int(it["item_id"].rsplit("__", 1)[1], 16)) % (2 ** 31)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        adv, trace = attack(wb, clean, obj, cfg, ctx)
        dt = time.time() - t0
        path = os.path.join(out, it["item_id"] + ".png")
        images.save_png(adv, path)
        assert np.array_equal(images.load_png(path), adv), "PNG round trip is not bit exact"
        assert images.linf(adv, clean) <= a.eps
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
        meta.write(json.dumps(dict(item_id=it["item_id"], seconds=round(dt, 2), peak_gb=round(peak, 2), linf=images.linf(adv, clean),
                                   target=obj.target_text, **{k: trace[k] for k in ("final_loss", "final_margin", "pv_maxerr")},
                                   trace=dict(step=trace["step"], loss=trace["loss"], margin=trace["margin"]))) + "\n")
        meta.flush()
        if (n + 1) % 5 == 0 or n == 0:
            print(f"  {n + 1}/{len(todo)}  {dt:.1f} s/item  peak {peak:.1f} GB  final margin {trace['final_margin']:.2f}", flush=True)
    meta.close()
    print(f"done in {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
