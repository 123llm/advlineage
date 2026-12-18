"""File naming and record I/O (master prompt section 7).

Adversarial images   adv/{exp}/{method}/{source}/{objective}_e{eps}/{item_id}.png  (+ meta.jsonl, run.json)
Item records         results/items/{exp}__{method}__{source}__{objective}_e{eps}__{target}.jsonl
Clean item records   results/items/clean__{target}.jsonl
Summaries            results/raw/{exp}__{method}__{target}__{pool}__{split}__{source}__{objective}_e{eps}.json
"""
from __future__ import annotations

import json
import os
import re
import time

from .. import config

REQUIRED = ("exp_id", "method", "source_model", "victim_model", "rung", "objective", "epsilon", "dataset", "split",
            "num_samples", "num_valid", "metrics", "config", "seed", "config_hash", "timestamp", "artifacts",
            "machine", "code_commit")


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.@#:+-]", "-", s).replace(":", "+")


def cell(objective: str, eps: int) -> str:
    return f"{objective}_e{eps}"


def adv_dir(exp: str, method: str, source: str, objective: str, eps: int) -> str:
    return config.out_dir("adv", exp, safe(method), safe(source), cell(objective, eps))


def items_path(exp: str, method: str, source: str, objective: str, eps: int, target: str) -> str:
    return os.path.join(config.out_dir("results", "items"),
                        f"{exp}__{safe(method)}__{safe(source)}__{cell(objective, eps)}__{safe(target)}.jsonl")


def clean_path(target: str) -> str:
    return os.path.join(config.out_dir("results", "items"), f"clean__{safe(target)}.jsonl")


def summary_path(exp: str, method: str, target: str, pool: str, split: str, source: str, objective: str, eps: int) -> str:
    return os.path.join(config.out_dir("results", "raw"),
                        f"{exp}__{safe(method)}__{safe(target)}__{pool}__{split}__{safe(source)}__{cell(objective, eps)}.json")


def read_jsonl(path: str) -> list[dict]:
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def by_item(path: str) -> dict[str, dict]:
    """Last record per item (a re-run appends; later lines win)."""
    return {r["item_id"]: r for r in read_jsonl(path)}


class Appender:
    """Append-only JSONL writer that skips items already present (resume)."""

    def __init__(self, path: str):
        self.path = path
        self.done = set(by_item(path))
        self.f = open(path, "a", encoding="utf-8")

    def has(self, item_id: str) -> bool:
        return item_id in self.done

    def write(self, rec: dict):
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.f.flush()
        self.done.add(rec["item_id"])

    def close(self):
        self.f.close()


def stamp() -> dict:
    return dict(timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"), machine=config.machine_name(), code_commit=config.code_commit())


def check_summary(rec: dict) -> list[str]:
    return [k for k in REQUIRED if k not in rec]


# results/raw also holds reports with their own schema: the weight-norm profiles of E3 (drift_*), its functional
# and sensitivity predictors, and E7's attribution reports. They carry "__" in their names like a cell summary
# does, so readers of results/raw must name them rather than infer them.
NOT_SUMMARY_PREFIXES = ("drift_", "sensitivity__", "functional__", "attribution__")


def is_cell_summary(path: str) -> bool:
    """Whether this results/raw entry is a cell summary (summary_path's own naming), not one of the reports."""
    b = os.path.basename(path)
    return b.endswith(".json") and "__" in b and not b.startswith(NOT_SUMMARY_PREFIXES)
