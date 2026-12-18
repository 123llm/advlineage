"""Configuration loading, project paths and config hashing."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from functools import lru_cache

import yaml

ROOT = os.environ.get("ADVLIN_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# A separate results tree for a self-contained unit of work, so that its records cannot be appended to the
# records of the main protocol (which were produced on other hardware). Configs and models still come from ROOT.
RESULTS_ROOT = os.environ.get("ADVLIN_RESULTS")
SEED = 20261110


def _load(name: str) -> dict:
    with open(os.path.join(ROOT, "configs", name), encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=None)
def paths() -> dict:
    """paths.yaml, with an optional per-machine override file configs/paths.<machine>.yaml selected by ADVLIN_MACHINE."""
    p = _load("paths.yaml")
    machine = os.environ.get("ADVLIN_MACHINE")
    if machine and os.path.isfile(os.path.join(ROOT, "configs", f"paths.{machine}.yaml")):
        over = _load(f"paths.{machine}.yaml")
        for k, v in over.items():
            if isinstance(v, dict) and isinstance(p.get(k), dict):
                p[k].update(v)
            else:
                p[k] = v
    return p


@lru_cache(maxsize=None)
def models_cfg() -> dict:
    return _load("models.yaml")


@lru_cache(maxsize=None)
def remote_cfg() -> dict:
    return _load("remote.yaml")


def machine_name() -> str:
    return os.environ.get("ADVLIN_MACHINE", "local")


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def config_hash(cfg: dict) -> str:
    """Hash of everything that defines an experiment cell (not of where it ran)."""
    return hashlib.sha256(canonical(cfg).encode("utf-8")).hexdigest()[:16]


def code_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except Exception:  # noqa
        pass
    p = os.path.join(ROOT, "DEPLOYED_COMMIT")           # machines that receive the code without the git history
    return open(p).read().strip() if os.path.isfile(p) else "unknown"


def out_dir(*parts: str) -> str:
    if RESULTS_ROOT and parts and parts[0] == "results":
        d = os.path.join(RESULTS_ROOT, *parts[1:])
    else:
        d = os.path.join(ROOT, *parts)
    os.makedirs(d, exist_ok=True)
    return d
