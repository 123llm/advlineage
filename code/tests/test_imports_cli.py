"""Every module imports on a CPU-only machine, shell scripts parse, and the hyper-parameter table matches the protocol."""
import glob
import importlib
import os
import subprocess

from advlineage import config

MODULES = ["advlineage.models.vlm", "advlineage.models.adapters", "advlineage.models.preprocess", "advlineage.models.zoo",
           "advlineage.attacks.core", "advlineage.attacks.contexts", "advlineage.attacks.dpa", "advlineage.attacks.objectives",
           "advlineage.drift.profile", "advlineage.drift.svd", "advlineage.drift.controlled", "advlineage.drift.finetune",
           "advlineage.drift.functional", "advlineage.drift.sensitivity", "advlineage.probes.probes",
           "advlineage.run.attack", "advlineage.run.evaluate", "advlineage.run.select", "advlineage.run.summarize",
           "advlineage.stats.release", "advlineage.stats.tables", "advlineage.data.index"]


def test_all_modules_import():
    for m in MODULES:
        importlib.import_module(m)


def test_shell_scripts_parse():
    for p in sorted(glob.glob(os.path.join(config.ROOT, "scripts", "*.sh"))):
        r = subprocess.run(["bash", "-n", p], capture_output=True, text=True)
        assert r.returncode == 0, (p, r.stderr)


def test_hyperparameters_and_grid():
    from advlineage.drift import finetune
    from advlineage.run import attack
    assert attack.hparams("dpa_k", [])["mix"] == "1:1:1"
    assert attack.hparams("dpa", ["mix=2:1:1", "kappa=0.5"])["mix"] == "2:1:1"
    assert attack.hparams("dpa", ["kappa=0.5"])["kappa"] == 0.5
    # values frozen by the dev search on 2026-11-14 (configs/exp/hparams.yaml); PLA's beta on 2026-12-07, when the
    # search it had been waiting for a large card to run finally ran (docs/pilot_report.md §9.4, decisions D33/D34)
    assert attack.hparams("sea_fts", [])["sigma"] == 0.1 and attack.hparams("rna", [])["sigma"] == 0.01
    assert attack.hparams("lgv", [])["n"] == 4 and attack.hparams("pla", [])["beta"] == 1e-5
    assert sorted(finetune.GRID, key=lambda k: int(k[1:])) == [f"C{i}" for i in range(1, 13)]
    assert finetune.GRID["C3"]["steps"] == 2000 and finetune.GRID["C8"]["rank"] == 64 and finetune.GRID["C11"]["rank"] == 0


def test_model_profiles_cover_the_zoo():
    from advlineage.models import vlm, zoo
    for k in zoo.all_keys():
        s = zoo.spec(k)
        assert s.loader in vlm.LOADERS, (k, s.loader)
        p = vlm.profile(k)
        assert p["style"] in ("direct", "thinking")
        if s.reasoning:
            assert p["style"] == "thinking" or k in ("deepeyes_7b", "pixelreasoner_7b"), k
    for v in ("bf16", "fp16", "fp32", "nf4_llm", "nf4_all", "int8_llm"):
        assert v in zoo.variants()
