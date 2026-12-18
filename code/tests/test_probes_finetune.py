"""Attribution analysis functions and the fine-tuning loop on the toy model (CPU)."""
import numpy as np
import torch
from PIL import Image

from advlineage.attacks import dpa
from advlineage.drift import finetune
from advlineage.models import adapters
from advlineage.probes import probes


def test_marker_codes_are_deterministic_and_distinct():
    codes = [probes.marker("qwen25vl_7b", i) for i in range(40)]
    assert codes == [probes.marker("qwen25vl_7b", i) for i in range(40)]
    assert len(set(codes)) == 40 and all(len(c) == 7 and c[2] == "-" for c in codes)
    assert probes.marker("qwen3vl_4b_instruct", 0) != codes[0]


def test_attribute_and_calibrate():
    assert probes.attribute({"a": 0.9, "b": 0.1}, tau=0.3) == "a"
    assert probes.attribute({"a": 0.2, "b": 0.1}, tau=0.3) is None           # below threshold: no known ancestor
    assert probes.attribute({"a": 0.5, "b": 0.5}, tau=0.3) is None           # tie: no decision
    assert probes.calibrate([0.0, 0.0, 0.05, 0.1], fpr=0.0) == 0.1
    assert probes.calibrate([0.0] * 19 + [0.4], fpr=0.05) == 0.0             # one outlier in twenty is tolerated at 5%
    assert probes.calibrate([], fpr=0.05) == 0.0


def test_evaluate_closed_and_open_set():
    kin = {"a": [True] * 8 + [False] * 2, "b": [False] * 10}
    other = {"a": [False] * 10, "b": [False] * 10}
    res = probes.evaluate({"e_kin": kin, "e_other": other}, {"e_kin": "a", "e_other": None}, tau=0.2, k=5, trials=100)
    assert res["accuracy"] > 0.9 and res["false_positive_rate"] == 0.0 and res["n_kin"] == 1 and res["n_unrelated"] == 1
    assert abs(probes.hit_rates(kin)["a"] - 0.8) < 1e-9


def test_endpoints_of_an_uncovered_ancestor_are_kept_out_of_accuracy_attributable():
    """dpa_r and pla have probes for the two reference models only, so a kin endpoint of one of the other three
    candidates cannot be attributed by them at all; counting it as an error compares coverage, not method."""
    hit = {"a": [True] * 9 + [False]}                      # probes of ancestor a only
    endpoints = {"kin_a": hit, "kin_c": {"a": [False] * 10}}
    truth = {"kin_a": "a", "kin_c": "c"}                   # c has no probe set
    res = probes.evaluate(endpoints, truth, tau=0.2, k=5, trials=100, covered={"a"})
    assert res["n_kin"] == 2 and res["n_kin_attributable"] == 1
    assert res["accuracy"] < 0.6 < res["accuracy_attributable"]       # one of two vs one of one
    assert probes.evaluate(endpoints, truth, tau=0.2, k=5, trials=100)["accuracy_attributable"] == res["accuracy"]


def test_estimate_drift_inverts_a_monotone_curve():
    curve = [(0.0, 1.0), (1.0, 0.8), (2.0, 0.4), (3.0, 0.0)]
    assert probes.estimate_drift(1.0, curve) == 0.0 and probes.estimate_drift(0.0, curve) == 3.0
    assert abs(probes.estimate_drift(0.6, curve) - 1.5) < 1e-9
    assert abs(probes.estimate_drift(0.9, curve) - 0.5) < 1e-9


def test_training_loop_lowers_loss_and_targets_the_right_layers():
    from test_attacks_toy import ToyWB
    wb = ToyWB()
    host = adapters.AdapterHost(wb.model)
    names = finetune.target_names(host, ("llm",))
    assert names and all(n.startswith("layers.") for n in names)
    last = finetune.target_names(host, ("llm",), last_layers=1)
    assert last and all(n.startswith("layers.1.") for n in last)
    assert dpa.model_depth(host) == (2, 1)

    def stream():
        rng = np.random.default_rng(0)
        pool = [(Image.fromarray(rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)), "q", "abc") for _ in range(4)]
        while True:
            yield from pool
    x = torch.rand(3, 32, 32)
    before = wb.model(x).clone()
    for rank in (2, 0):                                            # low-rank and full-rank updates
        delta = finetune.new_delta(host, names, rank, "cpu", seed=1)
        losses = finetune.train(wb, host, delta, stream(), steps=40, lr=5e-2, log_every=1000)
        assert sum(losses[-5:]) < sum(losses[:5])
        out = finetune.canonical(delta)
        for n in names:
            assert torch.allclose(out.matrix(n), delta.matrix(n).detach(), atol=1e-4)
        assert host.active is None and torch.allclose(wb.model(x), before)     # base weights untouched
    host.detach()
