"""Numerical probes use selected coordinates and never score any model answer."""
from argparse import Namespace

import pytest
import torch

from tools import precision_panel as p
from tools.measure_conditioning import rounded_grid


def test_registered_release_and_explicit_cpu_guard(monkeypatch):
    plan = p.read_json(p.DESIGN)
    assert plan["panel_sha256"] == p.digest(p.read_json(p.PLAN))
    assert plan["coordinates"] == 128 and plan["grid"] == plan["noise_draws"] == 8192
    assert plan["training_commit"] == "4266a0b0c67091b934c396e0e082e80ecac269d1"
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError, match="offline"):
        p.execute(Namespace(execute=True, approval_reference="test"))


def test_small_fp32_steps_disappear_after_bf16_and_zero_is_distinct():
    w = torch.ones(2, dtype=torch.bfloat16)
    k = torch.linspace(.0001, .0003, 9).expand(2, -1)
    out = p.arithmetic(w, k, .01, 128)
    assert out["cells"] == out["fp32_changed"] == out["bf16_lost_when_fp32_changed"]
    assert out["bf16_changed"] == 0 and out["lost_fraction_given_fp32_change"] == 1
    assert out["bf16_rounded_outside_cap"] == 0
    zero = p.arithmetic(w, torch.zeros_like(k), .01, 128)
    assert zero["lost_fraction_given_fp32_change"] is None
    assert zero["bf16_lost_when_fp32_changed"] == 0


def test_cast_fallback_and_replay_of_fixed_grid():
    w = torch.tensor([1., 0.], dtype=torch.bfloat16)
    k = torch.linspace(.0042, .0046, 9).repeat(2, 1)
    result = p.arithmetic(w, k, .005, 128)
    values = rounded_grid(w, k, .005, 128)
    assert result["bf16_rounded_outside_cap"] == 128
    assert result["bf16_changed"] == int((values != w[:, None]).sum()) == 128
    assert 0 < result["bf16_max_abs_delta"] <= .005
    with pytest.raises(ValueError):
        p.arithmetic(w, k.flip(1), .005, 128)


def test_correlation_removal_with_shared_noise_and_constant_weight_pairs():
    knots = torch.linspace(-.05, .05, 9).repeat(4, 1)
    weights = torch.zeros(4, dtype=torch.bfloat16)
    b = torch.tensor([[3.], [3.], [3.], [-3.]])
    out = p.dependence(weights, knots, b, .05, 8192, torch.Generator().manual_seed(92))
    assert out["analytic_latent_correlation_rms"] == pytest.approx(.9)
    for key in ("uniform", "fp32", "bf16"):
        assert .80 < out["correlated"][key]["correlation_rms"] < .96
        assert out["decorrelated"][key]["correlation_rms"] < .04
    for mode in ("correlated", "decorrelated"):
        assert out[mode]["uniform_cdf_max_error"] < .03
    null = p.dependence(weights, torch.zeros_like(knots), torch.zeros_like(b), .05, 128,
                        torch.Generator().manual_seed(19))
    assert null["correlated"] == null["decorrelated"]
    assert null["decorrelated"]["bf16"] == {"pairs": 2, "defined": 0, "correlation_rms": None}


def test_never_modify_inputs_or_use_unpaired_entries():
    q = torch.tensor([[1., 2., 4.], [4., 2., 1.]], dtype=torch.float64)
    old = q.clone()
    assert p.adjacent_correlation(q)["defined"] == 1
    assert torch.equal(q, old)
    with pytest.raises(ValueError):
        p.adjacent_correlation(q[:1])


def test_reference_and_probe_have_identical_bf16_means_on_a_tiny_controller():
    from tools.measure_conditioning import measure
    from src.distribution import Controller
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        ctrl = Controller(8, 12, 5, 4, 24).eval()
        base = (torch.randn(8, 12) * .05).bfloat16()
        prompts = {t: [(t+str(i), torch.randn(5)) for i in range(2)] for t in ("arc", "gsm8k")}
    cap = .004
    reference = measure(ctrl, base, prompts, cap, coordinates=8, grid=64)
    ix = p.stratified_coordinate_indices(base.shape, 8)
    for task, inputs in prompts.items():
        for i, (_, condition) in enumerate(inputs):
            with torch.no_grad():
                knots, _ = p.parameters(ctrl, base, condition, cap, ix)
                report = p.arithmetic(base.flatten()[ix], knots, cap, 64)
            earlier = reference["tasks"][task]["inputs"][i]
            assert report["bf16_mean_path_gap_rms"] == earlier["mean_path_gap_rms"]
            assert report["bf16_changed"]/report["cells"] == earlier["change_fraction_vs_base"]
