"""Analytic and invariance checks on synthetic input-condition diagnostics."""
import pytest
import torch
from tools.measure_conditioning import latent_correlations, measure, parameters
from src.distribution import Controller
from src.precision import rounded_marginal_difference, stratified_coordinate_indices


def test_latent_pair_correlations():
    b = torch.tensor([[1., 0.], [0., 1.], [-1., 0.]])
    assert torch.allclose(latent_correlations(b), torch.tensor([0., -.5, 0.]))
    assert torch.equal(latent_correlations(torch.zeros_like(b)), torch.zeros(3))
    assert torch.equal(latent_correlations(b), latent_correlations(-b))


def test_measured_changes_match_the_existing_coupled_grid_audit():
    torch.manual_seed(13)
    controller = Controller(4, 5, 4, d=4, chunk=3).eval()
    base = torch.linspace(-.1, .1, 20).reshape(4, 5).bfloat16()
    a, b = torch.zeros(4), torch.ones(4) * 3
    inputs = {"arc": [("A", a), ("B", a)], "gsm8k": [("C", a), ("D", b)]}
    result = measure(controller, base, inputs, .05, coordinates=6, grid=128)
    ix = stratified_coordinate_indices(base.shape, 6)
    left = controller.marginal_knots(base, a, .05, ix)
    right = controller.marginal_knots(base, b, .05, ix)
    assert torch.equal(parameters(controller, base, a, .05, ix)[0], left)
    ref = rounded_marginal_difference(base.flatten()[ix], left, right, .05, grid=128)
    same, different = [result["tasks"][task]["means"] for task in ("arc", "gsm8k")]
    assert same["matched_quantile_changed_fraction"] == 0 and same["latent_correlation_rms_difference"] == 0
    assert 0 < different["matched_quantile_changed_fraction"] == pytest.approx(ref["changed_fraction"])
    assert different["knot_rms_difference"] > 0 and different["latent_correlation_rms_difference"] > 0
    with pytest.raises(ValueError, match="complete pairs"):
        measure(controller, base, {**inputs, "arc": [("A", a)]}, .05, coordinates=6, grid=128)


def test_constant_distribution_mean_gap_and_cap():
    controller = Controller(3, 3, 3, d=4).eval()
    with torch.no_grad():
        for p in controller.parameters():
            p.zero_()
    base = torch.ones(3, 3, dtype=torch.bfloat16)
    data = {t: [(t + "0", torch.zeros(3)), (t + "1", torch.ones(3))] for t in ("arc", "gsm8k")}
    output = measure(controller, base, data, .0001, coordinates=4, grid=64)
    for task in output["tasks"].values():
        means = task["means"]
        assert all(means[k] == 0. for k in (
            "change_fraction_vs_base", "perturbation_rms", "latent_correlation_rms",
            "mean_path_gap_rms", "mean_grid_refinement_rms", "matched_quantile_changed_fraction"))
    with pytest.raises(ValueError, match="CPU BF16"):
        measure(controller, base.float(), data, .05, coordinates=4, grid=64)
