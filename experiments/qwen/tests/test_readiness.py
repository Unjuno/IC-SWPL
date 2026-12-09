import torch
import pytest
import json
from pathlib import Path
from src.distribution import Controller, bounded_cast, knots_from_logits, expected
from src.precision import (rounding_audit, controller_rounding_audit,
                           rounded_marginal_difference, stratified_coordinate_indices)
from src.planning import workload, PRIMARY


def test_zero_cap_preserves_fp64_exactly():
    w = torch.tensor([1.0000000000123], dtype=torch.float64)
    assert torch.equal(bounded_cast(w, torch.zeros_like(w), 0), w)


def test_initial_support_parameter():
    c = Controller(2, 3, 5, initial_support_fraction=.25)
    with torch.no_grad():
        c.net[-1].weight.zero_()
    q = knots_from_logits(c.net[-1].bias[:10], .05)
    assert torch.allclose(q[[0, -1]], torch.tensor([-.0125, .0125]), atol=1e-7)
    with pytest.raises(ValueError):
        Controller(2, 3, 5, initial_support_fraction=0)


def test_rounding_mean_is_not_rounded_mean_path():
    base = torch.tensor([1.], dtype=torch.bfloat16)
    q = torch.linspace(0, .007, 9)[None, :]
    report = rounding_audit(base, q, .01, 4096)
    assert report["rounded_mean_vs_mean_path_rms"] > .003
    assert report["max_realized_delta"] <= .01
    assert 0 < report["mean_changed_probability"] < 1
    assert report["quadrature_refinement_rms"] < .00001


def test_bf16_rounded_expectation_and_fp32_control():
    knots = torch.linspace(0, .007, 9)[None, :]
    base = torch.tensor([1.], dtype=torch.bfloat16)
    bf16 = rounding_audit(base, knots, .01, 65536)
    # At 1.0 BF16 rounds a perturbation above half an ULP (1/256) to 1+1/128.
    exact_changed = (.007 - 1/256) / .007
    exact_mean = exact_changed / 128
    assert abs(bf16["mean_changed_probability"] - exact_changed) < 2e-5
    assert abs(bf16["rounded_mean_vs_ideal_rms"] - abs(.0035 - exact_mean)) < 2e-7
    assert abs(bf16["rounded_mean_vs_mean_path_rms"] - exact_mean) < 2e-7
    assert bf16["max_realized_delta"] <= .01

    fp32 = rounding_audit(torch.tensor([1.], dtype=torch.float32), knots, .01, 65536)
    assert fp32["mean_changed_probability"] > .9999
    assert fp32["rounded_mean_vs_ideal_rms"] < 2e-9
    assert fp32["rounded_mean_vs_mean_path_rms"] < 2e-7
    assert fp32["max_realized_delta"] <= .01


def test_rounded_marginals_detect_bf16_effective_input_dependence():
    base=torch.tensor([1.],dtype=torch.bfloat16)
    unchanged=torch.zeros((1,9))
    sub_ulp=torch.linspace(0,.001,9)[None,:]
    no_effect=rounded_marginal_difference(base,unchanged,sub_ulp,.01,grid=65536)
    assert no_effect["changed_fraction"]==0
    changed=torch.linspace(0,.007,9)[None,:]
    effect=rounded_marginal_difference(base,unchanged,changed,.01,grid=65536)
    assert effect["changed_fraction"]>0
    assert effect["max_abs_effective_weight_difference"]==pytest.approx(1/128)


def test_bf16_rounding_audit_retains_coordinate_scale_heterogeneity():
    base=torch.tensor([.5,1.,2.,4.,-.5,-1.,-2.,-4.],dtype=torch.bfloat16)
    knots=torch.linspace(0,.007,9).expand(base.numel(),-1)
    report=rounding_audit(base,knots,.01,65536)
    changed=report["mean_changed_probability_by_coordinate"]
    ideal_error=report["rounded_mean_minus_ideal_by_coordinate"]
    mean_path_error=report["rounded_mean_minus_mean_path_by_coordinate"]
    assert len(changed)==len(ideal_error)==len(mean_path_error)==base.numel()
    assert max(changed)-min(changed)>.5
    assert max(ideal_error)-min(ideal_error)>.001
    assert max(abs(x) for x in mean_path_error)>.003
    assert report["max_realized_delta"]<=report["cap_abs"]


def test_bf16_rounding_quadrature_converges_for_irregular_knots():
    torch.manual_seed(20261204)
    base=(torch.randn(16)*.05).to(torch.bfloat16)
    knots=knots_from_logits(torch.randn(16,10),.0125)
    low=rounding_audit(base,knots,.0125,1024)
    medium=rounding_audit(base,knots,.0125,8192)
    reference=rounding_audit(base,knots,.0125,65536)
    error_low=torch.tensor(low["rounded_mean_minus_ideal_by_coordinate"])-torch.tensor(
        reference["rounded_mean_minus_ideal_by_coordinate"])
    error_medium=torch.tensor(medium["rounded_mean_minus_ideal_by_coordinate"])-torch.tensor(
        reference["rounded_mean_minus_ideal_by_coordinate"])
    changed_low=torch.tensor(low["mean_changed_probability_by_coordinate"])
    changed_medium=torch.tensor(medium["mean_changed_probability_by_coordinate"])
    changed_reference=torch.tensor(reference["mean_changed_probability_by_coordinate"])
    assert error_medium.square().mean().sqrt() < error_low.square().mean().sqrt()
    assert (changed_medium-changed_reference).abs().max() < (changed_low-changed_reference).abs().max()


@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float16])
def test_rounding_quadrature_promotes_low_precision_knots(input_dtype):
    base = torch.tensor([1.0, -0.5], dtype=torch.bfloat16)
    knots = torch.stack((torch.linspace(0, .007, 9), torch.linspace(-.006, .004, 9)))
    low_precision = knots.to(input_dtype)
    actual = rounding_audit(base, low_precision, .01, 65536)
    reference = rounding_audit(base, low_precision.float(), .01, 65536)
    assert actual["mean_changed_probability_by_coordinate"] == pytest.approx(
        reference["mean_changed_probability_by_coordinate"], abs=0)
    assert actual["rounded_mean_minus_ideal_by_coordinate"] == pytest.approx(
        reference["rounded_mean_minus_ideal_by_coordinate"], abs=0)
    assert actual["max_realized_delta"] <= .01


def test_fp32_audit_and_marginal_access():
    c = Controller(4, 7, 5)
    base = torch.randn(4, 7)
    h = torch.randn(5)
    q = c.marginal_knots(base, h, .05, torch.arange(base.numel()))
    assert torch.allclose(expected(q).reshape_as(base), c.delta(base, h, .05, None, mode="mean"), atol=1e-7)
    report = controller_rounding_audit(c, base, h, .05, coordinates=8, grid=128)
    assert report["coordinates"] == 8 and report["rounded_mean_vs_mean_path_rms"] < 1e-6
    assert report["max_realized_delta"] <= .05
    assert len(set(report["coordinate_indices_flat"]))==8
    assert report["coordinate_rows_cols"]==[[i//7,i%7] for i in report["coordinate_indices_flat"]]


def test_rounding_audit_samples_rows_and_spreads_across_columns():
    shape=(1024,3072)
    a=stratified_coordinate_indices(shape,128)
    b=stratified_coordinate_indices(shape,128)
    assert torch.equal(a,b)
    rows=(a//shape[1]).tolist()
    cols=(a%shape[1]).tolist()
    assert len(set(a.tolist()))==128
    assert len(set(rows))==128
    assert len(set(cols))==128
    assert min(rows)==shape[0]//(2*len(rows))
    assert max(rows)>shape[0]*.99
    assert max(cols)-min(cols)>3000
    dense=stratified_coordinate_indices((4,7),28)
    assert len(set(dense.tolist()))==28


def test_stratified_coordinate_indices_cover_rectangular_shape_boundaries():
    for rows in range(1, 13):
        for cols in range(1, 13):
            for requested in {1, max(1, rows*cols//2), rows*cols}:
                indices = stratified_coordinate_indices((rows, cols), requested)
                count = min(requested, rows*cols)
                assert indices.numel() == count
                assert indices.unique().numel() == count
                assert int(indices.min()) >= 0
                assert int(indices.max()) < rows*cols
                if count >= rows:
                    row_counts = torch.bincount(indices//cols, minlength=rows)
                    assert int(row_counts.max()-row_counts.min()) <= 1
                if count >= cols:
                    col_counts = torch.bincount(indices%cols, minlength=cols)
                    assert int(col_counts.max()-col_counts.min()) <= 1


def configuration(stage="dev"):
    return {"stage": stage, "arms": PRIMARY + ["lora", "sft"], "seeds": [101, 102, 103],
            "dev_per_task": 32, "steps": 10, "grad_accum": 4, "draws": 2,
            "max_new_tokens": 32, "shape": [1024, 3072], "chunk": 65536, "copula_dim": 4}


def test_minimal_workload_and_budget():
    cfg = {**configuration(), "max_job_seconds":2700}
    result = workload(cfg, PRIMARY, [101], train_step_seconds=2, eval_draw_seconds=.5, hourly_usd=1, max_hours=.01)
    assert result["totals"]["optimizer_updates"] == 10
    assert result["totals"]["training_micro_forwards"] == 40
    assert result["totals"]["eval_requests"] == 384
    assert result["totals"]["generation_forward_calls_upper"] == 12288
    assert result["totals"]["nll_extra_forwards_upper"] == 0
    with pytest.raises(ValueError,match="compute_nll must be boolean"):
        workload({**cfg,"compute_nll":"false"},PRIMARY,[101])
    cfg_with_nll={**cfg,"compute_nll":True}
    nll_result=workload(cfg_with_nll,PRIMARY,[101])
    assert nll_result["totals"]["nll_extra_forwards_upper"] == 384
    assert any("included by compute_nll=True" in note for note in nll_result["notes"])
    assert result["time_budget_check"] == "OVER_ESTIMATE"
    assert result["estimated_serial_hours"] == pytest.approx(212 / 3600)
    assert result["cooperative_deadline_reservations"]=={
        "max_job_seconds_each":2700,
        "training_job_reservation_seconds":2700,
        "evaluation_process_reservation_seconds":10800}
    assert any("not measured runtime" in note for note in result["notes"])
    assert any("per-update metrics fsync and checkpoint writes" in note for note in result["notes"])
    assert any("per-job overhead" in note for note in result["notes"])
    with pytest.raises(ValueError,match="max_job_seconds"):
        workload({**cfg,"max_job_seconds":0},PRIMARY,[101])


def test_confirm_count_without_opening_data():
    c = configuration("confirm")
    c.update(seeds=list(range(20)), draws=16, steps=1000, grad_accum=16)
    with pytest.raises(ValueError):
        workload(c, PRIMARY)
    result = workload(c, PRIMARY, test_examples=2491, max_hours=1)
    assert result["totals"]["eval_requests"] == 1693880
    assert result["totals"]["training_micro_forwards"] == 320000
    assert result["time_budget_check"] == "UNCERTAIN"
    assert result["estimated_serial_hours"] is None
    assert result["cooperative_deadline_reservations"]["training_job_reservation_seconds"] is None
    with pytest.raises(ValueError):
        workload(c, PRIMARY, [0, 0], test_examples=2491)


def test_confirmation_seed_count_is_fixed_by_plan_not_hardcoded_to_twenty(tmp_path):
    from src.run import read_config
    config_path = Path(__file__).parents[1] / "configs" / "f5.template.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["seeds"] = [1001, 1002, 1003]
    config["minimum_decision_seeds"] = 3
    candidate = tmp_path / "confirm.json"
    candidate.write_text(json.dumps(config), encoding="utf-8")
    assert len(read_config(candidate)["seeds"]) == 3

    config["seeds"] = [1001]
    candidate.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="at least two prespecified seeds"):
        read_config(candidate)


def test_frozen_linear_actual_backward_and_restore():
    from src.distribution import BoundLinear
    torch.manual_seed(17)
    base = torch.nn.Linear(5, 4, bias=False).requires_grad_(False)
    wrapper = BoundLinear(base)
    controller = Controller(4, 5, 3, chunk=6)
    weight_before = base.weight.detach().clone()
    prompt = torch.tensor([.1, .2, -.1])
    features = torch.randn(2, 5)
    target = torch.tensor([1, 3])
    eff = controller.effective(base.weight, prompt, .05, torch.Generator().manual_seed(91))
    with wrapper.bind(eff):
        logits = wrapper(features)
        assert torch.equal(logits, torch.nn.functional.linear(features, eff))
        torch.nn.functional.cross_entropy(logits, target).backward()
    assert base.weight.grad is None and torch.equal(base.weight, weight_before)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in controller.parameters())
    assert sum(p.grad.abs().sum() for p in controller.parameters()) > 0
    assert wrapper._effective is None and wrapper.bind_count == 1
    restored = Controller(4, 5, 3, chunk=6)
    restored.load_state_dict(controller.state_dict())
    out = restored.effective(base.weight, prompt, .05, torch.Generator().manual_seed(91))
    assert torch.equal(eff, out)
