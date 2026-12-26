from copy import deepcopy

import pytest

from tools import cost_r15 as costs
from src.data import digest, read_json
from src.planning import PRIMARY, STOCHASTIC


def fixture():
    cfg = read_json(costs.CFG)
    common = {"base_sha": "1"*64, "commit": "a"*40, "code_tree_sha": "b"*64,
              "config_sha": digest(cfg)}
    train = {**common, "seed": 101, "scope": "R15_NORMAL_TRAINING_RESOURCES", "arms": []}
    panel = {"scope": "DEVELOPMENT_SUBSET_ONLY", "paired": {"seeds": [101], "provenance": common},
             "requests": 640, "examples": 32, "arms": []}
    responses = {"scope": panel["scope"], "provenance": common, "seed": 101, "requests": 640,
                 "logs": {}, "by_task": {t: {} for t in costs.COUNTS}}
    for arm in cfg["arms"]:
        if arm == "sft":
            continue
        n = 4 if arm in STOCHASTIC else 1
        controller = None if arm == "frozen" else digest("swpl_corr" if arm in PRIMARY[2:] else arm)
        if arm not in ["frozen", *PRIMARY[2:]]:
            train["arms"].append({"arm": arm, "updates": 100, "process_seconds": 1020,
                "micro_forwards": 1600, "update_with_save_seconds": {"mean": 10},
                "controller_sha256": controller, "checkpoint_report": {"terminal_copy_verified": True}})
        panel["arms"].append({"arm": arm, "controller_sha": controller, "seed": 101, "dtype": cfg["dtype"],
                              "log_sha256": digest(arm), "request_count": 32*n, "total_seconds": 32*n*2 + 5})
        responses["logs"][arm] = digest(arm)
        for t in costs.COUNTS:
            time = {"requests": 16*n, "mean": 1 if t == "arc" else 3}
            responses["by_task"][t][arm] = {"timing": {"evaluation_request_seconds": time}}
    responses["score_report_sha256"] = digest(panel)
    return train, panel, responses


def test_sft_weights_alone_exceed_observed_t4():
    out = costs.sft_floor()
    assert out["fp32_weights_bytes"] == 16089872384 > out["available_device_bytes"]
    assert out["fp32_weights_gradients_and_two_adam_moments_bytes"] == 64359489536
    assert out["fp32_weights_fit"] is False


def test_counts_task_mix_setup_and_separate_billing():
    result = costs.resources(*fixture(), 1.32)
    assert result["status"] == "NOT_APPROVED"
    assert result["reference_counts_only"]["counts"]["eval_requests"] == 1693880
    assert result["scenarios"][0]["planned_counts"]["eval_requests"] == 1693880
    for s in result["scenarios"]:
        k, u, d = (s[x] for x in ("seeds", "updates_per_seed", "draws"))
        assert s["planned_counts"]["eval_requests"] == k*(2*d+2)*2491
        assert s["planned_counts"]["training_micro_forwards"] == k*u*16
        assert s["training_gpu_hours"] == pytest.approx(k*(u*10+20)/3600)
        assert s["training_cu_at_constant_rate"] == pytest.approx(s["training_gpu_hours"] * 1.32)
        assert s["local_request_hours"] == pytest.approx(k*(2*d+2)*(1172+3*1319)/3600)
        assert s["local_serial_hours"] == pytest.approx(s["local_request_hours"]+k*4*32*5/3600)
    assert result["scenarios"][-1]["can_estimate_draw_component"] is False


def test_reject_substitution_or_stale_report():
    train, panel, diagnostics = fixture()
    for key in ("commit", "code_tree_sha", "base_sha"):
        with pytest.raises(ValueError):
            costs.resources({**train, key: "wrong"}, panel, diagnostics, 1)
    bad = deepcopy(panel)
    bad["arms"][1]["controller_sha"] = None
    with pytest.raises(ValueError, match="mismatched evaluation"):
        costs.resources(train, bad, {**diagnostics, "score_report_sha256": digest(bad)}, 1)
    with pytest.raises(ValueError):
        costs.resources(train, panel, {**diagnostics, "score_report_sha256": "stale"}, 1)
    with pytest.raises(ValueError):
        costs.resources(train, panel, diagnostics, float("nan"))
