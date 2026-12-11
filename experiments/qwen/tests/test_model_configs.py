import json
import re
from pathlib import Path


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_qwen3_4b_configs_pin_repository_revision_and_target_matrix():
    names = (
        "f0.4b.json",
        "f0.fp32.4b.json",
        "f3.minimum.4b.json",
        "f3.minimum.fp32.4b.json",
        "f3.4b.json",
        "f3.fp32.4b.json",
    )
    revisions = set()
    for name in names:
        config = json.loads((CONFIG_DIR / name).read_text(encoding="utf-8"))
        assert config["model"]["id"] == "Qwen/Qwen3-4B"
        assert config["tokenizer"]["id"] == "Qwen/Qwen3-4B"
        assert re.fullmatch(r"[0-9a-f]{40}", config["model"]["revision"])
        assert config["tokenizer"]["revision"] == config["model"]["revision"]
        revisions.add(config["model"]["revision"])
        assert config["layer"] == 14
        assert config["shape"] == [2560, 9728]
        assert config["dtype"] == ("float32" if ".fp32." in name else "bfloat16")
    assert revisions == {"1cfa9a7208912126459214e8b04321603b3df60c"}


def test_original_qwen3_06b_configs_remain_unchanged():
    config = json.loads((CONFIG_DIR / "f3.minimum.json").read_text(encoding="utf-8"))
    assert config["model"]["id"] == "Qwen/Qwen3-0.6B"
    assert config["shape"] == [1024, 3072]
    assert config["steps"] == 10


def test_static_qwen3_4b_plan_matches_configs_and_marks_unmeasured_rates():
    plan_path = CONFIG_DIR.parent / "plans/qwen3-4b-static-plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["model"]["target_elements"] == 2560 * 9728
    assert plan["model"]["target_element_ratio_to_qwen3_0_6b"] == 2560 * 9728 / (1024 * 3072)
    minimum = plan["plans"]["minimum"]["plan"]
    normal = plan["plans"]["normal_development"]["plan"]
    assert minimum["totals"]["optimizer_updates"] == 10
    assert minimum["totals"]["training_micro_forwards"] == 40
    assert minimum["totals"]["eval_requests"] == 384
    assert minimum["cooperative_deadline_reservations"]["training_job_reservation_seconds"] == 2700
    assert minimum["cooperative_deadline_reservations"]["evaluation_process_reservation_seconds"] == 10800
    assert normal["totals"]["optimizer_updates"] == 1500
    assert normal["totals"]["training_micro_forwards"] == 24000
    assert normal["totals"]["eval_requests"] == 15360
    assert normal["cooperative_deadline_reservations"]["training_job_reservation_seconds"] == 108000
    assert normal["cooperative_deadline_reservations"]["evaluation_process_reservation_seconds"] == 64800
    assert plan["plans"]["minimum"]["plan"]["estimated_serial_hours"] is None
    assert plan["plans"]["normal_development"]["plan"]["estimated_compute_usd"] is None
    scope = plan["historical_scope_plan"]
    gpu_jobs = (scope["jobs"]["f1_smoke"] + scope["jobs"]["minimum_profile"]
                + scope["jobs"]["normal_f3_profile"] + scope["jobs"]["minimum_10_update_train"])
    local_eval = scope["jobs"]["local_eval_four_process_deadline_reservations"]
    assert gpu_jobs == scope["colab_gpu_job_deadline_seconds"] == 9000
    assert (scope["colab_gpu_job_deadline_seconds"]
            + scope["colab_setup_download_and_overrun_allowance_seconds"]
            + scope["shutdown_audit_reserve_seconds"] == scope["colab_runtime_total_seconds"])
    assert local_eval == minimum["cooperative_deadline_reservations"]["evaluation_process_reservation_seconds"] == 10800
    assert (scope["jobs"]["minimum_10_update_train"] + local_eval
            == scope["minimum_training_plus_four_local_eval_deadline_reservations_seconds"] == 13500)
    assert (gpu_jobs + local_eval
            == scope["all_gpu_jobs_plus_local_eval_reservations_if_serialized_seconds"] == 19800)
    assert scope["colab_runtime_unallocated_after_gpu_jobs_and_shutdown_seconds"] == 11700
    assert scope["local_evaluation_is_outside_colab_runtime_budget"] is True
