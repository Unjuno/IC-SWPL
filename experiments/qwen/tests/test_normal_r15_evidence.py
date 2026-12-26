"""Validate the checked-in observations offline, independently of the GPU session."""
from collections import Counter
from pathlib import Path

from src.data import read_json
from src.profiling import validate_f1_artifacts


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
R15 = RESULTS / "normal_t4_emulated_r15"


def test_allocation_attempts_are_separate_from_confirmed_devices():
    audit = read_json(R15 / "allocation.json")
    counts = Counter()
    for window in audit["windows"]:
        rows = window["attempts"]
        assert [r["attempt"] for r in rows] == list(range(1, len(rows) + 1))
        counts.update(r["outcome"] for r in rows)
        if window["last_event"] == "allocation_request_uncertain":
            after = window["reconciliation"]
            assert after["own_session_persisted"] is False
            assert after["active_assignments"] == after["account_rate_cu_per_hour"] == 0
    assert counts == audit["counts"] and counts["allocated_cli_ready"] == 1
    assert audit["windows"][-1]["requested_gpu"] == "T4"
    assert audit["windows"][-1]["last_event"] == "allocated_cli_ready"


def test_r15_matches_the_local_weights_and_development_partitions():
    local = read_json(RESULTS / "qwen3-4b-local-verification-2026-12-26.json")
    pinned = read_json(RESULTS / "qwen3-4b-r7-minimum-local-eval-2026-12-12" / "model_receipt.json")
    remote = read_json(R15 / "model_receipt.json")
    assert remote["status"] == "verified"
    assert remote["files"] == pinned["files"]
    assert remote["snapshot_bytes"] == sum(f["bytes"] for f in pinned["files"].values())
    for key in ("repo_id", "revision", "shards", "weight_index_sha256"):
        assert remote[key] == local["weights"][key]
    assert sum(s["tensor_count"] for s in remote["shards"]) == local["weights"]["tensor_count"]
    assert read_json(R15 / "manifest.json") == local["normal_data"]["manifest"]
    assert read_json(R15 / "dedup_audit.json")["train_dev_pairs"] == []


def test_r15_gpu_smoke_and_independent_cpu_base_hash():
    preflight = read_json(R15 / "preflight.json")
    assert preflight["state"] == "passed" and preflight["report"]["cuda_kernel_smoke"] == "pass"
    runtime = read_json(R15 / "colab_environment.json")["runtime"]
    assert runtime["gpu"] == "Tesla T4" and runtime["bf16_native_supported"] is False
    assert runtime["git_commit"] == preflight["commit"] == read_json(R15 / "model_receipt.json")["commit"]
    config = read_json(ROOT / "configs" / "f3.4b.json")
    env = read_json(R15 / "smoke" / "environment.json")
    record = validate_f1_artifacts(R15 / "smoke", config, runtime["git_commit"], env["code_tree_sha"], 101)
    assert env["gpu"] == runtime["gpu"] and env["device"] == "cuda"
    probe = read_json(RESULTS / "qwen3-4b-local-batch-probe-2026-12-26" / "probe.json")
    assert record["base_sha"] == probe["base_before"] == probe["base_after"]
    watcher = read_json(R15 / "f1_watch.json")
    assert watcher["state"] == "complete" and watcher["command_exit_code"] == 0
    assert watcher["elapsed_seconds"] <= watcher["deadline_seconds"]
    memory = read_json(R15 / "smoke" / "resource_metrics.json")
    assert 0 < memory["peak_cuda_allocated_bytes"] <= memory["peak_cuda_reserved_bytes"] <= env["vram_bytes"]



def test_archived_t4_review_is_self_consistent_and_requires_reprofiling_after_scope_change():
    import pytest
    from src.profiling import validate_profile_decision
    from src.approval_budget import check_normal_training_limits
    from src.data import digest
    from src.matrix import validate_training_evidence
    from src.profiling import same_profile_hardware
    from src.run import read_config

    profile_path = R15 / "profile_results.json"
    decision_path = ROOT / "configs" / "optimization_decision.t4-r15.json"
    cfg = read_config(ROOT / "configs" / "f3.optimized.t4-r15.json")
    base = read_config(ROOT / "configs" / "f3.4b.json")
    assert {k for k in cfg if cfg[k] != base[k]} <= {
        "chunk", "recompute", "optimizer_backend", "attention_backend", "max_job_seconds"}
    profile = read_json(profile_path)
    env = read_json(R15 / "environment.json")
    smoke = validate_f1_artifacts(R15 / "smoke", base, env["git_commit"], env["code_tree_sha"], 101)
    same_profile_hardware(smoke["environment"], env)
    inputs = read_json(R15 / "profile_inputs.json")
    assert inputs == profile["profile_inputs"]
    assert inputs["f1_run_sha256"] == smoke["run_sha256"]
    assert inputs["f1_summary_sha256"] == smoke["summary_sha256"]
    assert inputs["f1_base_sha"] == profile["model_base_sha"] == smoke["base_sha"]
    assert inputs["data_manifest_sha"] == digest(read_json(R15 / "manifest.json"))
    assert inputs["split"] == "train" and len(set(inputs["row_ids"])) == 16
    assert inputs["official_test_read"] is False and inputs["task_scores_computed"] is False
    assert profile["provenance"]["git_commit"] == env["git_commit"]
    assert profile["provenance"]["config_sha"] == digest(base)
    assert read_json(R15 / "status.json")["state"] == "complete"
    watch = read_json(R15 / "profile_watch.json")
    assert watch["state"] == "complete" and watch["command_exit_code"] == 0
    assert watch["elapsed_seconds"] <= watch["deadline_seconds"] == 3600
    budget = read_json(R15 / "budget_audit.json")
    assert [job["approval_job"] for job in budget["jobs"]] == ["f1_smoke", "f3_profile"]
    assert not budget["failed_jobs"] and all(job["status"] == "complete" for job in budget["jobs"])
    assert not any(budget[k] for k in ("command_budget_exceeded", "work_budget_exceeded", "total_scope_exceeded"))
    check_normal_training_limits("normal_f3_seed_t4_101", 101, cfg, 58500, 49500)
    assert profile["provenance"]["training_code_sha"] == "5167b0d2c0d9c8ce2ab35ed2b5b562819f5e93b4c93c4a13fe8545288245cb47"
    decision = read_json(decision_path)
    validate_profile_decision(profile, decision)
    for key in ("chunk", "recompute", "optimizer_backend", "attention_backend"):
        assert cfg[key] == decision["selected_" + key]
    # The new budget and command checks are part of the execution fingerprint.
    # Old measurements remain evidence for R15 only.
    with pytest.raises(ValueError, match="profiled training implementation"):
        validate_training_evidence(cfg, R15, profile_path, decision_path)
    notebook = read_json(ROOT.parents[1] / "notebooks" / "06_normal_development.ipynb")
    selection = "".join(notebook["cells"][3]["source"])
    for name in ("normal_t4_emulated_r15/profile_results.json", "f3.optimized.t4-r15.json", decision_path.name):
        assert selection.count(name) == 1


def test_first_two_copies_are_still_intermediate_and_start_from_profiled_weights():
    from src.data import digest, read_jsonl
    from src.run import file_sha

    directory = R15 / "seed_101"
    receipt = read_json(directory / "first_update_restore.json")
    events = directory / "first_update_events.jsonl"
    assert file_sha(events) == receipt["watcher_log_sha256"]
    assert receipt["config_sha"] == digest(read_json(ROOT / "configs" / "f3.optimized.t4-r15.json"))
    assert (receipt["arm"], receipt["seed"]) == ("swpl_corr", 101)
    assert not receipt["shutdown_authorized"] and not receipt["terminal_copy_verified"]
    profile = read_json(R15 / "profile_results.json")
    initial, first = receipt["copies"]
    assert initial["step"] == 0 and first["step"] == 1
    assert initial["controller_sha256"] == profile["controller_initial_sha"]
    assert first["change_from_initial"]["numel"] == 90782
    assert first["cursor"] == 16 and first["last_update"]["target_tokens"] == first["tokens"]
    assert first["adamw_parameter_states"] == 8
    rows = read_jsonl(events)
    for saved, observed, copied in zip(receipt["copies"], rows[::2], rows[1::2], strict=True):
        assert observed["event"] == "checkpoint_published" and copied["event"] == "interim_copy_available"
        assert saved["base_sha"] == profile["model_base_sha"]
        assert saved["generation_sha256"] == observed["sha256"]
        assert saved["archive_sha256"] == copied["archive_sha256"]
        assert saved["cpu_state_restore"] == "passed" and saved["cuda_rng"] == "stored_only"


def test_baseline_raw_panel_and_parser_counts_are_preserved():
    from src.data import digest, read_jsonl
    from src.run import file_sha

    scope = R15 / "panel32/baseline"
    folder = scope / "panel/frozen_101"
    record, = read_json(scope / "scores.json")
    plan = read_json(R15 / "local_panel_plan.json")
    assert plan == read_json(scope / "panel.json") == read_json(folder / "panel.json")
    assert digest(plan) == record["panel_sha256"]
    assert record["base_sha"] == record["evaluation_base_sha"] == read_json(R15 / "smoke/summary.json")["base_sha"]
    assert record["commit"] == read_json(R15 / "seed_101/first_update_restore.json")["commit"]
    receipt = read_json(scope / "file_receipts.json")
    for key, entry in receipt.items():
        assert file_sha(scope / key) == entry["published_sha256"]
        if not entry["path_fields_replaced"]:
            assert entry["published_sha256"] == entry["original_sha256"]
    raw = folder / "eval_items.jsonl"
    items = read_jsonl(raw)
    assert file_sha(raw) == record["log_sha256"] == read_json(folder / "summary.json")["eval_items_sha256"]
    assert [(item["id"], item["draw"]) for item in items] == [(key, 0) for key in plan["ordered_ids"]]
    assert len(items) == record["request_count"] == 32
    assert not any(item["length_failure"] for item in items)
    assert sum(item["success"] for item in items) == 12
    assert sum(item["generation_forward_calls"] == plan["max_new_tokens"] for item in items) == 5
    assert record["macro_accuracy"] == {"protocol": 0., "recorded": .375, "markdown_sensitivity": .5625}


def test_frozen_format_diagnostic_has_disjoint_ids_and_paired_raw_logs():
    from src.data import digest, read_jsonl
    from src.run import file_sha
    from tools.plot_format_pairs import figure

    study = R15 / "remaining_format"
    plan = read_json(R15 / "remaining_format_plan.json")
    result = read_json(study / "transitions.json")
    assert result["plan_sha256"] == digest(plan)
    ids = plan["ordered_ids"]
    old = RESULTS / "qwen3-4b-r7-minimum-local-eval-2026-12-12/arms/frozen_101/eval_items.jsonl"
    assert len(set(ids)) == len(ids) == 169
    assert set(ids).isdisjoint(read_json(R15 / "local_panel_plan.json")["ordered_ids"])
    assert set(ids).isdisjoint(row["id"] for row in read_jsonl(old))
    receipt = read_json(study / "file_receipts.json")
    for key, entry in receipt.items():
        assert file_sha(study / key) == entry["published_sha256"]
        if not entry["path_fields_replaced"]:
            assert entry["published_sha256"] == entry["original_sha256"]

    for variant, record in zip(("original", "reminder"), result["conditions"], strict=True):
        scope = study / variant
        folder = scope / "panel/frozen_101"
        raw = folder / "eval_items.jsonl"
        rows = read_jsonl(raw)
        assert record["variant"] == variant
        assert read_json(scope / "panel.json") == read_json(folder / "panel.json") == dict(plan, variant=variant)
        assert record["commit"] == read_json(folder / "run.json")["git_commit"]
        assert file_sha(raw) == record["log_sha256"] == read_json(folder / "summary.json")["eval_items_sha256"]
        assert [(r["id"], r["draw"]) for r in rows] == [(i, 0) for i in ids]
        assert Counter(r["task"] for r in rows) == plan["counts"]
        for task, stats in record["tasks"].items():
            group = [r for r in rows if r["task"] == task]
            assert stats["draws"] == len(group)
            assert stats["recorded"]["correct"] == sum(r["success"] for r in group)
            assert stats["at_token_limit"] == sum(r["generation_forward_calls"] == plan["max_new_tokens"] for r in group)
            assert stats["input_length_failures"] == sum(r["length_failure"] for r in group)
    saved = R15 / "figures/remaining_format.svg"
    assert saved.read_text(encoding="utf-8") == figure(result)
