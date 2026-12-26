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
