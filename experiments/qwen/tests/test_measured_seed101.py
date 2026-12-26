"""Recheck the published measurements without model weights, a GPU or a network."""
import json
from statistics import fmean

import pytest

from src.data import digest, read_json
from src.run import metrics_chain_digest
from tools.plot_training import ROOT, STUDY, traces, training_figure
from tools.record_training_arm import validate_log_fields


def test_measured_seed_101_matches_release_figure_and_restored_checkpoints():
    values = traces(STUDY)
    assert values[0][0]["arm"] == "swpl_corr"
    assert (ROOT / "figures/training.svg").read_text(encoding="utf-8") == training_figure(values)
    base = read_json(ROOT / "smoke/summary.json")["base_sha"]
    cfg = read_json(ROOT.parents[1] / "configs/f3.optimized.t4-r15.json")
    first = read_json(STUDY / "first_update_restore.json")
    replay = read_json(STUDY / "training_input_replay.json")
    assert replay["training_file_sha256"] == read_json(ROOT / "manifest.json")["files"]["train"]
    assert replay["rows_checked"] == 1536 and replay["prompt_invariant_to_target_and_mask_verified"] is True
    assert replay["max_full_tokens"] <= cfg["max_tokens"] and replay["config_sha256"] == digest(cfg)
    assert [c["seed"] for c in replay["expected_schedules"]] == cfg["seeds"]
    schedule = replay["expected_schedules"][0]
    assert schedule["eos_tokens"] == cfg["steps"] * cfg["grad_accum"]
    counts = [(int(k), v) for s in schedule["tasks"].values() for k, v in s["target_length_counts"].items()]
    assert sum(n * count for n, count in counts) == schedule["target_tokens"]
    assert sum(count for n, count in counts) == schedule["eos_tokens"]
    assert sum(count / n for n, count in counts) / schedule["presentations"] == pytest.approx(
        schedule["eos_fraction_of_loss_coefficients"])
    for row, losses in values:
        report = row["checkpoint_report"]
        root = STUDY / row["arm"]
        stream = (root / "events.jsonl").read_bytes()
        data = (root / "train_metrics.jsonl").read_bytes()
        validate_log_fields(stream, data)
        assert report["commit"] == first["commit"] == "4266a0b0c67091b934c396e0e082e80ecac269d1"
        assert report["code_tree_sha"] == first["code_tree_sha"]
        assert row["base_sha"] == base and row["seed_audit_included"] is row["shutdown_authorized"] is False
        assert report["config_sha"] == digest(cfg) and not report["watcher_incidents"]
        assert row["updates"] == cfg["steps"] and row["micro_forwards"] == cfg["steps"]*cfg["grad_accum"]
        assert row["first_window_loss"] == pytest.approx(fmean(losses[:10]))
        assert row["last_window_loss"] == pytest.approx(fmean(losses[-10:]))
        assert sum(row["update_seconds"]) <= row["process_seconds"] <= cfg["max_job_seconds"]
        assert row["update_with_save_seconds"]["p95_nearest_rank"] == sorted(row["update_seconds"])[94]
        assert row["parameters"]["trainable_parameters"] == row["parameters"]["additional_parameters"]
        assert row["parameters"]["base_parameters"] == 4_022_468_096
        logs = [json.loads(line) for line in data.splitlines()]
        counter_sha = digest([(v["target_tokens"], v["length_skips"]) for v in logs])
        assert counter_sha == row["token_skip_counter_sha256"] == schedule["token_skip_counter_sha256"]
        assert row["target_tokens"] == schedule["target_tokens"] and row["length_skips"] == schedule["length_skips"]
        events = [json.loads(line) for line in stream.splitlines()]
        published = {e["step"]: e for e in events if "generation" in e}
        transfers = [e for e in events if "archive_sha256" in e]
        assert len(published) == report["checkpoint_observations"]
        assert transfers[-1]["event"] == "terminal_copy_available" and transfers[-1]["status"] == "complete"
        assert report["copies"][0]["step"] == 0 and report["copies"][-1]["step"] == 100
        lines = data.splitlines(keepends=True)
        for saved, event in zip(report["copies"], transfers, strict=True):
            step = saved["step"]
            assert saved["cpu_state_restore"] == "passed" and saved["cuda_rng"] == "stored_only"
            assert saved["arm"] == row["arm"] and saved["base_sha"] == base
            assert saved["step"] == event["step"] and saved["archive_sha256"] == event["archive_sha256"]
            assert saved["generation_sha256"] == published[step]["sha256"]
            assert saved["metrics_sha256"] == metrics_chain_digest(b"".join(lines[:step]))
            assert saved["last_update"] == (json.loads(lines[step-1]) if step else None)
