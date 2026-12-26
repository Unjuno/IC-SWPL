"""No model, benchmark download or device required for the panel integration tests."""
import argparse
import json
from pathlib import Path

import pytest

from src.data import digest, read_json, write_json
from tools import normal_panel as panel


def test_selection_is_order_and_reference_blind():
    rows = [dict(id=f"{t}:{i}", task=t) for t in panel.TASKS for i in range(128)]
    other = [{**row, "prompt": "changed", "reference": str(i)} for i, row in enumerate(rows[::-1])]
    assert [r["id"] for r in panel.choose(rows)] == [r["id"] for r in panel.choose(other)]
    assert [r["task"] for r in panel.choose(rows)] == list(panel.TASKS) * 16
    with pytest.raises(ValueError):
        panel.choose(rows[:-1])
    with pytest.raises(ValueError):
        panel.choose(rows[:-1] + [rows[-2]])


def test_plan_is_fixed_before_generation():
    plan = read_json(panel.PLAN)
    assert digest(plan) == "3f4562d782c73cf86c52868dfce5821180dbdc3b5152502a4f8ee5c0cb04027c"
    assert len(set(plan["ordered_ids"])) == 32
    assert plan["requests_with_one_seed"] == 640
    assert plan["dev_sha256"] == read_json(panel.EVIDENCE / "manifest.json")["files"]["dev"]
    assert {arm for arm, draws in plan["draws_per_example"].items() if draws == 4} == panel.STOCHASTIC


def setup(tmp_path, monkeypatch, methods, missing=False):
    # Use the actual job guard, persistent budget ledger, metadata and row validator.
    # Only model work, fixture inputs, source checkout and artifact paths are stand-ins.
    plan = read_json(panel.PLAN)
    cfg = panel.run.read_config(panel.Q / "configs" / "f3.4b.json")
    cfg["max_job_seconds"] = 9900
    data = tmp_path / "data"
    write_json(data / "manifest.json", read_json(panel.EVIDENCE / "manifest.json"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(panel.run, "require_clean_checkout", lambda: "a" * 40)
    monkeypatch.setattr(panel.run, "git_head", lambda: "a" * 40)
    monkeypatch.setattr(panel.run, "code_tree_sha", lambda: "f" * 64)
    monkeypatch.setattr(panel.run, "read_config", lambda _: cfg)
    fixtures = [{"id": key, "task": key.split(":")[0], "labels": ["A", "B"],
                 "reference": "A" if key.startswith("arc:") else "23"} for key in plan["ordered_ids"]]
    monkeypatch.setattr(panel, "panel", lambda *_: (plan, fixtures))
    monkeypatch.setattr(panel, "approved_sources", lambda *_, **kw: {a: a for a in panel.budget.NORMAL_F3_ARMS})
    base = read_json(panel.EVIDENCE / "smoke" / "summary.json")["base_sha"]

    def generate(args, config, out):
        assert args.device == "cpu" and args.split == "dev" and args.evaluation_dtype == "bfloat16"
        if args.arm in ("swpl_corr_mean_eval", "swpl_corr_ind_eval"):
            assert args.checkpoint == "swpl_corr"
        pairs = [{"id": r["id"], "draw": i, "task": r["task"], "answer": r["reference"],
                  "success": True, "request_fits": True, "length_failure": False,
                  "generation_forward_calls": 1} for r in args._shared_rows
                 for i in range(config["draws"] if args.arm in panel.STOCHASTIC else 1)]
        if missing:
            pairs[0] = pairs[1]
        log = out / "eval_items.jsonl"
        log.write_text("".join(json.dumps(row) + "\n" for row in pairs), encoding="utf-8")
        write_json(out / "environment.json", {"device": "cpu", "torch_num_threads": 4})
        write_json(out / "parameter_counts.json", {"additional_parameters": 0})
        write_json(out / "summary.json", dict(examples=len(args._shared_rows), draws=len(pairs), base_sha=base,
            task_accuracy={"arc": 1, "gsm8k": 1}, evaluation_total_seconds=1.5,
            evaluation_loop_mean_seconds_per_request=.01,
            checkpoint_artifact_sha=None if args.arm == "frozen" else "b"*64,
            evaluation_base_sha=base, eval_items_sha256=panel.run.file_sha(log), evaluation_dtype="bfloat16"))

    monkeypatch.setattr(panel.run, "evaluate", generate)
    return argparse.Namespace(execute=True, approval_reference="unit-test", out=tmp_path / "run",
         data=data, config=Path("cfg"), plan_sha256=digest(plan), seed=101,
         training=tmp_path / "training" if methods else None)


@pytest.mark.parametrize("seed", (102, 103))
def test_supplemental_panel_uses_only_the_same_generator_on_16_registered_inputs(tmp_path, monkeypatch, seed):
    import torch
    from tools import primary_seeds as primary, report_panel
    from tools.diagnose_dev_scoring import audit_arm

    a = setup(tmp_path, monkeypatch, True)
    a.seed = seed
    a.primary = True
    a.plan_sha256 = primary.PLAN_SHA
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    plan, rows = panel.requested_panel(a, panel.run.read_config(a.config))
    assert [r["id"] for r in rows] == plan["ordered_ids"] == read_json(panel.PLAN)["ordered_ids"][:16]
    assert len(rows) == len(set(plan["ordered_ids"])) == 16
    panel.execute(a)
    report = read_json(a.out / "budget_audit.json")
    assert report["job_count"] == 3 and report["charged_seconds"] == 8100
    assert report["scope_kind"] == panel.budget.PRIMARY_EVAL_SCOPES[seed]
    records = report_panel.read_scope(a.out, a.data, False, primary_only=True)
    assert {r["arm"]: r["request_count"] for r in records} == {
        "swpl_corr": 64, "swpl_corr_ind_eval": 64, "swpl_corr_mean_eval": 16}
    assert {r["controller_sha"] for r in records} == {"b"*64}
    with pytest.raises(ValueError, match="unexpected development panel"):
        report_panel.read_scope(a.out, a.data, False)
    folder = a.out / "panel" / f"swpl_corr_mean_eval_{seed}"
    with pytest.raises(ValueError, match="cannot stand in"):
        audit_arm(folder, a.data)
    with pytest.raises(ValueError, match="stay separate"):
        audit_arm(folder, a.data, panel_only=True, primary_only=True)
    summary = read_json(folder / "summary.json")
    write_json(folder / "summary.json", {**summary, "checkpoint_artifact_sha": "c"*64})
    with pytest.raises(ValueError, match="one generator"):
        report_panel.read_scope(a.out, a.data, False, primary_only=True)


def test_supplemental_panel_rejects_format_change_seed_101_and_missing_training(tmp_path, monkeypatch):
    a = setup(tmp_path, monkeypatch, True)
    a.primary = True
    cfg = panel.run.read_config(a.config)
    with pytest.raises(ValueError, match="102 or 103"):
        panel.requested_panel(a, cfg)
    a.seed = 102
    a.format_probe = True
    with pytest.raises(ValueError, match="original prompts"):
        panel.requested_panel(a, cfg)
    a.format_probe, a.training = False, None
    with pytest.raises(ValueError, match="trained controller"):
        panel.requested_panel(a, cfg)
    assert not a.out.exists()


@pytest.mark.parametrize("methods,n", [(False, 1), (True, 7)])
def test_panel_uses_normal_cpu_scopes_without_mixing_full_runs(tmp_path, monkeypatch, methods, n):
    a = setup(tmp_path, monkeypatch, methods)
    panel.execute(a)
    report = read_json(a.out / "budget_audit.json")
    assert report["job_count"] == n and not report["failed_jobs"]
    assert not (a.out / "eval").exists()
    runs = list((a.out / "panel").glob("*/run.json"))
    assert len(runs) == n
    assert all(read_json(f)["panel_sha256"] == a.plan_sha256 for f in runs)
    with pytest.raises(FileExistsError):
        panel.execute(a)


def test_panel_preserves_failed_attempt_and_stops_before_next_arm(tmp_path, monkeypatch):
    a = setup(tmp_path, monkeypatch, True, missing=True)
    with pytest.raises(ValueError, match="panel draws"):
        panel.execute(a)
    assert read_json(a.out / "panel" / "swpl_corr_101" / "status.json")["state"] == "failed"
    entries = read_json(a.out / "ledger.json")["entries"]
    assert len(entries) == 1 and entries[0]["status"] == "failed"


def test_modified_panel_or_visible_device_rejected_before_inference(tmp_path, monkeypatch):
    a = setup(tmp_path, monkeypatch, False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError, match="no visible GPU"):
        panel.execute(a)
    assert not a.out.exists()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    a.plan_sha256 = "f" * 64
    with pytest.raises(ValueError, match="fixed selection"):
        panel.execute(a)
    assert read_json(a.out / "ledger.json")["entries"] == []


def test_report_replays_all_640_pilot_draws_and_rejects_full_run_labels(tmp_path, monkeypatch):
    from tools import compare_dev_scoring, report_panel
    monkeypatch.setattr(compare_dev_scoring, "REPEATS", 100)
    a = setup(tmp_path, monkeypatch, False)
    panel.execute(a)
    b = setup(tmp_path / "other", monkeypatch, True)
    panel.execute(b)
    result = report_panel.report(a.out, [b.out], a.data)
    assert result["scope"] == panel.SCOPE
    assert result["requests"] == 640 and len(result["arms"]) == 8
    assert all(r["macro_accuracy"]["protocol"] == 1 for r in result["arms"])
    assert result["paired"]["scope"] == "development_subset_only"
    assert result["paired"]["comparisons"]["H-F2"]["rules"]["protocol"]["ci"] is None
    folder = a.out / "panel" / "frozen_101"
    with pytest.raises(ValueError, match="full evaluation"):
        compare_dev_scoring.audited_draws(folder, a.data)
    write_json(folder / "panel.json", {"malformed": True})
    with pytest.raises(ValueError, match="fixed development panel"):
        report_panel.report(a.out, [b.out], a.data)


def test_incomplete_training_audit_rejected(tmp_path):
    cfg = panel.run.read_config(panel.Q / "configs" / "f3.4b.json")
    report = {"scope_kind": "normal_f3_seed_101", "job_count": 4, "jobs": []}
    write_json(tmp_path / "notebook_shutdown_audit.json", {"commit": "a"*40, "seed": 101, "budget": report})
    with pytest.raises(ValueError, match="five-arm"):
        panel.approved_sources(tmp_path, cfg, tmp_path, 101, "a"*40)



def test_derived_instructions_ignore_gold_and_do_not_mutate_source():
    from tools import format_probe as probe
    parent = read_json(panel.PLAN)
    rows = [{"id": key, "task": key.split(":")[0], "prompt": "question " + key, "reference": "x"}
            for key in parent["ordered_ids"]]
    plan, after = probe.derive(parent, rows)
    other, _ = probe.derive(parent, [{**r, "reference": "changed"} for r in rows])
    assert plan == other and plan["scope"] == probe.SCOPE and plan["requests"] == 32
    assert all(new["prompt"] == src["prompt"] + probe.SUFFIX[src["task"]] for src, new in zip(rows, after))
    assert digest(read_json(probe.LOCK)) == "bc924da5c885802813da0a39815071e9384536d4b18a5925798a42606bd41f15"
    with pytest.raises(ValueError, match="source questions"):
        probe.derive(parent, rows[::-1])
    with pytest.raises(ValueError, match="registered prompts"):
        probe.locked(parent, rows)


def test_probe_cannot_replace_baseline_or_methods(tmp_path, monkeypatch):
    from tools import format_probe as probe
    from tools.diagnose_dev_scoring import audit_arm
    a = setup(tmp_path, monkeypatch, False)
    parent, rows = panel.panel(None, None)
    rows = [{**r, "prompt": "Question"} for r in rows]
    monkeypatch.setattr(panel, "panel", lambda *args: (parent, rows))
    plan, _ = probe.derive(parent, rows)
    fixture = tmp_path / "fixture.json"
    write_json(fixture, plan)
    monkeypatch.setattr(probe, "LOCK", fixture)
    a.format_probe = True
    a.training = tmp_path
    with pytest.raises(ValueError, match="only the frozen"):
        panel.requested_panel(a, {})
    a.training = None
    with pytest.raises(ValueError, match="fixed selection"):
        panel.execute(a)
    a.out = tmp_path / "separate"
    a.plan_sha256 = digest(plan)
    panel.execute(a)
    folder = a.out / "panel" / "frozen_101"
    assert read_json(folder / "run.json")["scope"] == probe.SCOPE
    assert audit_arm(folder, a.data, format_only=True)["macro_accuracy"]["protocol"] == 1
    with pytest.raises(ValueError, match="fixed development panel"):
        audit_arm(folder, a.data, panel_only=True)
    with pytest.raises(ValueError, match="stay separate"):
        audit_arm(folder, a.data, panel_only=True, format_only=True)


def test_frozen_format_archive_has_every_original_id_and_byte_exact_log():
    from src.data import read_jsonl
    from src.run import file_sha
    import tools.format_probe as probe

    root = probe.ROOT / "format_probe"
    folder = root / "panel/frozen_101"
    plan = read_json(probe.LOCK)
    report = read_json(root / "transitions.json")
    assert plan == read_json(folder / "panel.json") == read_json(root / "panel.json")
    assert report["scope"] == plan["scope"] == probe.SCOPE
    assert report["plan_sha256"] == digest(plan) == read_json(folder / "run.json")["panel_sha256"]
    assert report["original"]["log_sha256"] == file_sha(probe.BASE / "eval_items.jsonl")
    for rel, item in read_json(root / "file_receipts.json").items():
        assert file_sha(root / rel) == item["published_sha256"]
        if not item["path_fields_replaced"]:
            assert item["original_sha256"] == item["published_sha256"]
    observed = report["appended_instruction"]
    raw = folder / "eval_items.jsonl"
    assert file_sha(raw) == observed["log_sha256"] == read_json(folder / "summary.json")["eval_items_sha256"]
    items = read_jsonl(raw)
    assert [(r["id"], r["draw"]) for r in items] == [(key, 0) for key in plan["ordered_ids"]]
    assert len(items) == 32 and sum(r["success"] for r in items) == 13
    assert sum(r["generation_forward_calls"] == plan["max_new_tokens"] for r in items) == 4
    for name, accepted, correct in (("arc", 16, 12), ("gsm8k", 7, 1)):
        assert observed["tasks"][name]["protocol"] == {"parsed": accepted, "correct": correct}
        assert report["format_transitions"][name] == {
            "requests": 16, "both_formatted": 0, "lost_format": 0,
            "neither_formatted": 16-accepted, "newly_formatted": accepted}
