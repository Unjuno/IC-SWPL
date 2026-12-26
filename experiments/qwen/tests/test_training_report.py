"""The resource report only accepts audited, matched training work."""
import hashlib
import json

import pytest

from src.approval_budget import NORMAL_F3_ARMS, normal_training_job, normal_training_scope
from src.artifact_transfer import pack_runtime_artifacts, extract_runtime_artifacts
from src.data import digest, write_json
from src.run import metrics_chain_digest
from tools.report_training import check_budget, summarize_run, verified_tree, verify_ledger


def test_transport_bound_to_remote_and_unmodified_files(tmp_path):
    src = tmp_path / "source"
    write_json(src / "test.json", {"nested": "data"})
    package = pack_runtime_artifacts(src, tmp_path / "exports", "offline")
    args = package["archive"], package["manifest"], tmp_path / "extracted"
    expected = extract_runtime_artifacts(*args)["archive_sha256"]
    assert verified_tree(*args, expected) == args[2]
    with pytest.raises(ValueError, match="remote export"):
        verified_tree(*args, "f" * 64)
    write_json(args[2] / "extra.json", 1)
    with pytest.raises(ValueError, match="files differ"):
        verified_tree(*args, expected)
    (args[2] / "extra.json").unlink()
    write_json(args[2] / "test.json", {"nested": "edit"})
    with pytest.raises(ValueError, match="bytes differ"):
        verified_tree(*args, expected)


def test_supplemental_ledger_is_bound_to_its_own_shorter_budget(tmp_path):
    from src.approval_budget import PRIMARY_TRAIN_SCOPES
    seed = 102
    h = "5"*64
    name = f"seed_{seed}_{h[:12]}"
    path = f"/content/{name}/train/swpl_corr_{seed}"
    job = {"command":"train", "status":"complete", "run_path":path, "reserved_seconds":9900,
           "approval_job":normal_training_job("swpl_corr", seed, True), "actual_seconds":9000,
           "charged_seconds":9900}
    report = dict(scope_kind=PRIMARY_TRAIN_SCOPES[seed], path=f"/content/ledgers/{h}.json",
                  scope_started_unix_seconds=100, work_deadline_unix_seconds=15400, jobs=[job])
    ledger = dict(approval_reference_sha256=h, scope_started_unix_seconds=100,
                  scope_kind=report["scope_kind"], approved_total_runtime_seconds=16200,
                  approved_command_budget_seconds=9900, entries=[
                      dict(job, id=hashlib.sha256(path.encode()).hexdigest(), scope_kind=report["scope_kind"],
                           started_unix_seconds=101, finished_unix_seconds=9101)])
    target = tmp_path / "approval_ledgers" / f"{h}.json"
    write_json(target, ledger)
    assert verify_ledger(tmp_path, report, h[:12]) == ledger
    write_json(target, {**ledger, "approved_total_runtime_seconds":58500})
    with pytest.raises(ValueError, match="archived budget"):
        verify_ledger(tmp_path, report, h[:12])


def test_budget_binds_order_seed_and_scope_directory(tmp_path):
    seed, name = 101, "seed_101_abe31cc40abd"
    cfg = {"max_job_seconds": 9900}
    jobs = [dict(command="train", approval_job=normal_training_job(arm, seed, True),
                 actual_seconds=9000, reserved_seconds=9900, status="complete",
                 run_path=f"/content/{name}/train/{arm}_{seed}") for arm in NORMAL_F3_ARMS]
    report = dict(scope_kind=normal_training_scope(seed, True), failed_jobs=[], job_count=5, jobs=jobs,
                  work_budget_exceeded=False, command_budget_exceeded=False, total_scope_exceeded=False,
                  remaining_command_seconds=0)
    check_budget(report, seed, name, cfg)
    h = "abe31cc40abd" + "1" * 52
    report.update(path="/content/ledgers/" + h + ".json", scope_started_unix_seconds=10,
                  work_deadline_unix_seconds=57610)
    ledger = dict(approval_reference_sha256=h, scope_started_unix_seconds=10,
                  scope_kind=report["scope_kind"], approved_total_runtime_seconds=58500,
                  approved_command_budget_seconds=49500, entries=[
                      dict(job, id=hashlib.sha256(job["run_path"].encode()).hexdigest(),
                           started_unix_seconds=100+i*9100, finished_unix_seconds=9100+i*9100,
                           scope_kind=report["scope_kind"])
                      for i, job in enumerate(jobs)])
    path = tmp_path / "approval_ledgers" / (h + ".json")
    write_json(path, ledger)
    assert verify_ledger(tmp_path, report, h[:12]) == ledger
    ledger["entries"][1]["started_unix_seconds"] = 200
    write_json(path, ledger)
    with pytest.raises(ValueError, match="timing"):
        verify_ledger(tmp_path, report, h[:12])
    for bad in ({"jobs": jobs[::-1]}, {"jobs": jobs[:-1]}, {"total_scope_exceeded": True},
                {"jobs": [{**jobs[0], "actual_seconds": 9901}, *jobs[1:]]}):
        with pytest.raises(ValueError):
            check_budget({**report, **bad}, seed, name, cfg)
    with pytest.raises(ValueError, match="selected seed"):
        check_budget(report, seed, name + "different", cfg)


def test_resource_summary_uses_complete_loss_prefix_and_inclusive_clock(tmp_path):
    cfg = dict(steps=3, max_job_seconds=40, grad_accum=16, grad_clip=1.)
    log = [dict(step=i, grad_norm=.7*i, loss=1./i, target_tokens=i*11, length_skips=0) for i in (1, 2, 3)]
    raw = b"".join((json.dumps(row) + "\n").encode() for row in log)
    (tmp_path / "train_metrics.jsonl").write_bytes(raw)
    timing = dict(optimizer_updates=3, training_step_start=0, training_steps_target=3,
                  optimizer_update_checkpoint_seconds_samples=[4., 5., 3.],
                  update_checkpoint_io_seconds_total=1., update_checkpoint_bytes_total=6000)
    memory = dict(timing_components=timing, peak_cuda_allocated_bytes=5, peak_cuda_reserved_bytes=8,
                  elapsed_seconds=13.)
    write_json(tmp_path / "parameter_counts.json", dict(trainable_parameters=3, additional_parameters=3))
    write_json(tmp_path / "resource_metrics.json", memory)
    write_json(tmp_path / "environment.json", dict(vram_bytes=10))
    write_json(tmp_path / "status.json", dict(state="complete", process_elapsed_seconds=17.))
    receipt = dict(terminal_copy_verified=True, arm="swpl_corr", seed=101, config_sha=digest(cfg),
                   copies=[dict(step=3, generation_sha256="1"*64, metrics_sha256=metrics_chain_digest(raw),
                                last_update=log[-1])])
    entry = dict(sha256="1"*64, inference_artifact_sha256="2"*64)
    args = (entry, cfg, "swpl_corr", 101)
    report, counters = summarize_run(tmp_path, receipt, *args)
    assert report["micro_forwards"] == 48 and counters == [(11, 0), (22, 0), (33, 0)]
    assert report["process_seconds"] == 17 and report["steps_above_clip"] == 2
    assert report["update_with_save_seconds"] == dict(mean=4., median=4., p95_nearest_rank=5., max=5.)
    with pytest.raises(ValueError, match="terminal state"):
        summarize_run(tmp_path, {**receipt, "terminal_copy_verified": False}, *args)
    for bad in ({"elapsed_seconds": 11.}, {"peak_cuda_reserved_bytes": 11.},
                {"timing_components": {**timing, "optimizer_updates": 2}}):
        write_json(tmp_path / "resource_metrics.json", {**memory, **bad})
        with pytest.raises(ValueError, match="timing"):
            summarize_run(tmp_path, receipt, *args)
    (tmp_path / "train_metrics.jsonl").write_bytes(raw.replace(b'"step": 2', b'"step": 1'))
    with pytest.raises(ValueError, match="ordered metrics"):
        summarize_run(tmp_path, receipt, *args)
