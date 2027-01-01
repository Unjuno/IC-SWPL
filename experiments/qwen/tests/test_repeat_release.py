"""Historical evidence is a validation fixture, never a new profile."""
import hashlib
import shutil

import pytest

from src.approval_budget import NORMAL_F3_ARMS, normal_training_job, normal_training_scope
from src.data import read_json, write_json
from tools import repeat_release as rel
from tools.report_training import check_budget, verify_ledger


def reference():
    return (rel.run.read_config(rel.Q / "configs/f3.optimized.t4-r15.json"),
            read_json(rel.Q / "configs/optimization_decision.t4-r15.json"))


def test_earlier_profile_replays_but_cannot_launch_repeat(monkeypatch):
    cfg, decision = reference()
    recorded_sha = read_json(rel.REFERENCE / "profile_results.json")["provenance"]["training_code_sha"]
    if rel.run.training_code_sha() != recorded_sha:
        with pytest.raises(ValueError, match="different profile, device, data or frozen model"):
            rel.check_profile(rel.REFERENCE, cfg, decision)
    monkeypatch.setattr(rel.run, "training_code_sha", lambda: recorded_sha)
    assert rel.check_profile(rel.REFERENCE, cfg, decision)
    monkeypatch.setattr(rel, "REPEAT", rel.REFERENCE)
    monkeypatch.setattr(rel, "CONFIG", rel.Q / "configs/f3.optimized.t4-r15.json")
    monkeypatch.setattr(rel, "DECISION", rel.Q / "configs/optimization_decision.t4-r15.json")
    with pytest.raises(ValueError, match="own GPU profile"):
        rel.reviewed()
    for modified in ({"steps": 10}, {"max_job_seconds": 7200},
                     {"chunk": 65536}, {"alpha": .1}, {"draws": 2}):
        with pytest.raises(ValueError, match="design or selected settings"):
            rel.check_profile(rel.REFERENCE, {**cfg, **modified}, decision)


@pytest.mark.parametrize("file,key,bad", [
    ("budget_audit", "failed_jobs", ["f3_profile"]),
    ("environment", "vram_bytes", 1),
    ("manifest", "files", {}),
    ("smoke/summary", "base_sha", "0"*64),
    ("smoke/status", "state", "failed"),
])
def test_repeat_binds_smoke_profile_budget_and_split(tmp_path, monkeypatch, file, key, bad):
    recorded_sha = read_json(rel.REFERENCE / "profile_results.json")["provenance"]["training_code_sha"]
    monkeypatch.setattr(rel.run, "training_code_sha", lambda: recorded_sha)
    for name in ("smoke", "profile_results.json", "budget_audit.json", "environment.json", "manifest.json"):
        source = rel.REFERENCE / name
        if source.is_dir():
            shutil.copytree(source, tmp_path / name)
        else:
            shutil.copyfile(source, tmp_path / name)
    p = tmp_path / (file + ".json")
    write_json(p, {**read_json(p), key: bad})
    with pytest.raises(ValueError):
        rel.check_profile(tmp_path, *reference())


def test_native_ledger_never_accepts_emulation_reservations(tmp_path):
    seed, key = 101, "0123456789ab"
    name = f"seed_{seed}_{key}"
    scoped = normal_training_scope(seed)
    jobs = [dict(command="train", approval_job=normal_training_job(arm, seed),
                 actual_seconds=1900, reserved_seconds=7200, status="complete",
                 run_path=f"/content/{name}/train/{arm}_{seed}") for arm in NORMAL_F3_ARMS]
    h = key + "d"*52
    report = dict(scope_kind=scoped, failed_jobs=[], job_count=5, jobs=jobs,
                  work_budget_exceeded=False, command_budget_exceeded=False, total_scope_exceeded=False,
                  remaining_command_seconds=0, path="/content/ledgers/" + h + ".json",
                  scope_started_unix_seconds=10, work_deadline_unix_seconds=44110)
    ledger = dict(approval_reference_sha256=h, scope_started_unix_seconds=10, scope_kind=scoped,
                  approved_total_runtime_seconds=45000, approved_command_budget_seconds=36000,
                  entries=[dict(job, id=hashlib.sha256(job["run_path"].encode()).hexdigest(),
                                started_unix_seconds=100+i*2000, finished_unix_seconds=2000+i*2000,
                                scope_kind=scoped) for i, job in enumerate(jobs)])
    path = tmp_path / "approval_ledgers" / (h + ".json")
    write_json(path, ledger)
    check_budget(report, seed, name, {"max_job_seconds": 7200}, t4=False)
    assert verify_ledger(tmp_path, report, key, t4=False) == ledger
    with pytest.raises(ValueError):
        check_budget(report, seed, name, {"max_job_seconds": 9900}, t4=False)
    with pytest.raises(ValueError):
        check_budget(report, seed, name, {"max_job_seconds": 7200})
    write_json(path, {**ledger, "approved_total_runtime_seconds": 58500})
    with pytest.raises(ValueError):
        verify_ledger(tmp_path, report, key, t4=False)
