import json
from pathlib import Path
import subprocess

import pytest

from tools import colab_cli_watch as watch


def approval(now=1000):
    return {
        "schema": 1,
        "approved": True,
        "approval_reference": "fixture-approved-scope",
        "scope_started_unix_seconds": now,
        "approved_total_runtime_seconds": 14400,
        "reserved_gpu_job_seconds": 7200,
        "shutdown_audit_reserve_seconds": 900,
        "minimum_post_allocation_setup_seconds": 4200,
        "max_monitor_seconds": 1800,
        "poll_interval_seconds": 240,
        "request_timeout_seconds": 180,
        "status_timeout_seconds": 60,
        "gpu": "L4",
        "session_name": "fixture-dedicated-session",
    }


def test_load_approval_fails_closed_on_disabled_or_underfunded_scope(tmp_path):
    path = tmp_path / "approval.json"
    record = approval()
    record["approved"] = False
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="explicitly approved"):
        watch.load_approval(path, now=1000)

    record = approval()
    record["approved_total_runtime_seconds"] = 12000
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="does not cover"):
        watch.load_approval(path, now=1000)

    record = approval()
    record["minimum_post_allocation_setup_seconds"] -= 1
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the reviewed"):
        watch.load_approval(path, now=1000)

    record = approval()
    record["poll_interval_seconds"] = 60
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="monitor timings differ"):
        watch.load_approval(path, now=1000)


def test_headroom_requires_job_audit_setup_and_request_time():
    record = approval()
    assert watch.has_allocation_headroom(record, 1000)
    assert not watch.has_allocation_headroom(record, 2800)  # monitor window closed
    record["max_monitor_seconds"] = 2500
    assert watch.has_allocation_headroom(record, 2860)
    assert not watch.has_allocation_headroom(record, 2861)  # request/status time no longer fits


def test_monitor_does_not_allocate_if_scope_has_no_headroom(tmp_path):
    record = approval()
    record["scope_started_unix_seconds"] = 0
    calls = []
    code = watch.run_watch(record, "colab", tmp_path / "watch.jsonl",
                           run=lambda *a, **k: calls.append(a) or None,
                           now=lambda: 13000)
    assert code == 6
    assert calls == []
    row = json.loads((tmp_path / "watch.jsonl").read_text().splitlines()[-1])
    assert row["event"] == "stopped_no_headroom"


def test_monitor_allocates_only_and_checks_the_exact_named_session(tmp_path):
    record = approval()
    calls = []

    class Result:
        returncode = 0
        stdout = ("[fixture-dedicated-session] private-endpoint | Hardware: L4 | "
                  "Shape: L4 | Variant: PAID | Status: IDLE")

    def fake_run(command, **kwargs):
        calls.append(command)
        return Result()

    times = iter([1000, 1000, 1000, 1000, 1000])
    code = watch.run_watch(record, "colab", tmp_path / "watch.jsonl",
                           run=fake_run, now=lambda: next(times))
    assert code == 0
    assert calls == [
        ["colab", "--auth=adc", "new", "-s", record["session_name"], "--gpu", "L4"],
        ["colab", "--auth=adc", "status", "-s", record["session_name"]],
    ]
    log = (tmp_path / "watch.jsonl").read_text()
    assert "private-endpoint" not in log
    assert '"other_sessions_touched":false' in log


def test_monitor_stops_after_uncertain_allocation_request(tmp_path):
    record = approval()
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if "new" in command:
            return subprocess.CompletedProcess(command, 1, "HTTP 503", None)
        return subprocess.CompletedProcess(command, 0,
            "[fixture-dedicated-session] private-endpoint | Hardware: L4 | "
            "Shape: L4 | Variant: PAID | Status: IDLE", None)

    code = watch.run_watch(record, "colab", tmp_path / "watch.jsonl",
                           run=fake_run, now=lambda: 1000)
    assert code == 0
    assert len(calls) == 2
    assert calls[1][calls[1].index("status"):] == [
        "status", "-s", record["session_name"]]


def test_monitor_will_not_report_busy_or_wrong_gpu_as_ready(tmp_path):
    record = approval()
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0,
            "[fixture-dedicated-session] private-endpoint | Hardware: T4 | "
            "Shape: T4 | Variant: PAID | Status: BUSY (automation)", None)

    code = watch.run_watch(record, "colab", tmp_path / "watch.jsonl",
                           run=fake_run, now=lambda: 1000)
    assert code == 3
    assert len(calls) == 2
    log = (tmp_path / "watch.jsonl").read_text()
    assert "private-endpoint" not in log
    assert '"event":"allocation_status_unverified"' in log
