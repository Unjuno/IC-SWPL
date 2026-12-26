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
        "gpu": "L4",
        "session_name": "fixture-dedicated-session",
    }


def config_path(tmp_path):
    return tmp_path / "private" / "sessions.json"


def persist_session(path, name="fixture-dedicated-session"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({name: {
        "name": name,
        "token": "synthetic-token",
        "url": "https://example.invalid",
        "endpoint": "synthetic-endpoint",
    }}), encoding="utf-8")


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
    assert not watch.has_allocation_headroom(record, 2921)  # request timeout no longer fits


def test_monitor_does_not_allocate_if_scope_has_no_headroom(tmp_path):
    record = approval()
    record["scope_started_unix_seconds"] = 0
    calls = []
    code = watch.run_watch(record, "colab", tmp_path / "watch.jsonl",
                           config_path=config_path(tmp_path),
                           run=lambda *a, **k: calls.append(a) or None,
                           now=lambda: 13000)
    assert code == 6
    assert calls == []
    row = json.loads((tmp_path / "watch.jsonl").read_text().splitlines()[-1])
    assert row["event"] == "stopped_no_headroom"


def test_monitor_does_not_start_request_that_cannot_finish_before_window(tmp_path):
    record = approval()
    calls = []
    code = watch.run_watch(record, "colab", tmp_path / "watch.jsonl",
                           config_path=config_path(tmp_path),
                           run=lambda *a, **k: calls.append(a), now=lambda: 2700)
    assert code == 5
    assert calls == []
    rows = [json.loads(line) for line in (tmp_path / "watch.jsonl").read_text().splitlines()]
    assert rows[-1]["event"] == "stopped_no_request_window"


def test_monitor_refuses_to_reuse_an_existing_scope_log(tmp_path):
    record = approval()
    log = tmp_path / "watch.jsonl"
    log.write_text('{"event":"prior-attempt"}\n', encoding="utf-8")
    calls = []
    with pytest.raises(ValueError, match="new approved scope"):
        watch.run_watch(record, "colab", log, config_path=config_path(tmp_path),
                        run=lambda *a, **k: calls.append(a), now=lambda: 1000)
    assert calls == []


def test_monitor_accepts_cli_ready_without_querying_any_session_status(tmp_path):
    record = approval()
    calls = []
    session_config = config_path(tmp_path)

    class Result:
        returncode = 0
        stdout = "[colab] Creating session 'fixture-dedicated-session'...\n[colab] Session READY."

    def fake_run(command, **kwargs):
        calls.append(command)
        persist_session(session_config)
        return Result()

    code = watch.run_watch(record, "colab", tmp_path / "watch.jsonl",
                           config_path=session_config, run=fake_run, now=lambda: 1000)
    assert code == 0
    assert calls == [
        ["colab", "--config", str(session_config), "--auth=adc", "new",
         "-s", record["session_name"], "--gpu", "L4"],
    ]
    log = (tmp_path / "watch.jsonl").read_text()
    assert "Session READY" not in log
    assert "synthetic-token" not in log
    assert '"other_sessions_touched":false' in log


def test_monitor_uses_explicit_private_cli_state_path_when_provided(tmp_path):
    record = approval()
    calls = []
    config_path = tmp_path / "private" / "sessions.json"

    class Result:
        returncode = 0
        stdout = "[colab] Session READY."

    def fake_run(command, **kwargs):
        calls.append(command)
        persist_session(config_path)
        return Result()

    code = watch.run_watch(record, "colab", tmp_path / "watch.jsonl",
                           config_path=config_path, run=fake_run, now=lambda: 1000)
    assert code == 0
    assert calls == [["colab", "--config", str(config_path), "--auth=adc",
                      "new", "-s", record["session_name"], "--gpu", "L4"]]


def test_monitor_retries_explicit_503_on_four_minute_interval(tmp_path):
    record = approval()
    calls = []
    clock = [1000]
    outputs = [
        subprocess.CompletedProcess([], 1, "[colab] Backend returned HTTP 503 while allocating L4", None),
        subprocess.CompletedProcess([], 0, "[colab] Session READY.", None),
    ]

    def fake_run(command, **kwargs):
        calls.append(command)
        result = outputs.pop(0)
        if result.returncode == 0:
            persist_session(config_path(tmp_path))
        return result

    def fake_sleep(seconds):
        clock[0] += seconds

    code = watch.run_watch(record, "colab", tmp_path / "watch.jsonl",
                           config_path=config_path(tmp_path), run=fake_run,
                           now=lambda: clock[0], sleep=fake_sleep)
    assert code == 0
    assert len(calls) == 2
    assert all(call[4:7] == ["new", "-s", record["session_name"]] for call in calls)
    assert clock[0] == 1240
    log = (tmp_path / "watch.jsonl").read_text()
    assert "HTTP 503" not in log


def test_slow_host_preserves_window_and_never_catches_up_in_a_burst(tmp_path):
    path = tmp_path / "approval.json"
    path.write_text(json.dumps(dict(approval(), request_timeout_seconds=361)))
    with pytest.raises(ValueError, match="monitor timings"):
        watch.load_approval(path, now=1000)
    path.write_text(json.dumps(dict(approval(), request_timeout_seconds=360)))
    record = watch.load_approval(path, now=1000)
    clock = [1000]
    starts = []

    def request(command, **kwargs):
        assert kwargs["timeout"] == 360
        starts.append(clock[0])
        clock[0] += 320 if len(starts) == 1 else 10
        return subprocess.CompletedProcess(command, 1, "HTTP 503")

    def wait(seconds):
        clock[0] += seconds

    code = watch.run_watch(record, "colab", tmp_path / "watch.jsonl",
                           config_path=config_path(tmp_path), run=request,
                           now=lambda: clock[0], sleep=wait)
    assert code == 5
    assert starts == [1000, 1320, 1560, 1800, 2040, 2280]
    assert all(start + 360 <= 2800 for start in starts)
    records = [json.loads(line) for line in (tmp_path / "watch.jsonl").read_text().splitlines()]
    assert records[1]["host_command_seconds"] == 320
    assert records[-1]["event"] == "stopped_no_request_window"


def test_monitor_retries_colab_precondition_refusal_without_touching_other_sessions(tmp_path):
    record = approval()
    calls = []
    clock = [1000]
    outputs = [
        subprocess.CompletedProcess(
            [], 1,
            "[colab] Allocation refused (precondition failed). This can mean "
            "too many active sessions, or a temporary usage or capacity limit "
            "for the requested runtime.", None),
        subprocess.CompletedProcess([], 0, "[colab] Session READY.", None),
    ]

    def fake_run(command, **kwargs):
        calls.append(command)
        result = outputs.pop(0)
        if result.returncode == 0:
            persist_session(config_path(tmp_path))
        return result

    def fake_sleep(seconds):
        clock[0] += seconds

    log_path = tmp_path / "watch.jsonl"
    code = watch.run_watch(record, "colab", log_path,
                           config_path=config_path(tmp_path), run=fake_run,
                           now=lambda: clock[0], sleep=fake_sleep)
    assert code == 0
    assert len(calls) == 2
    assert all(call[4:7] == ["new", "-s", record["session_name"]]
               for call in calls)
    assert clock[0] == 1240
    rows = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert rows[1]["event"] == "allocation_refused"
    assert rows[1]["transient"] is True
    assert all(row.get("other_sessions_touched") is not True for row in rows)


def test_monitor_stops_after_uncertain_allocation_timeout(tmp_path):
    record = approval()
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        raise subprocess.TimeoutExpired(command, timeout=180)

    code = watch.run_watch(record, "colab", tmp_path / "watch.jsonl",
                           config_path=config_path(tmp_path),
                           run=fake_run, now=lambda: 1000)
    assert code == 4
    assert len(calls) == 1
    log = (tmp_path / "watch.jsonl").read_text()
    assert '"event":"allocation_request_uncertain"' in log


def test_monitor_stops_when_success_output_does_not_prove_cli_ready(tmp_path):
    record = approval()
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "unexpected success output", None)

    code = watch.run_watch(record, "colab", tmp_path / "watch.jsonl",
                           config_path=config_path(tmp_path),
                           run=fake_run, now=lambda: 1000)
    assert code == 3
    assert len(calls) == 1
    log = (tmp_path / "watch.jsonl").read_text()
    assert '"event":"allocation_result_uncertain"' in log


def test_monitor_requires_fresh_explicit_persistent_config_path(tmp_path):
    record = approval()
    log_path = tmp_path / "watch.jsonl"
    calls = []
    with pytest.raises(ValueError, match="persistent private CLI config"):
        watch.run_watch(record, "colab", log_path, config_path=None,
                        run=lambda *a, **k: calls.append(a), now=lambda: 1000)
    assert calls == []

    existing = config_path(tmp_path)
    existing.parent.mkdir(parents=True)
    persist_session(existing, "other-session")
    with pytest.raises(ValueError, match="use a fresh private config"):
        watch.run_watch(record, "colab", log_path, config_path=existing,
                        run=lambda *a, **k: calls.append(a), now=lambda: 1000)
    assert calls == []


def test_monitor_refuses_session_ready_without_persisted_cli_state(tmp_path):
    record = approval()
    config = config_path(tmp_path)

    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, "Session READY.", None)

    code = watch.run_watch(record, "colab", tmp_path / "watch.jsonl",
                           config_path=config, run=fake_run, now=lambda: 1000)
    assert code == 3
    rows = [json.loads(line) for line in (tmp_path / "watch.jsonl").read_text().splitlines()]
    assert rows[-1]["event"] == "session_state_not_persisted"


def test_monitor_refuses_state_file_for_another_session(tmp_path):
    record = approval()
    config = config_path(tmp_path)

    def fake_run(command, **kwargs):
        persist_session(config, "different-session")
        return subprocess.CompletedProcess(command, 0, "Session READY.", None)

    code = watch.run_watch(record, "colab", tmp_path / "watch.jsonl",
                           config_path=config, run=fake_run, now=lambda: 1000)
    assert code == 3
    rows = [json.loads(line) for line in (tmp_path / "watch.jsonl").read_text().splitlines()]
    assert rows[-1]["event"] == "session_state_not_persisted"


def test_monitor_does_not_retry_cli_error_if_exact_session_state_was_saved(tmp_path):
    record = approval()
    config = config_path(tmp_path)
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        persist_session(config)
        return subprocess.CompletedProcess(command, 1, "HTTP 503 after session allocation", None)

    code = watch.run_watch(record, "colab", tmp_path / "watch.jsonl",
                           config_path=config, run=fake_run, now=lambda: 1000)
    assert code == 3
    assert len(calls) == 1
    rows = [json.loads(line) for line in (tmp_path / "watch.jsonl").read_text().splitlines()]
    assert rows[-1]["event"] == "session_state_persisted_after_cli_error"
    assert rows[-1]["error_category"] == "http_503"
    assert "token" not in (tmp_path / "watch.jsonl").read_text()
