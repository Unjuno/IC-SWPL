"""Budget-gated, exact-session Google Colab CLI allocator watcher.

This host-side helper only requests the named session and checks its status.
It never enumerates, stops, or deletes other sessions. It does not supervise
remote work after allocation; the notebook/job watcher owns those gates.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.approval_budget import MINIMUM_POST_ALLOCATION_SETUP_SECONDS


def load_approval(path: Path, now: int | None = None) -> dict:
    record = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "schema", "approved", "approval_reference", "scope_started_unix_seconds",
        "approved_total_runtime_seconds", "reserved_gpu_job_seconds",
        "shutdown_audit_reserve_seconds", "minimum_post_allocation_setup_seconds",
        "max_monitor_seconds", "poll_interval_seconds", "request_timeout_seconds",
        "status_timeout_seconds", "gpu", "session_name",
    }
    if not isinstance(record, dict) or required - record.keys():
        raise ValueError("approval record is missing required fields")
    if type(record["schema"]) is not int or record["schema"] != 1 or record["approved"] is not True:
        raise ValueError("a schema-1 explicitly approved scope is required")
    if not isinstance(record["approval_reference"], str) or not record["approval_reference"].strip():
        raise ValueError("approval reference is missing")
    for key in required - {"approved", "approval_reference", "gpu", "session_name"}:
        if key == "schema":
            continue
        if type(record[key]) is not int or record[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not isinstance(record["gpu"], str) or not record["gpu"].strip():
        raise ValueError("GPU name is missing")
    if not isinstance(record["session_name"], str) or not record["session_name"].strip():
        raise ValueError("dedicated session name is missing")
    start = record["scope_started_unix_seconds"]
    if now is None:
        now = int(time.time())
    if start > now + 5:
        raise ValueError("scope start timestamp is in the future")
    required_after_allocation = (
        record["reserved_gpu_job_seconds"]
        + record["shutdown_audit_reserve_seconds"]
        + record["minimum_post_allocation_setup_seconds"]
    )
    if record["approved_total_runtime_seconds"] <= required_after_allocation:
        raise ValueError("approved total does not cover jobs, shutdown audit, and setup reserve")
    if record["minimum_post_allocation_setup_seconds"] != MINIMUM_POST_ALLOCATION_SETUP_SECONDS:
        raise ValueError("setup reserve differs from the reviewed experiment scope")
    fixed_timing = {"max_monitor_seconds": 1800, "poll_interval_seconds": 240,
                    "request_timeout_seconds": 180, "status_timeout_seconds": 60}
    if any(record[key] != value for key, value in fixed_timing.items()):
        raise ValueError("monitor timings differ from the reviewed four-minute scope")
    if record["max_monitor_seconds"] >= record["approved_total_runtime_seconds"]:
        raise ValueError("monitor window exceeds the approved scope")
    return record


def remaining_seconds(approval: dict, now: float) -> float:
    return (approval["scope_started_unix_seconds"]
            + approval["approved_total_runtime_seconds"] - now)


def has_allocation_headroom(approval: dict, now: float) -> bool:
    reserve = (approval["reserved_gpu_job_seconds"]
               + approval["shutdown_audit_reserve_seconds"]
               + approval["minimum_post_allocation_setup_seconds"]
               + approval["request_timeout_seconds"]
               + approval["status_timeout_seconds"])
    elapsed_monitor = now - approval["scope_started_unix_seconds"]
    return (remaining_seconds(approval, now) >= reserve
            and elapsed_monitor < approval["max_monitor_seconds"])


def is_expected_idle_session(output: str, gpu: str) -> bool:
    hardware = re.search(r"\bHardware:\s*([^|\r\n]+)", output, re.IGNORECASE)
    status = re.search(r"\bStatus:\s*([^|\r\n]+)", output, re.IGNORECASE)
    return bool(hardware and status
                and hardware.group(1).strip().casefold() == gpu.strip().casefold()
                and status.group(1).strip().casefold() == "idle")


def _append_record(log_path: Path, attempt: int, event: str, **fields) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    row = {"utc": datetime.now(timezone.utc).isoformat(), "attempt": attempt,
           "event": event, **fields}
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps(row, separators=(",", ":")), flush=True)


def run_watch(approval: dict, cli: str, log_path: Path, *,
              run=subprocess.run, now=time.time, sleep=time.sleep) -> int:
    env = os.environ.copy()
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    session = approval["session_name"]
    gpu = approval["gpu"]
    interval = approval["poll_interval_seconds"]
    request_timeout = approval["request_timeout_seconds"]
    status_timeout = approval["status_timeout_seconds"]
    start = now()
    max_end = min(start + approval["max_monitor_seconds"],
                  approval["scope_started_unix_seconds"] + approval["max_monitor_seconds"])
    attempt = 0
    _append_record(log_path, attempt, "monitor_started", session=session, gpu=gpu,
                   poll_interval_seconds=interval, max_monitor_seconds=approval["max_monitor_seconds"],
                   other_sessions_touched=False)

    if not has_allocation_headroom(approval, now()):
        _append_record(log_path, attempt, "stopped_no_headroom",
                       remaining_scope_seconds=max(0, int(remaining_seconds(approval, now()))),
                       required_after_request_seconds=(approval["reserved_gpu_job_seconds"]
                           + approval["shutdown_audit_reserve_seconds"]
                           + approval["minimum_post_allocation_setup_seconds"]
                           + request_timeout + status_timeout))
        return 6

    while now() < max_end:
        if not has_allocation_headroom(approval, now()):
            _append_record(log_path, attempt, "stopped_no_headroom",
                           remaining_scope_seconds=max(0, int(remaining_seconds(approval, now()))),
                           required_after_request_seconds=(approval["reserved_gpu_job_seconds"]
                               + approval["shutdown_audit_reserve_seconds"]
                               + approval["minimum_post_allocation_setup_seconds"]
                               + request_timeout + status_timeout))
            return 6

        attempt += 1
        try:
            result = run([cli, "--auth=adc", "new", "-s", session, "--gpu", gpu],
                         env=env, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=request_timeout)
        except subprocess.TimeoutExpired:
            _append_record(log_path, attempt, "allocation_request_uncertain",
                           polling_stopped=True, session=session)
            return 4
        except OSError:
            _append_record(log_path, attempt, "allocation_cli_unavailable",
                           polling_stopped=True)
            return 2

        if result.returncode == 0:
            try:
                status = run([cli, "--auth=adc", "status", "-s", session], env=env,
                             text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=status_timeout)
            except subprocess.TimeoutExpired:
                _append_record(log_path, attempt, "allocation_status_uncertain",
                               polling_stopped=True, session=session)
                return 3
            except OSError:
                _append_record(log_path, attempt, "allocation_status_uncertain",
                               polling_stopped=True, session=session)
                return 3
            if status.returncode == 0 and is_expected_idle_session(status.stdout or "", gpu):
                _append_record(log_path, attempt, "allocated", session=session, gpu=gpu,
                               status="idle", other_sessions_touched=False)
                return 0
            _append_record(log_path, attempt, "allocation_status_unverified",
                           polling_stopped=True, session=session,
                           reason="status is not IDLE on the approved GPU")
            return 3

        try:
            status = run([cli, "--auth=adc", "status", "-s", session], env=env,
                         text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=status_timeout)
        except subprocess.TimeoutExpired:
            _append_record(log_path, attempt, "allocation_status_uncertain",
                           polling_stopped=True, session=session)
            return 3
        except OSError:
            _append_record(log_path, attempt, "allocation_status_uncertain",
                           polling_stopped=True, session=session)
            return 3
        status_text = (status.stdout or "").lower()
        if status.returncode == 0 and is_expected_idle_session(status.stdout or "", gpu):
            _append_record(log_path, attempt, "allocated_after_request_error",
                           session=session, gpu=gpu, other_sessions_touched=False)
            return 0
        if status.returncode == 0:
            _append_record(log_path, attempt, "allocation_status_unverified",
                           polling_stopped=True, session=session,
                           reason="status is not IDLE on the approved GPU")
            return 3

        output = (result.stdout or "").lower()
        transient = any(token in output for token in
                        ("http 502", "http 503", "http 504", "readtimeout",
                         "timed out", "service unavailable"))
        not_found = "not found" in status_text
        _append_record(log_path, attempt, "allocation_refused",
                       session=session, transient=transient,
                       named_status="not_found" if not_found else "unavailable")
        if not transient:
            _append_record(log_path, attempt, "stopped_nontransient",
                           reason="allocation/auth/configuration error")
            return 2

        next_attempt = start + attempt * interval
        delay = max(0, next_attempt - now())
        if now() + delay >= max_end:
            break
        sleep(delay)

    _append_record(log_path, attempt, "monitor_window_elapsed", session=session,
                   allocated=False, other_sessions_touched=False)
    return 5


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approval", required=True, type=Path,
                        help="Git-external JSON record for this approved scope")
    parser.add_argument("--cli", default="colab", help="Pinned Colab CLI executable")
    parser.add_argument("--log", required=True, type=Path,
                        help="Git-external append-only monitor log")
    args = parser.parse_args(argv)
    try:
        approval = load_approval(args.approval)
        return run_watch(approval, args.cli, args.log)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    sys.exit(main())
