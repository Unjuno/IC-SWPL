"""Budget-gated, exact-session Google Colab CLI allocator watcher.

This host-side helper only requests the named session and reads its own CLI result.
It never enumerates, stops, or deletes other sessions. It does not supervise
remote work after allocation; the notebook/job watcher owns those gates.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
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
        "gpu", "session_name",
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
    # The host timeout includes starting Python and loading the CLI from disk.
    # The longer option consumes the same monitor window and permits fewer launches.
    fixed_timing = {"max_monitor_seconds": 1800, "poll_interval_seconds": 240}
    if (any(record[key] != value for key, value in fixed_timing.items())
            or record["request_timeout_seconds"] not in (180, 360)):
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
               + approval["request_timeout_seconds"])
    elapsed_monitor = now - approval["scope_started_unix_seconds"]
    return (remaining_seconds(approval, now) >= reserve
            and elapsed_monitor < approval["max_monitor_seconds"])


def _append_record(log_path: Path, attempt: int, event: str, **fields) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    row = {"utc": datetime.now(timezone.utc).isoformat(), "attempt": attempt,
           "event": event, **fields}
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps(row, separators=(",", ":")), flush=True)


def _has_exact_persisted_session(config_path: Path, session: str) -> bool:
    """Check the private CLI state without returning or logging its credentials."""
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict) or set(data) != {session}:
        return False
    state = data.get(session)
    return (
        isinstance(state, dict)
        and state.get("name") == session
        and all(isinstance(state.get(key), str) and state[key]
                for key in ("token", "url", "endpoint"))
    )


def _safe_error_category(output: str) -> str:
    """Classify CLI output for audit logs without retaining raw text."""
    text = output.lower()
    if any(token in text for token in ("readtimeout", "timed out", "timeout")):
        return "timeout"
    for code in (502, 503, 504):
        if f"http {code}" in text:
            return f"http_{code}"
    if "allocation refused (precondition failed)" in text:
        return "precondition_failed"
    if any(token in text for token in ("no valid default credentials", "unauthorized", "authentication failed")):
        return "authentication"
    if any(token in text for token in ("permission denied", "read-only file system", "database is locked", "eio")):
        return "local_state_or_config"
    if any(token in text for token in ("quota", "compute unit", "usage limit")):
        return "quota_or_usage"
    return "unclassified"


def run_watch(approval: dict, cli: str, log_path: Path, *,
              config_path: Path,
              run=subprocess.run, now=time.time, sleep=time.sleep) -> int:
    if config_path is None:
        raise ValueError("an explicit persistent private CLI config path is required")
    if log_path.exists():
        raise ValueError("monitor log already exists; preserve it and use a new approved scope")
    if config_path.exists():
        raise ValueError("CLI config already exists; use a fresh private config for this scope")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    session = approval["session_name"]
    gpu = approval["gpu"]
    interval = approval["poll_interval_seconds"]
    request_timeout = approval["request_timeout_seconds"]
    start = now()
    max_end = min(start + approval["max_monitor_seconds"],
                  approval["scope_started_unix_seconds"] + approval["max_monitor_seconds"])
    attempt = 0
    _append_record(log_path, attempt, "monitor_started", session=session, gpu=gpu,
                   poll_interval_seconds=interval, max_monitor_seconds=approval["max_monitor_seconds"],
                   host_command_timeout_seconds=request_timeout,
                   other_sessions_touched=False)

    if not has_allocation_headroom(approval, now()):
        _append_record(log_path, attempt, "stopped_no_headroom",
                       remaining_scope_seconds=max(0, int(remaining_seconds(approval, now()))),
                       required_after_request_seconds=(approval["reserved_gpu_job_seconds"]
                           + approval["shutdown_audit_reserve_seconds"]
                           + approval["minimum_post_allocation_setup_seconds"]
                           + request_timeout))
        return 6

    while now() < max_end:
        if not has_allocation_headroom(approval, now()):
            _append_record(log_path, attempt, "stopped_no_headroom",
                           remaining_scope_seconds=max(0, int(remaining_seconds(approval, now()))),
                           required_after_request_seconds=(approval["reserved_gpu_job_seconds"]
                               + approval["shutdown_audit_reserve_seconds"]
                               + approval["minimum_post_allocation_setup_seconds"]
                               + request_timeout))
            return 6

        # The request itself is an allocation attempt and must fit inside the
        # polling window. Otherwise a slow 503/timeout could silently extend
        # monitoring beyond the approved ceiling.
        if now() + request_timeout > max_end:
            _append_record(log_path, attempt, "stopped_no_request_window",
                           remaining_monitor_seconds=max(0, int(max_end - now())),
                           request_timeout_seconds=request_timeout,
                           session=session)
            return 5

        attempt += 1
        command = [cli]
        if config_path is not None:
            command.extend(["--config", str(config_path)])
        command.extend(["--auth=adc", "new", "-s", session, "--gpu", gpu])
        launched = now()
        try:
            result = run(command,
                         env=env, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=request_timeout)
        except subprocess.TimeoutExpired:
            _append_record(log_path, attempt, "allocation_request_uncertain",
                           host_command_seconds=now() - launched,
                           polling_stopped=True, session=session)
            return 4
        except OSError:
            _append_record(log_path, attempt, "allocation_cli_unavailable",
                           polling_stopped=True)
            return 2

        if result.returncode == 0:
            if "session ready." in (result.stdout or "").lower():
                if not _has_exact_persisted_session(config_path, session):
                    _append_record(log_path, attempt, "session_state_not_persisted",
                                   polling_stopped=True, session=session,
                                   output_withheld=True)
                    return 3
                _append_record(log_path, attempt, "allocated_cli_ready",
                               session=session, requested_gpu=gpu,
                               host_command_seconds=now() - launched,
                               session_state_persisted=True,
                               hardware_verification="pending_notebook_01",
                               other_sessions_touched=False)
                return 0
            _append_record(log_path, attempt, "allocation_result_uncertain",
                           polling_stopped=True, session=session)
            return 3

        output = result.stdout or ""
        if _has_exact_persisted_session(config_path, session):
            _append_record(log_path, attempt, "session_state_persisted_after_cli_error",
                           polling_stopped=True, session=session,
                           error_category=_safe_error_category(output),
                           output_withheld=True)
            return 3
        error_category = _safe_error_category(output)
        if error_category == "timeout":
            _append_record(log_path, attempt, "allocation_request_uncertain",
                           polling_stopped=True, session=session,
                           error_category=error_category)
            return 4
        # Colab CLI 0.8.1 reports active-assignment and temporary usage/capacity
        # limits as a deterministic precondition failure. This is a refusal
        # (no session was allocated), so it is safe to retry after the same
        # bounded polling interval; do not stop or inspect other sessions.
        transient = error_category in {
            "http_502", "http_503", "http_504", "precondition_failed",
        }
        _append_record(log_path, attempt, "allocation_refused",
                       session=session, transient=transient,
                       host_command_seconds=now() - launched,
                       error_category=error_category,
                       named_status="not_queried_to_avoid_session_enumeration")
        if not transient:
            _append_record(log_path, attempt, "stopped_nontransient",
                           reason="allocation/auth/configuration error")
            return 2

        # Never catch up missed launches in a burst after a slow CLI call.
        next_attempt = launched + interval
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
    parser.add_argument("--config", required=True, type=Path,
                        help="Fresh private persistent Colab CLI sessions.json path")
    parser.add_argument("--log", required=True, type=Path,
                        help="Git-external append-only monitor log")
    args = parser.parse_args(argv)
    try:
        approval = load_approval(args.approval)
        return run_watch(approval, args.cli, args.log, config_path=args.config)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    sys.exit(main())
