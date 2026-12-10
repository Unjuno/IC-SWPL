"""Run one training command while monitoring its durable checkpoint generations."""
import argparse
import json
from decimal import Decimal, InvalidOperation
import os
from pathlib import Path
import re
import signal
import subprocess
import time

from .run import audit_training_checkpoint, read_json, write_json


GENERATION = re.compile(r"^training_state\.step(\d{8})\.(\d{20})\.pt$")


def _deadline_seconds(value):
    """Accept positive whole-second values emitted as either 2700 or 2700.0."""
    try:
        seconds = Decimal(value)
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("deadline must be a positive whole number of seconds") from exc
    if not seconds.is_finite() or seconds <= 0 or seconds != seconds.to_integral_value():
        raise argparse.ArgumentTypeError("deadline must be a positive whole number of seconds")
    return int(seconds)


def observe_latest_checkpoint(run_dir):
    """Read the published pointer and checksum sidecar without loading model state."""
    folder = Path(run_dir)
    pointer = folder / "training_state.pt.latest"
    try:
        name = pointer.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return None
    match = GENERATION.fullmatch(name)
    if not match:
        return None
    payload = folder / name
    sidecar = Path(str(payload) + ".sha256")
    try:
        fields = sidecar.read_text(encoding="ascii").split()
        size = payload.stat().st_size
    except (OSError, UnicodeError):
        return None
    if (len(fields) != 2 or fields[1] != name
            or not re.fullmatch(r"[0-9a-f]{64}", fields[0]) or size <= 0):
        return None
    return {"generation": name, "step": int(match.group(1)),
            "sha256": fields[0], "bytes": size}


def verify_shutdown_audit(run_dir):
    """Require the CLI audit and this independent full restore audit to agree."""
    folder = Path(run_dir)
    cli_record = read_json(folder / "checkpoint_audit.json")
    if cli_record.get("state") != "passed" or not isinstance(cli_record.get("result"), dict):
        raise ValueError("training CLI checkpoint audit is absent or did not pass")
    independent = audit_training_checkpoint(folder)
    cli_result = cli_record["result"]
    keys = ("run_dir", "status", "arm", "seed", "configured_steps", "step", "timestamp",
            "path", "sha256", "metrics_offset", "metrics_sha256", "uncheckpointed_log_bytes",
            "base_sha", "fallback_generation", "inference_artifact_sha256")
    for key in keys:
        expected = os.fspath(independent[key]) if key in {"run_dir", "path"} else independent.get(key)
        actual = os.fspath(cli_result[key]) if key in {"run_dir", "path"} and cli_result.get(key) else cli_result.get(key)
        if actual != expected:
            raise ValueError(f"CLI and independent checkpoint audits disagree on {key}")
    return independent


def _append_event(path, event):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _tail(path, count=30):
    try:
        with path.open("rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            handle.seek(max(0, size - 128 * 1024))
            data = handle.read().decode("utf-8", errors="replace")
        return "".join(data.splitlines(keepends=True)[-count:])
    except OSError:
        return ""


def run_monitored(command, run_dir, *, deadline_seconds, poll_seconds=30,
                  graceful_seconds=120):
    """Launch training, track published snapshots, signal at deadline, and audit before return."""
    folder = Path(run_dir).resolve()
    if not command:
        raise ValueError("a training command is required")
    if type(deadline_seconds) is not int or deadline_seconds < 1:
        raise ValueError("deadline_seconds must be a positive integer")
    if type(poll_seconds) is not int or poll_seconds < 1:
        raise ValueError("poll_seconds must be a positive integer")
    log_path = folder.parent / (folder.name + ".training.log")
    watch_path = folder.parent / (folder.name + ".checkpoint-watch.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    last_generation = None
    last_checkpoint_elapsed = None
    events = []
    termination_sent = False
    with log_path.open("a", encoding="utf-8") as output:
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                                   cwd=Path(__file__).resolve().parents[1],
                                   start_new_session=(os.name != "nt"))
        try:
            while process.poll() is None:
                now = time.monotonic()
                snapshot = observe_latest_checkpoint(folder)
                if snapshot and snapshot["generation"] != last_generation:
                    event = {"event": "checkpoint_published", "elapsed_seconds": now - start,
                             **snapshot}
                    events.append(event)
                    _append_event(watch_path, event)
                    last_generation = snapshot["generation"]
                    last_checkpoint_elapsed = now - start
                    print(f"Checkpoint monitor: step {snapshot['step']} published "
                          f"({snapshot['bytes']} bytes; final restore audit pending).", flush=True)
                elif not folder.exists():
                    print("Checkpoint monitor: waiting for the training run to initialize.", flush=True)
                else:
                    try:
                        state = read_json(folder / "status.json").get("state", "status unavailable")
                    except (OSError, ValueError):
                        state = "status unavailable"
                    step_text = str(snapshot["step"]) if snapshot else "none"
                    checkpoint_age = (now - last_checkpoint_elapsed
                                      if last_checkpoint_elapsed is not None else None)
                    age_text = "n/a" if checkpoint_age is None else f"{checkpoint_age:.0f}s"
                    print(f"Checkpoint monitor: run={state}, last_step={step_text}, "
                          f"checkpoint_age={age_text}, elapsed={now-start:.0f}s.", flush=True)
                elapsed = now - start
                if elapsed >= deadline_seconds and not termination_sent:
                    event = {"event": "deadline_sigterm", "elapsed_seconds": elapsed,
                             "last_generation": last_generation}
                    events.append(event)
                    _append_event(watch_path, event)
                    print("Checkpoint monitor: cooperative deadline reached; sending SIGTERM.", flush=True)
                    process.send_signal(signal.SIGTERM)
                    termination_sent = True
                    graceful_deadline = time.monotonic() + graceful_seconds
                if termination_sent and process.poll() is None and time.monotonic() >= graceful_deadline:
                    raise RuntimeError("training process did not finalize after SIGTERM; keep the runtime available")
                if termination_sent:
                    wait_seconds = min(poll_seconds, 1)
                else:
                    wait_seconds = min(poll_seconds, max(0.01, deadline_seconds - elapsed))
                try:
                    process.wait(timeout=wait_seconds)
                except subprocess.TimeoutExpired:
                    pass
        except KeyboardInterrupt:
            if process.poll() is None:
                print("Checkpoint monitor interrupted; sending SIGTERM for orderly checkpoint finalization.", flush=True)
                process.send_signal(signal.SIGTERM)
                try:
                    process.wait(timeout=graceful_seconds)
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError("training process remains active after SIGTERM; keep the runtime available") from exc
        return_code = process.wait()

    final_snapshot = observe_latest_checkpoint(folder)
    if final_snapshot and final_snapshot["generation"] != last_generation:
        event = {"event": "checkpoint_published_before_exit",
                 "elapsed_seconds": time.monotonic() - start, **final_snapshot}
        events.append(event)
        _append_event(watch_path, event)
        print(f"Checkpoint monitor: final step {final_snapshot['step']} published before process exit.", flush=True)
    if not folder.is_dir():
        raise RuntimeError(f"training run directory was not created; preserve logs and inspect the approval ledger: {log_path}")
    independent = verify_shutdown_audit(folder)
    latest = observe_latest_checkpoint(folder)
    if not latest or latest["generation"] != Path(independent["path"]).name or latest["sha256"] != independent["sha256"]:
        raise RuntimeError("latest published checkpoint differs from the fully audited restorable generation; keep the runtime available")
    independent = json.loads(json.dumps(independent, default=os.fspath))
    report = {"schema": 1, "state": "passed", "command_exit_code": return_code,
              "watch_log": str(watch_path), "training_log": str(log_path),
              "checkpoint_observations": events, "final_audit": independent}
    write_json(folder / "checkpoint_watch.json", report)
    print(f"Checkpoint monitor: independent shutdown audit PASS at step {independent['step']}.", flush=True)
    if return_code:
        print(f"Training exited with code {return_code}; last checkpoint is audited and preserved.", flush=True)
    print("Training output tail:\n" + _tail(log_path), flush=True)
    return return_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--deadline-seconds", required=True, type=_deadline_seconds)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("command", nargs=argparse.REMAINDER,
                        help="training command after --")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if command and command[0] == "--":
        command = command[1:]
    raise SystemExit(run_monitored(command, args.run_dir,
                                  deadline_seconds=args.deadline_seconds,
                                  poll_seconds=args.poll_seconds))


if __name__ == "__main__":
    main()
