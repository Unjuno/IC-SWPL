"""Run one training command while monitoring its durable checkpoint generations."""
import argparse
import json
from decimal import Decimal, InvalidOperation
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import time
from zipfile import BadZipFile

from .artifact_transfer import pack_runtime_artifacts, verify_runtime_artifacts
from .run import audit_training_checkpoint, file_sha, metrics_chain_digest, read_json, write_json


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


def export_milestone(run_dir, target, snapshot, threshold):
    """Freeze a published generation for CLI download while training continues.

    The trainer rotates generations. Copy the exact observed sidecar and payload,
    never a later pointer. A running snapshot grants no shutdown or resume rights.
    """
    folder = Path(run_dir).resolve(strict=True)
    output = Path(target).resolve()
    if output == folder or output.is_relative_to(folder):
        raise ValueError("milestone output must be outside the active run")
    name = snapshot["generation"]
    match = GENERATION.fullmatch(name)
    if (not match or int(match.group(1)) != snapshot["step"] or
            threshold not in (0, 1, 25, 50, 75) or snapshot["step"] < threshold
            or (threshold == 0 and snapshot["step"] != 0)):
        raise ValueError("invalid milestone or generation")
    output.mkdir(parents=True, exist_ok=True)
    tag = f"{folder.name}-after-{threshold:03d}"
    with tempfile.TemporaryDirectory(dir=output) as stage:
        frozen = Path(stage) / folder.name
        frozen.mkdir()
        for fn in (name, name + ".sha256", "run.json", "config.json", "status.json",
                   "data_manifest.json", "environment.json", "optimization_profile.json",
                   "optimization_decision.json"):
            if (folder / fn).is_symlink():
                raise ValueError("unexpected symlink in training run")
            shutil.copyfile(folder / fn, frozen / fn)
        (frozen / "training_state.pt.latest").write_bytes((name + "\n").encode("ascii"))
        if observe_latest_checkpoint(frozen) != snapshot or file_sha(frozen / name) != snapshot["sha256"]:
            raise ValueError("copied checkpoint or sidecar differs from observed generation")
        run = read_json(frozen / "run.json")
        if (run["command"] != "train" or folder.name != f"{run['arm']}_{run['seed']}"
                or read_json(frozen / "status.json")["state"] != "running"):
            raise ValueError("source is not the expected running training arm")
        # An update can finish between observing the pointer and reading the log.
        # Retain only the complete lines covered by this generation.
        log = folder / "train_metrics.jsonl"
        if log.is_symlink():
            raise ValueError("unexpected symlink in training log")
        with log.open("rb") as stream:
            lines = [stream.readline() for _ in range(snapshot["step"])]
        for i, line in enumerate(lines, 1):
            if not line.endswith(b"\n") or json.loads(line).get("step") != i:
                raise ValueError("incomplete or misordered training log prefix")
        metrics = b"".join(lines)
        (frozen / "train_metrics.jsonl").write_bytes(metrics)
        write_json(frozen / "milestone.json", {
            "schema": 1, "status": "interim_copy", "terminal_audit": False,
            "threshold": threshold, **snapshot, "metrics_offset": len(metrics),
            "metrics_sha": metrics_chain_digest(metrics),
        })
        bundle = pack_runtime_artifacts(frozen, output, tag)
    verify_runtime_artifacts(bundle["archive"], bundle["manifest"])
    return {"tag": tag, "archive_sha256": bundle["archive_sha256"], "step": snapshot["step"]}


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
                  graceful_seconds=120, milestone_root=None):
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
    milestones = []
    # Save the actual initialized controller when it is observed. Never
    # relabel a later or resumed update as the initialization.
    last_threshold = -1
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
                    threshold = max((k for k in (1, 25, 50, 75) if k <= snapshot["step"]), default=0)
                    if (milestone_root and threshold > last_threshold and not termination_sent
                            and now - start + 30 < deadline_seconds):
                        try:
                            receipt = export_milestone(folder, milestone_root, snapshot, threshold)
                        except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, BadZipFile) as exc:
                            # Rotation/copy errors must not orphan the supervised worker.
                            item = {"event": "interim_copy_failed", "step": snapshot["step"],
                                    "error": str(exc), "threshold": threshold}
                        else:
                            last_threshold = threshold
                            item = {"event": "interim_copy_available", **receipt}
                        _append_event(watch_path, item)
                        milestones.append(item)
                        print("Checkpoint transfer:", json.dumps(item), flush=True)
                        now = time.monotonic()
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
              "checkpoint_observations": events, "milestone_exports": milestones,
              "final_audit": independent}
    write_json(folder / "checkpoint_watch.json", report)
    if milestone_root:
        # Preserve completed and failed arms before starting the next one.
        # The notebook still requires its separate five-arm audit and export.
        tag = folder.name + "-terminal"
        bundle = pack_runtime_artifacts(folder, milestone_root, tag)
        verified = verify_runtime_artifacts(bundle["archive"], bundle["manifest"])
        item = {"event": "terminal_copy_available", "tag": tag,
                "status": independent["status"], "step": independent["step"],
                "archive_sha256": verified["archive_sha256"]}
        _append_event(watch_path, item)
        print("Checkpoint transfer:", json.dumps(item), flush=True)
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
    parser.add_argument("--milestone-root", type=Path,
                        help="Optional external directory for interim Colab CLI copies")
    parser.add_argument("command", nargs=argparse.REMAINDER,
                        help="training command after --")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if command and command[0] == "--":
        command = command[1:]
    raise SystemExit(run_monitored(command, args.run_dir,
                                  deadline_seconds=args.deadline_seconds,
                                  poll_seconds=args.poll_seconds, milestone_root=args.milestone_root))


if __name__ == "__main__":
    main()
