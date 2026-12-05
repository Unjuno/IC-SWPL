"""Fail-closed accounting for sequential jobs under one approved GPU budget."""
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid


SCHEMA = 1
JOB_SEQUENCE = ("f1_smoke", "minimum_profile", "f3_profile", "minimum_train")
JOB_COMMANDS = {"f1_smoke": "smoke", "minimum_profile": "profile",
                "f3_profile": "profile", "minimum_train": "train"}
JOB_RESERVATIONS = {"f1_smoke": 2700, "minimum_profile": 1800,
                    "f3_profile": 1800, "minimum_train": 2700}


def _reference_sha(reference):
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("approval reference is required for budget accounting")
    return hashlib.sha256(reference.strip().encode("utf-8")).hexdigest()


def _read(path, reference, total_seconds, command_budget_seconds):
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"schema": SCHEMA, "approval_reference_sha256": _reference_sha(reference),
                "approved_total_runtime_seconds": total_seconds,
                "approved_command_budget_seconds": command_budget_seconds,
                "entries": []}
    if (not isinstance(record, dict) or record.get("schema") != SCHEMA
            or record.get("approval_reference_sha256") != _reference_sha(reference)
            or record.get("approved_total_runtime_seconds") != total_seconds
            or record.get("approved_command_budget_seconds") != command_budget_seconds
            or not isinstance(record.get("entries"), list)):
        raise ValueError("approval budget ledger provenance/schema mismatch")
    for entry in record["entries"]:
        if (not isinstance(entry, dict) or entry.get("status") not in {"running", "complete", "failed"}
                or type(entry.get("charged_seconds")) is not int
                or entry["charged_seconds"] < 0):
            raise ValueError("approval budget ledger contains a malformed entry")
        if entry["status"] == "running":
            raise ValueError("previous approved job is unresolved; audit its run and ledger before continuing")
        if entry["status"] == "failed":
            raise ValueError("previous approved job failed; preserve its artifacts and stop this approval scope")
    stages=[entry.get("approval_job") for entry in record["entries"]]
    if tuple(stages)!=JOB_SEQUENCE[:len(stages)]:
        raise ValueError("approval ledger jobs do not match the fixed one-attempt sequence")
    return record


def _write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(record, handle, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def reserve(path, *, approval_reference, total_seconds, command_budget_seconds,
            reservation_seconds, command, approval_job, run_path):
    """Reserve one cooperative job deadline; stale reservations intentionally block."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for value, label in ((total_seconds, "total runtime"),
                         (command_budget_seconds, "command budget"),
                         (reservation_seconds, "job reservation")):
        if type(value) is not int or value <= 0:
            raise ValueError(f"approved {label} must be a positive integer")
    if command_budget_seconds > total_seconds or reservation_seconds > command_budget_seconds:
        raise ValueError("approved job reservation exceeds its runtime budget")
    if approval_job not in JOB_COMMANDS or JOB_COMMANDS[approval_job]!=command:
        raise ValueError("approval job does not match the command")
    if reservation_seconds!=JOB_RESERVATIONS[approval_job]:
        raise ValueError("job deadline differs from the fixed approved scope")
    lock = path.with_name(path.name + ".lock")
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise ValueError("approval budget ledger is locked or has an interrupted writer; audit before continuing") from exc
    try:
        os.write(descriptor, f"pid={os.getpid()}\n".encode("ascii"))
        os.fsync(descriptor)
        record = _read(path, approval_reference, total_seconds, command_budget_seconds)
        next_index=len(record["entries"])
        if next_index>=len(JOB_SEQUENCE) or approval_job!=JOB_SEQUENCE[next_index]:
            raise ValueError("job is out of order or retries are not included in this approval")
        charged = sum(entry["charged_seconds"] for entry in record["entries"])
        if charged + reservation_seconds > command_budget_seconds:
            raise ValueError("approved command budget would be exceeded")
        entry_id = hashlib.sha256(str(Path(run_path).resolve()).encode("utf-8")).hexdigest()
        if any(entry.get("id") == entry_id for entry in record["entries"]):
            raise ValueError("this output path already consumed an approved job reservation")
        record["entries"].append({"id": entry_id, "command": str(command),
            "approval_job": approval_job,
            "run_path": str(Path(run_path).resolve()), "reserved_seconds": reservation_seconds,
            "charged_seconds": reservation_seconds, "actual_seconds": None,
            "status": "running", "started_unix_seconds": int(time.time())})
        _write(path, record)
        return entry_id
    finally:
        os.close(descriptor)
        lock.unlink(missing_ok=True)


def audit(path, *, approval_reference, total_seconds, command_budget_seconds):
    """Verify a terminal ledger and bind every entry to its run/status artifacts."""
    path=Path(path)
    if path.with_name(path.name+".lock").exists():
        raise ValueError("approval budget ledger has an active or stale writer lock")
    try:
        record=json.loads(path.read_text(encoding="utf-8"))
    except (OSError,UnicodeError,json.JSONDecodeError) as exc:
        raise ValueError("approval budget ledger is missing or unreadable") from exc
    if (not isinstance(record,dict) or record.get("schema")!=SCHEMA
            or record.get("approval_reference_sha256")!=_reference_sha(approval_reference)
            or record.get("approved_total_runtime_seconds")!=total_seconds
            or record.get("approved_command_budget_seconds")!=command_budget_seconds
            or not isinstance(record.get("entries"),list)):
        raise ValueError("approval budget ledger provenance/schema mismatch")
    entries=record["entries"]
    if not entries or len(entries)>len(JOB_SEQUENCE):
        raise ValueError("approval budget ledger has no jobs or too many jobs")
    if any(not isinstance(entry,dict) for entry in entries):
        raise ValueError("approval budget ledger contains a malformed job")
    if [entry.get("approval_job") for entry in entries]!=list(JOB_SEQUENCE[:len(entries)]):
        raise ValueError("approval budget ledger job sequence is invalid")
    if any(entry.get("status")=="running" for entry in entries):
        raise ValueError("approval budget ledger contains an unresolved job")
    if any(entry.get("status")=="failed" for entry in entries[:-1]):
        raise ValueError("approval budget ledger continued after a failed job")
    charged=0
    failed=[]
    for entry in entries:
        stage=entry["approval_job"]
        if (entry.get("command")!=JOB_COMMANDS[stage]
                or entry.get("reserved_seconds")!=JOB_RESERVATIONS[stage]
                or entry.get("status") not in {"complete","failed"}
                or type(entry.get("charged_seconds")) is not int
                or type(entry.get("actual_seconds")) is not int
                or entry["actual_seconds"]<0
                or entry["charged_seconds"]!=max(entry["reserved_seconds"],entry["actual_seconds"])):
            raise ValueError("approval budget ledger entry is malformed")
        if not isinstance(entry.get("run_path"),str) or not entry["run_path"]:
            raise ValueError("approval budget ledger run path is missing")
        run_path=Path(entry["run_path"]).resolve()
        expected_id=hashlib.sha256(str(run_path).encode("utf-8")).hexdigest()
        if entry.get("id")!=expected_id:
            raise ValueError("approval budget ledger run identity is invalid")
        run_file=run_path/"run.json"
        status_file=run_path/"status.json"
        try:
            run=json.loads(run_file.read_text(encoding="utf-8"))
            status=json.loads(status_file.read_text(encoding="utf-8"))
        except (OSError,UnicodeError,json.JSONDecodeError) as exc:
            raise ValueError("approved job run metadata/status is missing or unreadable") from exc
        approval=run.get("execution_approval")
        if (run.get("command")!=entry["command"] or status.get("state")!=entry["status"]
                or not isinstance(approval,dict)
                or approval.get("ledger_entry_id")!=entry.get("id")
                or approval.get("ledger_path")!=str(path.resolve())
                or approval.get("approved_total_runtime_seconds")!=total_seconds
                or approval.get("approved_command_budget_seconds")!=command_budget_seconds
                or _reference_sha(approval.get("reference"))!=record["approval_reference_sha256"]):
            raise ValueError("approved job provenance/status does not match the ledger")
        charged+=entry["charged_seconds"]
        if entry["status"]=="failed":
            failed.append(stage)
    if charged>command_budget_seconds or charged>total_seconds:
        raise ValueError("approval budget ledger exceeds its approved runtime")
    return {"path":str(path.resolve()),"job_count":len(entries),
            "charged_seconds":charged,"remaining_command_seconds":command_budget_seconds-charged,
            "jobs":[{key:entry[key] for key in ("approval_job","command","status",
                "reserved_seconds","actual_seconds","charged_seconds","run_path")} for entry in entries],
            "failed_jobs":failed}


def finish(path, *, entry_id, elapsed_seconds, succeeded):
    """Finalize a reservation, charging at least its deadline and all observed overrun."""
    path = Path(path)
    lock = path.with_name(path.name + ".lock")
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise ValueError("approval budget ledger is locked; preserve artifacts and audit manually") from exc
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("schema") != SCHEMA or not isinstance(record.get("entries"), list):
            raise ValueError("approval budget ledger is malformed")
        entry = next((item for item in record["entries"] if item.get("id") == entry_id), None)
        if entry is None or entry.get("status") != "running":
            raise ValueError("approval budget reservation is missing or already finalized")
        actual = max(0, math.ceil(float(elapsed_seconds)))
        entry["actual_seconds"] = actual
        entry["charged_seconds"] = max(entry["reserved_seconds"], actual)
        entry["status"] = "complete" if succeeded else "failed"
        entry["finished_unix_seconds"] = int(time.time())
        _write(path, record)
    finally:
        os.close(descriptor)
        lock.unlink(missing_ok=True)
