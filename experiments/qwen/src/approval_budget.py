"""Fail-closed accounting for sequential jobs under one approved GPU budget."""
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid


SCHEMA = 3
SHUTDOWN_RESERVE_SECONDS = 900
MINIMUM_POST_ALLOCATION_SETUP_SECONDS = 4_200
JOB_SEQUENCE = ("f1_smoke", "minimum_profile", "f3_profile", "minimum_train")
LOCAL_MINIMUM_EVAL_SEQUENCE = ("dev_eval_frozen", "dev_eval_swpl_corr",
                               "dev_eval_swpl_corr_ind_eval", "dev_eval_swpl_corr_mean_eval")
NORMAL_LOCAL_EVAL_METHOD_ARMS = ("swpl_corr", "swpl_ind", "swpl_static", "det", "lora",
                                 "swpl_corr_ind_eval", "swpl_corr_mean_eval")
NORMAL_LOCAL_EVAL_ARMS = ("frozen",) + NORMAL_LOCAL_EVAL_METHOD_ARMS
NORMAL_LOCAL_EVAL_SEEDS = (101, 102, 103)
JOB_SEQUENCES = {"development": JOB_SEQUENCE,
                 # Establish minimum-run viability before spending on the normal profile.
                 "minimum_development": ("f1_smoke", "minimum_profile", "minimum_train"),
                 # Profile the normal shape separately, then authorize one seed per bounded scope.
                 "normal_f3_profile": ("f1_smoke", "f3_profile"),
                 "minimum_train_resume": ("minimum_train",),
                 "local_minimum_dev_eval": LOCAL_MINIMUM_EVAL_SEQUENCE,
                 "local_minimum_dev_eval_bf16": LOCAL_MINIMUM_EVAL_SEQUENCE}
JOB_COMMANDS = {"f1_smoke": "smoke", "minimum_profile": "profile",
                "f3_profile": "profile", "minimum_train": "train",
                "dev_eval_frozen": "eval", "dev_eval_swpl_corr": "eval",
                "dev_eval_swpl_corr_ind_eval": "eval",
                "dev_eval_swpl_corr_mean_eval": "eval"}
JOB_RESERVATIONS = {"f1_smoke": 2700, "minimum_profile": 1800,
                    "f3_profile": 3600, "minimum_train": 2700,
                    "dev_eval_frozen": 2700, "dev_eval_swpl_corr": 2700,
                    "dev_eval_swpl_corr_ind_eval": 2700,
                    "dev_eval_swpl_corr_mean_eval": 2700}


def require_minimum_setup_headroom(scope, minimum_seconds=MINIMUM_POST_ALLOCATION_SETUP_SECONDS):
    """Fail before model/data/GPU work if the approved initial setup runway is gone."""
    if not isinstance(scope, dict):
        raise ValueError("approval scope must be a mapping")
    if type(minimum_seconds) is not int or minimum_seconds <= 0:
        raise ValueError("minimum setup reserve must be a positive integer")
    available = scope.get("available_setup_seconds")
    if type(available) is not int or available < minimum_seconds:
        raise ValueError(
            f"approved scope has {available!r} setup seconds; "
            f"at least {minimum_seconds} are required before starting")
    return scope
NORMAL_F3_ARMS = ("swpl_corr", "swpl_ind", "swpl_static", "det", "lora")
NORMAL_F3_SEEDS = (101, 102, 103)
# The R6 emulated-BF16 T4 profile measured 78.603 and 78.691 s per
# accumulated update. Keep its 100-update time budget out of native runs.
T4_F3_JOB_SECONDS = 9_900
T4_F3_COMMAND_SECONDS = T4_F3_JOB_SECONDS * len(NORMAL_F3_ARMS)
T4_F3_TOTAL_SECONDS = T4_F3_COMMAND_SECONDS + 9_000

# See plans/primary-seeds-4b-20261226.json. A one-arm replication cannot
# complete the five-arm scope. Even the two CPU and GPU ledgers are distinct.
PRIMARY_SEEDS = (102, 103)
PRIMARY_EVAL_ARMS = ("swpl_corr", "swpl_corr_ind_eval", "swpl_corr_mean_eval")
PRIMARY_TRAIN_SCOPES = {seed: f"normal_f3_seed_t4_primary_{seed}" for seed in PRIMARY_SEEDS}
PRIMARY_EVAL_SCOPES = {seed: f"local_normal_dev_eval_bf16_primary_seed_{seed}" for seed in PRIMARY_SEEDS}
PRIMARY_TRAIN_LIMITS = (16_200, 9_900)
PRIMARY_EVAL_LIMITS = (9_900, 8_100)
PRIMARY_EVAL_JOB_SECONDS = 2_700


def _check_primary_limits(scope, total, commands):
    if scope in PRIMARY_TRAIN_SCOPES.values():
        expected = PRIMARY_TRAIN_LIMITS
    elif scope in PRIMARY_EVAL_SCOPES.values():
        expected = PRIMARY_EVAL_LIMITS
    else:
        return
    if (type(total) is not int or type(commands) is not int or (total, commands) != expected):
        raise ValueError("supplemental primary scope requires its exact time limits")


def normal_training_scope(seed, t4=False):
    if seed not in NORMAL_F3_SEEDS:
        raise ValueError("unsupported normal training seed")
    return f"normal_f3_seed_t4_{seed}" if t4 else f"normal_f3_seed_{seed}"


def normal_training_job(arm, seed, t4=False):
    if arm not in NORMAL_F3_ARMS or seed not in NORMAL_F3_SEEDS:
        raise ValueError("unsupported normal training arm or seed")
    return f"normal_f3_t4_train_{arm}_{seed}" if t4 else f"normal_f3_train_{arm}_{seed}"


def check_normal_training_limits(scope, seed, config, total_seconds, command_seconds):
    if scope in PRIMARY_TRAIN_SCOPES.values():
        _check_primary_limits(scope, total_seconds, command_seconds)
        if (type(seed) is not int or scope != PRIMARY_TRAIN_SCOPES.get(seed)
                or config.get("dtype") != "bfloat16"
                or config.get("max_job_seconds") != T4_F3_JOB_SECONDS
                or config.get("recompute") is not True
                or config.get("attention_backend") != "sdpa"
                or config.get("optimizer_backend") != "default"):
            raise ValueError("supplemental primary seed or T4 profile setting mismatch")
        return True
    t4 = scope == normal_training_scope(seed, True)
    if (scope != normal_training_scope(seed, t4) or (t4 and config.get("dtype") != "bfloat16")
            or config.get("max_job_seconds") != (T4_F3_JOB_SECONDS if t4 else 7_200)
            or total_seconds != (T4_F3_TOTAL_SECONDS if t4 else 45_000)
            or command_seconds != (T4_F3_COMMAND_SECONDS if t4 else 36_000)):
        raise ValueError("normal-F3 seed scope requires matching device and fixed time limits")
    return t4


def require_training_profile_device(scope, measured):
    """Bind the longer training scope to recorded T4 emulation on the actual device."""
    expected = scope.startswith("normal_f3_seed_t4_")
    observed = measured.get("gpu") == "Tesla T4"
    if (expected != observed or expected and
            (measured.get("device") != "cuda" or measured.get("gpu_compute_capability") != [7, 5]
             or measured.get("bf16_supported") is not True)):
        raise ValueError("training budget and measured T4 hardware do not match")


JOB_SEQUENCES["local_normal_dev_eval_baseline"] = ("normal_dev_eval_frozen_101",)
JOB_COMMANDS["normal_dev_eval_frozen_101"] = "eval"
JOB_RESERVATIONS["normal_dev_eval_frozen_101"] = 2700
for _seed in NORMAL_LOCAL_EVAL_SEEDS:
    _scope = f"local_normal_dev_eval_seed_{_seed}"
    _jobs = tuple(f"normal_dev_eval_{_arm}_{_seed}" for _arm in NORMAL_LOCAL_EVAL_METHOD_ARMS)
    JOB_SEQUENCES[_scope] = _jobs
    for _job in _jobs:
        JOB_COMMANDS[_job] = "eval"
        JOB_RESERVATIONS[_job] = 2700

JOB_SEQUENCES["local_normal_dev_eval_bf16_baseline"] = ("normal_bf16_dev_eval_frozen_101",)
JOB_COMMANDS["normal_bf16_dev_eval_frozen_101"] = "eval"
JOB_RESERVATIONS["normal_bf16_dev_eval_frozen_101"] = 2700
for _seed in NORMAL_LOCAL_EVAL_SEEDS:
    _scope = f"local_normal_dev_eval_bf16_seed_{_seed}"
    _jobs = tuple(f"normal_bf16_dev_eval_{_arm}_{_seed}" for _arm in NORMAL_LOCAL_EVAL_METHOD_ARMS)
    JOB_SEQUENCES[_scope] = _jobs
    for _job in _jobs:
        JOB_COMMANDS[_job] = "eval"
        JOB_RESERVATIONS[_job] = 2700

CPU_RUNTIME_PROBE_SCOPE = "local_cpu_runtime_probe_bf16"
CPU_RUNTIME_PROBE_JOB = "cpu_runtime_probe_bf16"
CPU_RUNTIME_PROBE_DEADLINE_SECONDS = 1740
JOB_SEQUENCES[CPU_RUNTIME_PROBE_SCOPE] = (CPU_RUNTIME_PROBE_JOB,)
JOB_COMMANDS[CPU_RUNTIME_PROBE_JOB] = "runtime-probe"
JOB_RESERVATIONS[CPU_RUNTIME_PROBE_JOB] = 1800

for _seed in NORMAL_F3_SEEDS:
    _scope = normal_training_scope(_seed)
    _jobs = tuple(normal_training_job(_arm, _seed) for _arm in NORMAL_F3_ARMS)
    JOB_SEQUENCES[_scope] = _jobs
    for _job in _jobs:
        JOB_COMMANDS[_job] = "train"
        # Stage15's measured 10-update minimum took 135 s with grad_accum=4.
        # Scaling 10 -> 100 updates and 4 -> 16 accumulation gives a 5,400 s
        # candidate; reserve 7,200 s/arm before the normal profile provides a
        # direct per-update estimate. This remains a cooperative deadline.
        JOB_RESERVATIONS[_job] = 7200
    _t4_jobs = tuple(normal_training_job(_arm, _seed, True) for _arm in NORMAL_F3_ARMS)
    JOB_SEQUENCES[normal_training_scope(_seed, True)] = _t4_jobs
    for _job in _t4_jobs:
        JOB_COMMANDS[_job] = "train"
        JOB_RESERVATIONS[_job] = T4_F3_JOB_SECONDS


for _seed in PRIMARY_SEEDS:
    JOB_SEQUENCES[PRIMARY_TRAIN_SCOPES[_seed]] = (normal_training_job("swpl_corr", _seed, True),)
    JOB_SEQUENCES[PRIMARY_EVAL_SCOPES[_seed]] = tuple(
        f"normal_bf16_dev_eval_{arm}_{_seed}" for arm in PRIMARY_EVAL_ARMS)


def _reference_sha(reference):
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("approval reference is required for budget accounting")
    return hashlib.sha256(reference.strip().encode("utf-8")).hexdigest()


def _validate_limits(approval_reference, total_seconds, command_budget_seconds):
    _reference_sha(approval_reference)
    if type(total_seconds) is not int or total_seconds <= 0:
        raise ValueError("approved total runtime must be a positive integer")
    if type(command_budget_seconds) is not int or command_budget_seconds <= 0:
        raise ValueError("approved command budget must be a positive integer")
    if command_budget_seconds + SHUTDOWN_RESERVE_SECONDS > total_seconds:
        raise ValueError("approved command budget must leave the fixed shutdown reserve")


def _is_local_eval_scope(scope_kind):
    return (scope_kind in {"local_minimum_dev_eval", "local_minimum_dev_eval_bf16"}
            or scope_kind.startswith("local_normal_dev_eval_"))


def _scope_job_seconds(scope_kind, local_eval_job_seconds=None):
    if scope_kind in PRIMARY_EVAL_SCOPES.values() and local_eval_job_seconds != PRIMARY_EVAL_JOB_SECONDS:
        raise ValueError("supplemental primary evaluation requires 2700 seconds per job")
    if scope_kind in {"local_minimum_dev_eval", "local_minimum_dev_eval_bf16"}:
        seconds = 2700 if local_eval_job_seconds is None else local_eval_job_seconds
        if type(seconds) is not int or seconds < 2700:
            raise ValueError("local evaluation job reservation must be at least 2700 seconds")
        return seconds
    if scope_kind.startswith("local_normal_dev_eval_"):
        if type(local_eval_job_seconds) is not int or local_eval_job_seconds < 2700:
            raise ValueError("normal local evaluation requires an explicit per-job deadline of at least 2700 seconds")
        return local_eval_job_seconds
    if local_eval_job_seconds is not None:
        raise ValueError("extended local evaluation reservation requires its dedicated scope")
    return None


def _local_eval_dtype(scope_kind):
    if scope_kind == CPU_RUNTIME_PROBE_SCOPE:
        return "bfloat16"
    if scope_kind == "local_minimum_dev_eval_bf16" or scope_kind.startswith("local_normal_dev_eval_bf16_"):
        return "bfloat16"
    if scope_kind == "local_minimum_dev_eval" or scope_kind.startswith("local_normal_dev_eval_"):
        return "float32"
    return None


def _reservation_for(scope_kind, stage, local_eval_job_seconds=None):
    if _is_local_eval_scope(scope_kind):
        return _scope_job_seconds(scope_kind, local_eval_job_seconds)
    return JOB_RESERVATIONS[stage]


def initialize_scope(path, *, approval_reference, total_seconds, command_budget_seconds,
                     scope_kind="development", started_unix_seconds=None,
                     local_eval_job_seconds=None):
    """Persist one non-resettable wall-clock scope before data/model/GPU operations."""
    _validate_limits(approval_reference, total_seconds, command_budget_seconds)
    _check_primary_limits(scope_kind, total_seconds, command_budget_seconds)
    if scope_kind not in JOB_SEQUENCES:
        raise ValueError("unknown approved job sequence")
    local_eval_job_seconds = _scope_job_seconds(scope_kind, local_eval_job_seconds)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise ValueError("approval budget ledger is locked or has an interrupted writer; audit before continuing") from exc
    try:
        os.write(descriptor, f"pid={os.getpid()}\n".encode("ascii"))
        os.fsync(descriptor)
        if path.exists():
            record = _read(path, approval_reference, total_seconds, command_budget_seconds,scope_kind)
            default_local_seconds=2700 if scope_kind in {"local_minimum_dev_eval",
                "local_minimum_dev_eval_bf16"} else None
            persisted_job_seconds=record.get("local_eval_job_seconds",default_local_seconds)
            if persisted_job_seconds!=local_eval_job_seconds:
                raise ValueError("local evaluation job deadline differs from the persisted approval scope")
            started = record.get("scope_started_unix_seconds")
            if type(started) is not int or started <= 0:
                raise ValueError("approval scope start is missing; do not reset the approved clock")
            if started > int(time.time()) + 5:
                raise ValueError("persisted approval scope start is in the future")
            if started_unix_seconds is not None and started != started_unix_seconds:
                raise ValueError("approval scope start differs from the persisted approval ledger")
        else:
            started = int(time.time()) if started_unix_seconds is None else started_unix_seconds
            if type(started) is not int or started <= 0 or started > int(time.time()) + 5:
                raise ValueError("approval scope start timestamp is invalid or in the future")
            record = {"schema": SCHEMA,
                "approval_reference_sha256": _reference_sha(approval_reference),
                "approved_total_runtime_seconds": total_seconds,
                "approved_command_budget_seconds": command_budget_seconds,
                "scope_kind":scope_kind,
                "local_eval_job_seconds":local_eval_job_seconds,
                "scope_started_unix_seconds": started,
                "entries": []}
            _write(path, record)
        now = int(time.time())
        deadline = started + total_seconds - SHUTDOWN_RESERVE_SECONDS
        remaining = deadline - now
        sequence=JOB_SEQUENCES[record["scope_kind"]]
        remaining_jobs = sum(_reservation_for(scope_kind,stage,local_eval_job_seconds)
                             for stage in sequence[len(record["entries"]):])
        available_setup = remaining - remaining_jobs
        if available_setup < 0:
            raise ValueError("approved scope no longer has time for remaining jobs and shutdown reserve")
        return {"path": str(path.resolve()), "scope_started_unix_seconds": started,
                "scope_deadline_unix_seconds": deadline,
                "shutdown_reserve_seconds": SHUTDOWN_RESERVE_SECONDS,
                "remaining_work_seconds": remaining,
                "remaining_job_reservations_seconds": remaining_jobs,
                "available_setup_seconds": available_setup}
    finally:
        os.close(descriptor)
        lock.unlink(missing_ok=True)


def _read(path, reference, total_seconds, command_budget_seconds, scope_kind):
    _check_primary_limits(scope_kind, total_seconds, command_budget_seconds)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"schema": SCHEMA, "approval_reference_sha256": _reference_sha(reference),
                "approved_total_runtime_seconds": total_seconds,
                "approved_command_budget_seconds": command_budget_seconds,
                "scope_kind":scope_kind,
                "scope_started_unix_seconds": None,
                "entries": []}
    if (not isinstance(record, dict) or record.get("schema") != SCHEMA
            or record.get("approval_reference_sha256") != _reference_sha(reference)
            or record.get("approved_total_runtime_seconds") != total_seconds
            or record.get("approved_command_budget_seconds") != command_budget_seconds
            or record.get("scope_kind")!=scope_kind
            or scope_kind not in JOB_SEQUENCES
            or (record.get("scope_started_unix_seconds") is not None
                and (type(record["scope_started_unix_seconds"]) is not int
                     or record["scope_started_unix_seconds"] <= 0))
            or not isinstance(record.get("entries"), list)):
        raise ValueError("approval budget ledger provenance/schema mismatch")
    default_local_seconds=2700 if scope_kind in {"local_minimum_dev_eval",
        "local_minimum_dev_eval_bf16"} else None
    local_seconds=record.get("local_eval_job_seconds",default_local_seconds)
    if local_seconds!=_scope_job_seconds(scope_kind,local_seconds):
        raise ValueError("approval budget ledger local evaluation deadline is malformed")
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
    sequence=JOB_SEQUENCES[scope_kind]
    if tuple(stages)!=sequence[:len(stages)]:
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
            reservation_seconds, scope_started_unix_seconds, command, approval_job, run_path,
            scope_kind="development"):
    """Reserve one cooperative job deadline; stale reservations intentionally block."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for value, label in ((total_seconds, "total runtime"),
                         (command_budget_seconds, "command budget"),
                         (reservation_seconds, "job reservation")):
        if type(value) is not int or value <= 0:
            raise ValueError(f"approved {label} must be a positive integer")
    if command_budget_seconds + SHUTDOWN_RESERVE_SECONDS > total_seconds or reservation_seconds > command_budget_seconds:
        raise ValueError("approved job reservation exceeds its runtime budget")
    if approval_job not in JOB_COMMANDS or JOB_COMMANDS[approval_job]!=command:
        raise ValueError("approval job does not match the command")
    lock = path.with_name(path.name + ".lock")
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise ValueError("approval budget ledger is locked or has an interrupted writer; audit before continuing") from exc
    try:
        os.write(descriptor, f"pid={os.getpid()}\n".encode("ascii"))
        os.fsync(descriptor)
        if scope_kind not in JOB_SEQUENCES:
            raise ValueError("unknown approved job sequence")
        record = _read(path, approval_reference, total_seconds, command_budget_seconds,scope_kind)
        scope_started = record.get("scope_started_unix_seconds")
        if (type(scope_started) is not int or scope_started <= 0
                or scope_started != scope_started_unix_seconds):
            raise ValueError("approval scope clock must be initialized and persisted before reserving a job")
        scope_deadline = scope_started + total_seconds - SHUTDOWN_RESERVE_SECONDS
        next_index=len(record["entries"])
        sequence=JOB_SEQUENCES[scope_kind]
        if next_index>=len(sequence) or approval_job!=sequence[next_index]:
            raise ValueError("job is out of order or retries are not included in this approval")
        default_local_seconds=(2700 if scope_kind in {"local_minimum_dev_eval",
            "local_minimum_dev_eval_bf16"} else None)
        local_seconds=record.get("local_eval_job_seconds",default_local_seconds)
        expected_reservation=_reservation_for(scope_kind,approval_job,local_seconds)
        if reservation_seconds!=expected_reservation:
            raise ValueError("job deadline differs from the persisted approval scope")
        remaining_job_reservations=sum(_reservation_for(scope_kind,stage,local_seconds)
                                       for stage in sequence[next_index:])
        if int(time.time()) + remaining_job_reservations > scope_deadline:
            raise ValueError("not enough approved wall-clock time remains for this and all later jobs plus shutdown reserve")
        charged = sum(entry["charged_seconds"] for entry in record["entries"])
        if charged + reservation_seconds > command_budget_seconds:
            raise ValueError("approved command budget would be exceeded")
        entry_id = hashlib.sha256(str(Path(run_path).resolve()).encode("utf-8")).hexdigest()
        if any(entry.get("id") == entry_id for entry in record["entries"]):
            raise ValueError("this output path already consumed an approved job reservation")
        record["entries"].append({"id": entry_id, "command": str(command),
            "approval_job": approval_job,
            "scope_kind":scope_kind,
            "local_eval_job_seconds":local_seconds,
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
    scope_started=record.get("scope_started_unix_seconds")
    if type(scope_started) is not int or scope_started<=0:
        raise ValueError("approval budget ledger has no persisted scope start")
    scope_kind=record.get("scope_kind")
    if scope_kind not in JOB_SEQUENCES:
        raise ValueError("approval budget ledger has an unknown job sequence")
    _check_primary_limits(scope_kind, total_seconds, command_budget_seconds)
    default_local_seconds=(2700 if scope_kind in {"local_minimum_dev_eval",
        "local_minimum_dev_eval_bf16"} else None)
    local_seconds=record.get("local_eval_job_seconds",default_local_seconds)
    if local_seconds!=_scope_job_seconds(scope_kind,local_seconds):
        raise ValueError("approval budget ledger local evaluation deadline is malformed")
    sequence=JOB_SEQUENCES[scope_kind]
    entries=record["entries"]
    if not entries or len(entries)>len(sequence):
        raise ValueError("approval budget ledger has no jobs or too many jobs")
    if any(not isinstance(entry,dict) for entry in entries):
        raise ValueError("approval budget ledger contains a malformed job")
    if [entry.get("approval_job") for entry in entries]!=list(sequence[:len(entries)]):
        raise ValueError("approval budget ledger job sequence is invalid")
    if any(entry.get("status")=="running" for entry in entries):
        raise ValueError("approval budget ledger contains an unresolved job")
    if any(entry.get("status")=="failed" for entry in entries[:-1]):
        raise ValueError("approval budget ledger continued after a failed job")
    charged=0
    failed=[]
    for entry in entries:
        stage=entry["approval_job"]
        expected_reservation=_reservation_for(scope_kind,stage,local_seconds)
        if (entry.get("command")!=JOB_COMMANDS[stage]
                or entry.get("scope_kind")!=scope_kind
                or entry.get("local_eval_job_seconds",local_seconds)!=local_seconds
                or entry.get("reserved_seconds")!=expected_reservation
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
        expected_eval_dtype=_local_eval_dtype(scope_kind)
        expected_command_deadline=(CPU_RUNTIME_PROBE_DEADLINE_SECONDS
            if scope_kind==CPU_RUNTIME_PROBE_SCOPE else expected_reservation)
        precision_bound=(scope_kind=="local_minimum_dev_eval_bf16"
            or scope_kind.startswith("local_normal_dev_eval_bf16_")
            or scope_kind==CPU_RUNTIME_PROBE_SCOPE
            or expected_reservation>JOB_RESERVATIONS[stage])
        if (precision_bound
                and (run.get("command")!=JOB_COMMANDS[stage] or run.get("device")!="cpu"
                     or run.get("evaluation_dtype")!=expected_eval_dtype
                     or run.get("job_deadline_seconds")!=expected_command_deadline)):
            message=("CPU FP32 run provenance does not match the extended sensitivity scope"
                     if scope_kind=="local_minimum_dev_eval"
                     or scope_kind.startswith("local_normal_dev_eval_seed_")
                     else "local evaluation lacks scope-matched CPU precision provenance")
            raise ValueError(message)
        if precision_bound and status.get("state")=="complete":
            try:
                environment=json.loads((run_path/"environment.json").read_text(encoding="utf-8"))
                artifact_name="runtime_probe.json" if scope_kind==CPU_RUNTIME_PROBE_SCOPE else "summary.json"
                summary=json.loads((run_path/artifact_name).read_text(encoding="utf-8"))
                config=(json.loads((run_path/"config.json").read_text(encoding="utf-8"))
                    if scope_kind==CPU_RUNTIME_PROBE_SCOPE else None)
            except (OSError,UnicodeError,json.JSONDecodeError) as exc:
                raise ValueError("precision-bound evaluation lacks environment/summary evidence") from exc
            if (environment.get("device")!="cpu"
                    or (summary.get("evaluation_dtype") if scope_kind!=CPU_RUNTIME_PROBE_SCOPE
                        else summary.get("dtype"))!=expected_eval_dtype):
                raise ValueError("completed evaluation artifacts do not confirm scope-matched CPU precision")
            if scope_kind==CPU_RUNTIME_PROBE_SCOPE:
                probe_config=run.get("runtime_probe_config",{})
                candidates=summary.get("candidate_results")
                config_sha=hashlib.sha256(json.dumps(config,ensure_ascii=False,sort_keys=True,
                    separators=(",",":")).encode()).hexdigest()
                valid_candidates=(isinstance(candidates,list) and len(candidates)==4
                    and all(isinstance(row,dict) for row in candidates)
                    and [row.get("torch_num_threads") for row in candidates]==[1,4,8,16]
                    and all(isinstance(row.get("samples"),list) and len(row["samples"])==2
                        and all(isinstance(sample,dict) and isinstance(
                            sample.get("token_sequence_sha256"),str)
                            and len(sample["token_sequence_sha256"])==64
                            for sample in row["samples"])
                        and len({sample["token_sequence_sha256"] for sample in row["samples"]})==1
                        for row in candidates))
                all_hashes=({sample["token_sequence_sha256"] for row in candidates
                    for sample in row["samples"]} if valid_candidates else set())
                if (summary.get("state")!="complete"
                        or summary.get("development_data_accessed") is not False
                        or summary.get("answer_scoring_performed") is not False
                        or summary.get("device")!="cpu"
                        or summary.get("prompt_target_tokens")!=128
                        or summary.get("max_new_tokens")!=32
                        or summary.get("warmup_repeats")!=1
                        or summary.get("measurement_repeats")!=2
                        or summary.get("model_weights_unchanged") is not True
                        or not summary.get("model_weight_sha256_before")
                        or summary.get("model_weight_sha256_before")!=summary.get("model_weight_sha256_after")
                        or config_sha!=run.get("config_sha")
                        or summary.get("model_id")!=config.get("model",{}).get("id")
                        or summary.get("model_revision")!=config.get("model",{}).get("revision")
                        or summary.get("tokenizer_id")!=config.get("tokenizer",{}).get("id")
                        or summary.get("tokenizer_revision")!=config.get("tokenizer",{}).get("revision")
                        or summary.get("all_measured_token_sequences_identical_across_candidates") is not True
                        or not valid_candidates or len(all_hashes)!=1
                        or probe_config.get("thread_counts")!=[1,4,8,16]
                        or probe_config.get("prompt_target_tokens")!=128
                        or probe_config.get("max_new_tokens")!=32
                        or probe_config.get("warmup_repeats")!=1
                        or probe_config.get("measurement_repeats")!=2
                        or probe_config.get("local_files_only") is not True
                        or probe_config.get("task_scoring") is not False
                        or probe_config.get("development_data_accessed") is not False):
                    raise ValueError("completed CPU timing probe artifact is malformed, inconsistent, or includes task scoring")
        approval=run.get("execution_approval")
        if (run.get("command")!=entry["command"] or status.get("state")!=entry["status"]
                or not isinstance(approval,dict)
                or approval.get("ledger_entry_id")!=entry.get("id")
                or approval.get("ledger_path")!=str(path.resolve())
                or approval.get("approved_total_runtime_seconds")!=total_seconds
                or approval.get("approved_command_budget_seconds")!=command_budget_seconds
                or approval.get("scope_kind")!=scope_kind
                or approval.get("scope_started_unix_seconds")!=scope_started
                or approval.get("approval_job")!=stage
                or _reference_sha(approval.get("reference"))!=record["approval_reference_sha256"]):
            raise ValueError("approved job provenance/status does not match the ledger")
        charged+=entry["charged_seconds"]
        if entry["status"]=="failed":
            failed.append(stage)
    now=int(time.time())
    scope_deadline=scope_started+total_seconds
    work_deadline=scope_deadline-SHUTDOWN_RESERVE_SECONDS
    command_overrun=max(0,charged-command_budget_seconds)
    work_overrun=max(0,now-work_deadline)
    total_overrun=max(0,now-scope_deadline)
    return {"path":str(path.resolve()),"job_count":len(entries),
            "charged_seconds":charged,"remaining_command_seconds":command_budget_seconds-charged,
            "command_budget_overrun_seconds":command_overrun,
            "command_budget_exceeded":command_overrun>0,
            "scope_started_unix_seconds":scope_started,
            "scope_kind":scope_kind,
            "scope_elapsed_seconds":max(0,now-scope_started),
            "scope_remaining_seconds":scope_deadline-now,
            "work_deadline_unix_seconds":work_deadline,
            "work_overrun_seconds":work_overrun,
            "work_budget_exceeded":work_overrun>0,
            "scope_overrun_seconds":total_overrun,
            "total_scope_exceeded":total_overrun>0,
            "shutdown_reserve_seconds":SHUTDOWN_RESERVE_SECONDS,
            "local_eval_job_seconds":local_seconds,
            "remaining_job_reservations_seconds":sum(
                _reservation_for(scope_kind,stage,local_seconds)
                for stage in sequence[len(entries):]),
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


def recover_interrupted_approval_job(run_dir, *, confirmed_stopped):
    """Finalize a stale GPU reservation only after explicit source-runtime termination confirmation."""
    if confirmed_stopped is not True:
        raise ValueError("confirm that the source runtime has stopped before recovering its approval ledger")
    from .data import read_json, write_json
    run_dir=Path(run_dir).resolve()
    run=read_json(run_dir/"run.json")
    approval=run.get("execution_approval")
    if not isinstance(approval,dict):
        raise ValueError("interrupted training run lacks approval provenance")
    ledger_value=approval.get("ledger_path")
    if not isinstance(ledger_value,str) or not ledger_value:
        raise ValueError("interrupted run ledger path is missing")
    ledger=Path(ledger_value).resolve()
    reference=approval.get("reference")
    total=approval.get("approved_total_runtime_seconds")
    command_budget=approval.get("approved_command_budget_seconds")
    scope_kind=approval.get("scope_kind")
    started=approval.get("scope_started_unix_seconds")
    entry_id=approval.get("ledger_entry_id")
    if (run.get("command")!="train" or not isinstance(reference,str)
            or type(total) is not int or type(command_budget) is not int
            or scope_kind not in JOB_SEQUENCES or type(started) is not int
            or not isinstance(entry_id,str)):
        raise ValueError("interrupted run approval provenance is malformed")
    lock=ledger.with_name(ledger.name+".lock")
    try:
        descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    except FileExistsError as exc:
        raise ValueError("approval budget ledger is locked; do not recover while a writer may be active") from exc
    try:
        os.write(descriptor,f"pid={os.getpid()}\n".encode("ascii"))
        os.fsync(descriptor)
        try:
            record=json.loads(ledger.read_text(encoding="utf-8"))
        except (OSError,UnicodeError,json.JSONDecodeError) as exc:
            raise ValueError("interrupted run approval ledger is missing or unreadable") from exc
        if (record.get("schema")!=SCHEMA
                or record.get("approval_reference_sha256")!=_reference_sha(reference)
                or record.get("approved_total_runtime_seconds")!=total
                or record.get("approved_command_budget_seconds")!=command_budget
                or record.get("scope_kind")!=scope_kind
                or record.get("scope_started_unix_seconds")!=started
                or not isinstance(record.get("entries"),list)):
            raise ValueError("interrupted run approval ledger provenance mismatch")
        entry=next((item for item in record["entries"] if item.get("id")==entry_id),None)
        if (entry is None or entry.get("approval_job")!="minimum_train"
                or entry.get("scope_kind")!=scope_kind
                or entry.get("run_path")!=str(run_dir)
                or entry.get("command")!="train"):
            raise ValueError("interrupted run does not match a training reservation in its ledger")
        status_path=run_dir/"status.json"
        status=read_json(status_path)
        if entry.get("status")=="failed" and status.get("state")=="failed":
            return {"state":"already_recovered","run_path":str(run_dir),"ledger_path":str(ledger)}
        if entry.get("status")!="running" or status.get("state") not in {"running","failed"}:
            raise ValueError("only an unresolved interrupted training reservation can be recovered")
        started_job=entry.get("started_unix_seconds")
        if type(started_job) is not int or started_job<=0:
            raise ValueError("interrupted reservation start time is malformed")
        now=int(time.time())
        if status.get("state")=="running":
            write_json(status_path,{"state":"failed","error":"RuntimeTerminated",
                "message":"Source Colab runtime was confirmed stopped before CLI finalization",
                "recovered_unix_seconds":now})
        actual=max(0,now-started_job)
        entry.update(actual_seconds=actual,
            charged_seconds=max(entry["reserved_seconds"],actual),status="failed",
            finished_unix_seconds=now,recovery="source_runtime_termination_confirmed")
        _write(ledger,record)
        return {"state":"recovered","run_path":str(run_dir),"ledger_path":str(ledger),
                "actual_seconds":actual,"charged_seconds":entry["charged_seconds"]}
    finally:
        os.close(descriptor)
        lock.unlink(missing_ok=True)
