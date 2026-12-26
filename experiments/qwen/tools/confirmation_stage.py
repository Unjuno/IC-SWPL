"""Run the reviewed training command for one explicitly approved confirmation seed."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZipFile

from src import approval_budget as budget, confirmation_4b as cf, matrix, run
from src.data import digest, read_json, write_json

Q = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q.parents[1] / "notebooks"))
from _qwen_handoff import pack_handoff, require_normal_training_restore, verify_handoff


def prepared(request):
    """Read only local development rows and explicit evidence. No GPU reservation."""
    commit = run.require_clean_checkout()
    cfg = run.read_config(request["config"])
    colab = cf.check_design(cfg)
    data = Path(request["data"]).resolve()
    if set(read_json(data / "manifest.json")["files"]) != {"train", "dev"} or (data/"test.jsonl").exists():
        raise ValueError("the Colab training directory must contain development data alone")
    plan_sha = request["plan_sha256"]
    approval = run.confirmation_attestation(cfg, data, request["plan"], plan_sha, request["approval"])
    seed = request["seed"]
    root = Path(request["out"]).resolve()
    dest = root / "train" / f"swpl_corr_{seed}"
    ledger = cf.ledger_path(dest, seed, plan_sha)
    start = request["scope_started_unix_seconds"]
    if (type(start) is not int or start > time.time()
            or start < int(datetime.fromisoformat(approval["approved_at_utc"]).timestamp())):
        raise ValueError("scope clock must be fixed after approval and before review")
    limits = dict(approval_reference=approval["approval_reference"],
                  total_seconds=colab["scope_seconds_per_seed"],
                  command_budget_seconds=budget.T4_F3_JOB_SECONDS)
    command, = matrix.commands(cfg, request["config"], str(data), str(root), "cuda",
        phase="train", arms=["swpl_corr"], seeds=[seed],
        plan=request["plan"], plan_sha=plan_sha, confirmation_approval=request["approval"],
        approval_reference=limits["approval_reference"], approved_total_runtime_seconds=limits["total_seconds"],
        approved_command_budget_seconds=limits["command_budget_seconds"], approval_ledger=ledger,
        approval_scope_started_unix_seconds=start, approval_job=budget.CONFIRM_JOB,
        approval_scope_kind=budget.CONFIRM_SCOPE, profile_results=request["profile"],
        optimization_decision=request["decision"])
    if command[1:3] != ["-m", "src.checkpoint_watch"]:
        raise ValueError("expected a watched training command")
    return dict(cfg=cfg, seed=seed, root=root, data=data, dest=dest, ledger=ledger, limits=limits,
                approval=approval, commit=commit, plan_sha=plan_sha, start=start, command=command)


def check_observation(colab, observation, start, now):
    """The Colab operator records account-wide CLI observations outside Git."""
    balance, rate = observation["remaining_cu"], observation["cu_per_hour"]
    stamp = observation["observed_unix_seconds"]
    if (type(stamp) is not int or not start <= stamp <= now
            or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in (balance, rate))
            or rate > colab["max_cu_per_hour"] or balance * 3600 < rate * colab["scope_seconds_per_seed"]):
        raise ValueError("missing or insufficient Colab account observation for this window")
    if now + budget.T4_F3_JOB_SECONDS + budget.SHUTDOWN_RESERVE_SECONDS > start + colab["scope_seconds_per_seed"]:
        raise ValueError("insufficient time for training and shutdown audit")


def train(p, observation):
    """One reservation only. Never stop, restart or take over another runtime."""
    if p["dest"].exists():
        raise FileExistsError(p["dest"])
    check_observation(cf.check_design(p["cfg"]), observation, p["start"], time.time())
    scope = budget.initialize_scope(p["ledger"], **p["limits"], scope_kind=budget.CONFIRM_SCOPE,
                                    started_unix_seconds=p["start"])
    if scope["remaining_job_reservations_seconds"] != budget.T4_F3_JOB_SECONDS:
        raise ValueError("training scope already consumed")
    evidence = p["ledger"].with_suffix(".observation.json")
    if evidence.exists():
        raise FileExistsError(evidence)
    write_json(evidence, {"plan_sha256": p["plan_sha"], "seed": p["seed"],
                          "command_sha256": digest(p["command"]), "observation": observation})
    subprocess.run(p["command"], cwd=Q, check=True)


def audit_and_pack(p):
    """Perform a third restore, after both CLI and watcher, then verify a handoff ZIP."""
    dest = p["dest"]
    report = budget.audit(p["ledger"], **p["limits"])
    if (report["scope_kind"] != budget.CONFIRM_SCOPE or report["scope_started_unix_seconds"] != p["start"]
            or report["job_count"] != 1 or report["failed_jobs"] or report["remaining_job_reservations_seconds"]
            or any(report[k] for k in ("command_budget_exceeded", "work_budget_exceeded", "total_scope_exceeded"))):
        raise ValueError("confirmation approval ledger or deadline conflict")
    job, = report["jobs"]
    expected = dict(arm="swpl_corr", seed=p["seed"], command="train", device="cuda",
                    confirmation_sha=p["plan_sha"], confirmation_approval=p["approval"],
                    config_sha=digest(p["cfg"]), git_commit=p["commit"], code_tree_sha=run.code_tree_sha())
    meta = read_json(dest / "run.json")
    observation = read_json(p["ledger"].with_suffix(".observation.json"))
    if (job["approval_job"] != budget.CONFIRM_JOB or job["status"] != "complete"
            or Path(job["run_path"]).resolve() != dest or any(meta.get(k) != v for k,v in expected.items())
            or meta.get("resume_from") or observation["command_sha256"] != digest(p["command"])
            or observation["seed"] != p["seed"] or observation["plan_sha256"] != p["plan_sha"]):
        raise ValueError("confirmation training path, plan or command differs")
    restored = require_normal_training_restore(dest, "swpl_corr", p["seed"],
        read_json(dest / "checkpoint_audit.json"), read_json(dest / "checkpoint_watch.json"),
        run.audit_training_checkpoint(dest))
    out = p["root"] / "handoff"
    tag = f'confirm_4b_{p["seed"]}_{p["plan_sha"][:16]}'
    archive, manifest = out/(tag+".zip"), out/(tag+".manifest.json")
    if not archive.exists() and not manifest.exists():
        pack_handoff(dest, p["data"], out, tag)
    verified = verify_handoff(archive, manifest)
    if (verified["verified"] is not True or verified["run"]["base_sha"] != restored["base_sha"]
            or any(verified["run"][k] != expected[k] for k in ("arm","seed","config_sha","git_commit","code_tree_sha"))):
        raise ValueError("handoff identity mismatch")
    with ZipFile(archive) as bundle:
        if (json.loads(bundle.read("checkpoint/run.json")) != meta
                or json.loads(bundle.read("checkpoint/checkpoint_audit.json"))["result"] != restored):
            raise ValueError("handoff does not contain this exact terminal audit")
    receipt = dict(seed=p["seed"], commit=p["commit"], plan_sha256=p["plan_sha"], restored=restored,
                   budget=report, handoff=verified, command_sha256=digest(p["command"]), shutdown_authorized=False)
    path = dest / "notebook_shutdown_audit.json"
    if path.exists():
        raise FileExistsError("retain the existing notebook audit and verify it externally")
    write_json(path, receipt)
    if read_json(path) != receipt:
        raise RuntimeError("notebook receipt readback mismatch")
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("review", "train", "audit"))
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--command-sha256")
    args = parser.parse_args()
    request = read_json(args.request)
    p = prepared(request)
    result = dict(action=args.action, commit=p["commit"], seed=p["seed"], plan_sha256=p["plan_sha"],
                  command_sha256=digest(p["command"]), shutdown_authorized=False)
    if args.action == "review":
        result["argv"] = p["command"]
    else:
        if result["command_sha256"] != args.command_sha256:
            raise ValueError("review this exact command before execution or audit")
        if args.action == "train":
            train(p, request["observation"])
        else:
            result["handoff"] = audit_and_pack(p)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
