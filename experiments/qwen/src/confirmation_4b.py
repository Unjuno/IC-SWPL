"""Plan-bound Colab training and separate local scoring for the Qwen3-4B candidate."""
from decimal import Decimal
import math
from pathlib import Path
import re

from .approval_budget import (CONFIRM_JOB, CONFIRM_SCOPE, NORMAL_F3_SEEDS, SHUTDOWN_RESERVE_SECONDS,
                              T4_F3_JOB_SECONDS, require_training_profile_device)
from .data import digest, read_json
from .planning import PRIMARY


def is_4b(cfg):
    return cfg.get("stage") == "confirm" and cfg.get("model", {}).get("id") == "Qwen/Qwen3-4B"


def check_design(cfg):
    """Verify the frozen experiment shape and sum the approved windows, including audits."""
    if not is_4b(cfg):
        raise ValueError("this training route is only for Qwen3-4B confirmation")
    ref = read_json(Path(__file__).resolve().parents[1] / "configs/f3.4b.json")
    planned = {"stage", "seeds", "arms", "draws", "eval_shards", "eval_shards_per_process",
               "threshold", "bootstrap_reps", "max_job_seconds",
               "chunk", "optimizer_backend", "attention_backend", "recompute"}
    seeds = cfg["seeds"]
    if (any(cfg.get(k) != v for k, v in ref.items() if k not in planned)
            or cfg["arms"] != PRIMARY or cfg["max_job_seconds"] != T4_F3_JOB_SECONDS
            or cfg["draws"] < 2 or len(seeds) < 2 or len(seeds) != len(set(seeds))
            or any(type(s) is not int or not 0 <= s < 2**32 or s in NORMAL_F3_SEEDS for s in seeds)
            or type(cfg.get("minimum_decision_seeds")) is not int
            or not 2 <= cfg["minimum_decision_seeds"] <= len(seeds)
            or type(cfg.get("threshold")) not in (float, int) or not 0 < cfg["threshold"] <= 1
            or type(cfg.get("bootstrap_reps")) is not int or cfg["bootstrap_reps"] < 1):
        raise ValueError("4B confirmation needs fresh seeds and the fixed frozen-controller design")
    budget = cfg.get("confirmation_budget")
    if not isinstance(budget, dict) or budget.get("evaluation_device") != "cpu":
        raise ValueError("4B confirmation requires a measured local CPU evaluation budget")
    colab = budget.get("colab")
    if (not isinstance(colab, dict) or colab.get("device") != "Tesla T4"
            or colab.get("precision") != "bfloat16_emulated" or colab.get("development_profile_seed") != 101
            or any(not re.fullmatch("[a-f0-9]{64}", str(colab.get(k))) for k in
                   ("profile_sha256", "decision_sha256", "training_environment_sha256"))):
        raise ValueError("missing 4B T4 emulation, training environment or reviewed profile evidence")
    per_seed = colab.get("scope_seconds_per_seed")
    total = colab.get("max_gpu_seconds")
    rate, cap = colab.get("max_cu_per_hour"), colab.get("max_cu")
    if (type(per_seed) is not int or per_seed < T4_F3_JOB_SECONDS + SHUTDOWN_RESERVE_SECONDS
            or type(total) is not int or total != per_seed * len(seeds)
            or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in (rate, cap))
            or Decimal(str(rate)) * total > Decimal(str(cap)) * 3600):
        raise ValueError("4B training windows do not fit the GPU or CU ceiling")
    return colab


def check_profile(cfg, profile, decision, env):
    """The profile used development inputs and initialization, never a confirmation seed."""
    from .timing_audit import _environment_identity_from_record
    colab = check_design(cfg)
    require_training_profile_device(CONFIRM_SCOPE, env)
    if (profile["provenance"]["seed"] != colab["development_profile_seed"]
            or digest(profile) != colab["profile_sha256"] or digest(decision) != colab["decision_sha256"]
            or digest(_environment_identity_from_record(env, "profile")) != colab["training_environment_sha256"]):
        raise ValueError("4B profile, decision or T4 runtime differs from frozen plan")


def ledger_path(out, seed, plan_sha):
    folder = Path(out).resolve()
    if (folder.parts[-2:] != ("train", f"swpl_corr_{seed}")
            or not re.fullmatch(r"[a-f0-9]{64}", plan_sha or "")):
        raise ValueError("expected the per-seed output directory and confirmation plan SHA")
    return folder.parents[1] / "budgets" / f"confirm-{plan_sha}-{seed}.json"


def check_job(cfg, *, seed, arm, device, scope, job, total, command, out, ledger, plan_sha):
    colab = check_design(cfg)
    if (type(seed) is not int or seed not in cfg["seeds"] or arm != "swpl_corr" or device != "cuda"
            or scope != CONFIRM_SCOPE or job != CONFIRM_JOB or total != colab["scope_seconds_per_seed"]
            or command != T4_F3_JOB_SECONDS or not ledger
            or Path(ledger).resolve() != ledger_path(out, seed, plan_sha)):
        raise ValueError("expected one 4B confirmation seed, controller, ledger and approved window")


def check_attestation(approval, reference, plan_sha):
    if approval["approval_reference"] != reference or approval["plan_sha256"] != plan_sha:
        raise ValueError("training scope differs from the confirmation approval")


def verify_terminal(path, cfg, args, info, meta):
    """Check a Colab seed copied to the CPU checkout against all three restore receipts."""
    note = read_json(path / "notebook_shutdown_audit.json")
    cli = read_json(path / "checkpoint_audit.json")
    watcher = read_json(path / "checkpoint_watch.json")
    restored = note["restored"]
    report = note["budget"]
    colab = check_design(cfg)
    provenance = meta["execution_approval"]
    if (note["plan_sha256"] != args.confirm_plan_sha or meta["confirmation_sha"] != args.confirm_plan_sha
            or meta.get("confirmation_approval") != args._confirmation_approval
            or note["commit"] != info["git_commit"] or note["seed"] != args.seed
            or meta["device"] != "cuda" or meta.get("resume_from")
            or provenance["scope_kind"] != CONFIRM_SCOPE or provenance["approval_job"] != CONFIRM_JOB
            or provenance["approved_total_runtime_seconds"] != colab["scope_seconds_per_seed"]
            or provenance["approved_command_budget_seconds"] != T4_F3_JOB_SECONDS
            or provenance["scope_started_unix_seconds"] != report["scope_started_unix_seconds"]):
        raise ValueError("training transfer differs from approved confirmation run")
    check_attestation(args._confirmation_approval, provenance["reference"], args.confirm_plan_sha)
    if (report["scope_kind"] != CONFIRM_SCOPE or report["job_count"] != 1 or report["failed_jobs"]
            or any(report[k] for k in ("command_budget_exceeded", "work_budget_exceeded", "total_scope_exceeded"))
            or report["remaining_job_reservations_seconds"] or report["path"] != provenance["ledger_path"]):
        raise ValueError("transferred seed lacks a successful approval ledger")
    job, = report["jobs"]
    expected = dict(arm="swpl_corr", seed=args.seed, status="complete", step=cfg["steps"],
                    configured_steps=cfg["steps"], base_sha=info["base_sha"], uncheckpointed_log_bytes=0,
                    inference_artifact_sha256=info["artifact_sha"], run_dir=job["run_path"])
    if (job["command"] != "train" or job["approval_job"] != CONFIRM_JOB
            or job["status"] != "complete" or job["reserved_seconds"] != T4_F3_JOB_SECONDS
            or watcher["state"] != "passed" or watcher["command_exit_code"] != 0 or cli["state"] != "passed"
            or cli["result"] != restored or watcher["final_audit"] != restored
            or restored["fallback_generation"] is not False
            or any(restored[k] != v for k,v in expected.items())):
        raise ValueError("transferred seed has conflicting restore receipts")
    if (note["handoff"]["verified"] is not True
            or any(note["handoff"]["run"][k] != info[k]
                   for k in ("arm", "seed", "git_commit", "code_tree_sha", "config_sha", "base_sha"))):
        raise ValueError("confirmation handoff differs from approved metadata")
