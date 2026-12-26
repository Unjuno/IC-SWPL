"""Gates shared by the small supplemental development runs and their offline audits."""
from pathlib import Path, PurePosixPath
import hashlib
import re

from src import approval_budget as budget
from src.data import digest, read_json

Q = Path(__file__).resolve().parents[1]
PLAN = Q / "plans/primary-seeds-4b-20261226.json"
PLAN_SHA = "a61929385adafc293cfcd6c4c20632eadcbea689e7fb23a4d92e1ba1d5da363d"
PROFILE = Q / "results/normal_t4_emulated_primary"
CONFIG = Q / "configs/f3.optimized.t4-primary.json"
DECISION = Q / "configs/optimization_decision.t4-primary.json"
NORMAL_REPORT = "R15_NORMAL_TRAINING_RESOURCES"
PRIMARY_REPORT = "SUPPLEMENTAL_PRIMARY_TRAINING_RESOURCES"
LIMIT_FLAGS = ("work_budget_exceeded", "total_scope_exceeded", "command_budget_exceeded")


METHOD_SHA = "41ad196df96f4c86d6aef337a9457e589eea692f5d2ad53edc218fe8a13c92a2"


def method_digest():
    """Cross-release check for the model code, data, optimization and dependencies.

    The full release fingerprint remains mandatory for each profile and each
    checkpoint. This additional digest compares only files intended to be identical.
    """
    from src.run import code_tree_file_sha

    paths = [p for p in (Q / "src").rglob("*.py") if p.name not in {"approval_budget.py", "matrix.py"}]
    paths.extend(Q.glob("requirements*.lock"))
    paths.extend(Q.glob("requirements*.in"))
    paths.extend([Q / "setup_env.sh", Q / "configs/f3.4b.json"])
    return digest({p.relative_to(Q).as_posix(): code_tree_file_sha(p) for p in sorted(paths)})


def panel_subset(parent, rows, cfg):
    """Select the preregistered first eight IDs per task irrespective of model outputs."""
    plan = check_settings(cfg)
    count = 2 * plan["examples_per_task"]
    subset = rows[:count]
    if (digest(parent) != plan["source_panel_sha256"] or parent["dev_sha256"] != plan["dev_sha256"]
            or [r["id"] for r in rows] != parent["ordered_ids"]
            or [r["id"] for r in subset] != plan["ordered_ids"]
            or [r["task"] for r in subset] != ["arc", "gsm8k"] * plan["examples_per_task"]
            or any(plan["draws_per_example"][arm] != parent["draws_per_example"][arm]
                   for arm in ("frozen", *budget.PRIMARY_EVAL_ARMS))
            or count * sum(plan["draws_per_example"][a] for a in budget.PRIMARY_EVAL_ARMS)
               != plan["new_evaluations_per_seed"]):
        raise ValueError("source or ordering differs from the registered supplemental panel")
    return plan, subset


def locked_plan():
    plan = read_json(PLAN)
    if method_digest() != METHOD_SHA:
        raise ValueError("shared model code or dependency lock differs from reference release")
    if digest(plan) != PLAN_SHA:
        raise ValueError("supplemental development plan differs from the registered version")
    return plan


def check_settings(cfg):
    from src.run import normal_f3_config_match

    plan = locked_plan()
    if (not normal_f3_config_match(cfg, allow_profiled_settings=True)
            or any(cfg[k] != plan[k] for k in ("model", "layer", "shape", "alpha", "steps",
                                                "grad_accum", "max_new_tokens", "dtype"))
            or cfg["tokenizer"]["revision"] != plan["tokenizer_revision"]
            or cfg["seeds"] != plan["development_seeds"]
            or cfg["attention_backend"] != plan["required_attention"]
            or cfg["optimizer_backend"] != plan["required_optimizer"]
            or cfg["recompute"] is not True or cfg["max_job_seconds"] != budget.T4_F3_JOB_SECONDS):
        raise ValueError("supplemental run or compute setting differs from the locked design")
    return plan


def check_completed_budget(report, seed, folder):
    """Check the single training job. Never count this as five-arm development."""
    total, commands = budget.PRIMARY_TRAIN_LIMITS
    start = report["scope_started_unix_seconds"]
    if (seed not in budget.PRIMARY_SEEDS or report["scope_kind"] != budget.PRIMARY_TRAIN_SCOPES[seed]
            or report["job_count"] != 1 or len(report["jobs"]) != 1 or report["failed_jobs"] != []
            or report["remaining_command_seconds"] != 0 or report["charged_seconds"] != commands
            or any(report[k] is not False for k in LIMIT_FLAGS)
            or report["shutdown_reserve_seconds"] != budget.SHUTDOWN_RESERVE_SECONDS
            or report["work_deadline_unix_seconds"] != start + total - budget.SHUTDOWN_RESERVE_SECONDS):
        raise ValueError("incomplete or over-budget supplemental training scope")
    job, = report["jobs"]
    name = f"swpl_corr_{seed}"
    if (job["approval_job"] != budget.normal_training_job("swpl_corr", seed, True)
            or job["status"] != "complete" or job["command"] != "train"
            or job["reserved_seconds"] != commands or job["charged_seconds"] != commands
            or not 0 < job["actual_seconds"] <= commands
            or Path(job["run_path"]).parts[-3:] != (folder, "train", name)):
        raise ValueError("wrong supplemental job, source or output path")


def check_prior_report(previous, seed, commit, cfg):
    """Require the host's transfer and restoration receipts for the preceding seed."""
    plan = check_settings(cfg)
    if seed not in budget.PRIMARY_SEEDS:
        raise ValueError("unexpected supplemental seed")
    prior = seed - 1
    full = prior == 101
    expected = list(budget.NORMAL_F3_ARMS) if full else [plan["train_arm"]]
    source_commit = plan["trained_reference_commit"] if full else commit
    source_cfg = read_json(Q / "configs/f3.optimized.t4-r15.json") if full else cfg
    if (previous["scope"] != (NORMAL_REPORT if full else PRIMARY_REPORT)
            or previous["seed"] != prior or previous["commit"] != source_commit
            or previous["base_sha"] != plan["base_sha256"] or previous["config_sha"] != digest(source_cfg)
            or [r["arm"] for r in previous["arms"]] != expected
            or not all(re.fullmatch("[0-9a-f]{64}", previous[key]) for key in
                       ("archive_sha256", "notebook_audit_sha256", "budget_audit_sha256", "archived_ledger_sha256"))):
        raise ValueError("missing or inconsistent external transfer report for preceding seed")
    if not full and (previous["primary_plan_sha256"] != PLAN_SHA
                     or previous["shared_method_sha256"] != METHOD_SHA):
        raise ValueError("supplemental transfers have different plans or model code")
    for row in previous["arms"]:
        receipt = row["checkpoint_report"]
        final = receipt["copies"][-1]
        if (row["updates"] != plan["steps"] or receipt["terminal_copy_verified"] is not True
                or receipt["commit"] != source_commit or receipt["seed"] != prior or receipt["arm"] != row["arm"]
                or receipt["config_sha"] != previous["config_sha"] or receipt["code_tree_sha"] != previous["code_tree_sha"]
                or receipt["last_backed_up_step"] != plan["steps"] or final["step"] != plan["steps"]
                or final["status"] != "complete" or final["cpu_state_restore"] != "passed"
                or final["base_sha"] != plan["base_sha256"] or not re.fullmatch("[0-9a-f]{64}", row["handoff_sha256"])):
            raise ValueError("unverified terminal backup for preceding seed")
    return digest(previous)


def check_profile(directory, reference, cfg):
    from src.profiling import validate_f1_artifacts, same_profile_hardware
    from src.run import training_code_sha

    plan = check_settings(cfg)
    raw = read_json(Q / "configs/f3.4b.json")
    measured = read_json(directory / "environment.json")
    profile = read_json(directory / "profile_results.json")
    summary = validate_f1_artifacts(directory / "smoke", raw, measured["git_commit"], measured["code_tree_sha"], 101)
    same_profile_hardware(summary["environment"], measured)
    report = read_json(directory / "budget_audit.json")
    ref_sha = hashlib.sha256(reference.strip().encode("utf-8")).hexdigest()
    if (not reference.strip() or PurePosixPath(report["path"]).name != ref_sha + ".json"
            or report["scope_kind"] != "normal_f3_profile" or report["job_count"] != 2
            or [j["approval_job"] for j in report["jobs"]] != ["f1_smoke", "f3_profile"]
            or any(j["status"] != "complete" for j in report["jobs"]) or report["failed_jobs"] != []
            or report["charged_seconds"] != plan["gpu_profile"]["commands_seconds"]
            or any(report[k] is not False for k in LIMIT_FLAGS)
            or profile["provenance"]["git_commit"] != measured["git_commit"]
            or profile["provenance"]["training_code_sha"] != training_code_sha()
            or profile["profile_inputs"]["f1_run_sha256"] != summary["run_sha256"]
            or profile["profile_inputs"]["f1_summary_sha256"] != summary["summary_sha256"]
            or summary["base_sha"] != plan["base_sha256"] or profile["model_base_sha"] != summary["base_sha"]
            or profile["profile_inputs"]["official_test_read"] is not False
            or profile["profile_inputs"]["task_scores_computed"] is not False):
        raise ValueError("fresh F1, reviewed profile and budget evidence required")
    return digest(profile)


def validate_command(command, seed, key, out, runs):
    """Bind the preview to the single scheduled process and its backup directory."""
    if seed not in budget.PRIMARY_SEEDS or not re.fullmatch("[0-9a-f]{12}", key):
        raise ValueError("unknown supplemental command or scope key")
    expected = out / "train" / f"swpl_corr_{seed}"
    split = command.index("--")
    prefix, body = command[:split], command[split + 1:]
    if (prefix[1:3] != ["-m", "src.checkpoint_watch"] or body[:4] != [prefix[0], "-m", "src.run", "train"]
            or body.count("--execute") != 1 or "--resume-from" in body):
        raise ValueError("supplemental command must be a single watched training launch")
    for args, pairs in ((prefix, {"--run-dir": str(expected), "--milestone-root": str(runs.parent / "milestones" / key)}),
                        (body, {"--device": "cuda", "--arm": "swpl_corr", "--seed": str(seed), "--out": str(expected),
                                "--approval-job": budget.normal_training_job("swpl_corr", seed, True),
                                "--approval-scope-kind": budget.PRIMARY_TRAIN_SCOPES[seed],
                                "--approved-total-runtime-seconds": str(budget.PRIMARY_TRAIN_LIMITS[0]),
                                "--approved-command-budget-seconds": str(budget.PRIMARY_TRAIN_LIMITS[1])})):
        for flag, value in pairs.items():
            if args.count(flag) != 1 or args[args.index(flag) + 1] != value:
                raise ValueError("supplemental command changed at " + flag)
    if (prefix.count("--deadline-seconds") != 1
            or float(prefix[prefix.index("--deadline-seconds") + 1]) != budget.T4_F3_JOB_SECONDS):
        raise ValueError("unmatched supplemental job deadline")


def shutdown_receipt(out, seed, commit, report, prior_sha):
    """Independently restore again on the runtime. Require exact CLI and watcher agreement."""
    from src.run import audit_training_checkpoint
    from src.data import write_json
    from _qwen_handoff import require_normal_training_restore

    check_completed_budget(report, seed, out.name)
    run = out / "train" / f"swpl_corr_{seed}"
    if ({p for p in (out / "train").iterdir() if p.is_dir()} != {run}
            or report["jobs"][0]["run_path"] != str(run.resolve())
            or read_json(run / "run.json")["git_commit"] != commit
            or not re.fullmatch("[0-9a-f]{64}", prior_sha)):
        raise ValueError("supplemental budget, commit or prior transfer mismatch")
    cli, watcher = (read_json(run / name) for name in ("checkpoint_audit.json", "checkpoint_watch.json"))
    independent = audit_training_checkpoint(run)
    audit = require_normal_training_restore(run, "swpl_corr", seed, cli, watcher, independent)
    if audit["base_sha"] != locked_plan()["base_sha256"]:
        raise ValueError("unexpected frozen weights in restored run")
    receipt = {"commit": commit, "seed": seed, "audits": [audit], "budget": report,
               "primary_plan_sha256": PLAN_SHA, "prior_report_sha256": prior_sha}
    path = out / "notebook_shutdown_audit.json"
    if path.exists():
        raise ValueError("preserve the existing shutdown receipt")
    write_json(path, receipt)
    if read_json(path) != receipt:
        raise RuntimeError("supplemental shutdown audit readback failed")
    return receipt
