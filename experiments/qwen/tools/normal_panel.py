"""Small, fixed, CPU-only normal development panel. Full CLI evaluation is separate."""
import argparse
from collections import Counter
import gc
import json
import os
from pathlib import Path
import signal
import time

from src import approval_budget as budget, run
from src.data import checked_rows, digest, read_json, write_json
from src.guardrails import Deadline, check_deadline
from tools.diagnose_dev_scoring import STOCHASTIC, verified_log


Q = Path(__file__).resolve().parents[1]
EVIDENCE = Q / "results" / "normal_t4_emulated_r15"
PLAN = EVIDENCE / "local_panel_plan.json"
PER_TASK = 16
TASKS = ("arc", "gsm8k")
LABEL = "normal-4b-local-dev-panel-v1"
SCOPE = "DEVELOPMENT_SUBSET_ONLY"
METHODS = budget.NORMAL_LOCAL_EVAL_METHOD_ARMS


def choose(rows):
    """Rank source IDs without reading prompt text, labels, targets or model output."""
    if (Counter(row["task"] for row in rows) != {t: 128 for t in TASKS}
            or len({row["id"] for row in rows}) != len(rows)):
        raise ValueError("expected two complete, distinct development strata")
    ranked = [sorted((r for r in rows if r["task"] == task),
                     key=lambda r: (digest([LABEL, task, r["id"]]), r["id"]))[:PER_TASK]
              for task in TASKS]
    return [row for pair in zip(*ranked) for row in pair]


def panel(data, cfg):
    if (not run.normal_f3_config_match(cfg, allow_profiled_settings=True)
            or cfg["dtype"] != "bfloat16"):
        raise ValueError("panel requires the reviewed BF16 development design")
    manifest = read_json(data / "manifest.json")
    if manifest != read_json(EVIDENCE / "manifest.json") or set(manifest["files"]) != {"train", "dev"}:
        raise ValueError("expected the pinned train and development data only")
    checked_rows(data, "train", cfg)
    rows = choose(checked_rows(data, "dev", cfg))
    draws = {arm: cfg["draws"] if arm in STOCHASTIC else 1 for arm in ("frozen", *METHODS)}
    plan = {"schema": 1, "scope": SCOPE, "id": LABEL, "dev_sha256": manifest["files"]["dev"],
            "method": "First 16 IDs per task by ascending SHA256 of canonical JSON [panel ID,task,source ID], then source ID. Interleave ARC and GSM8K.",
            "examples_per_task": PER_TASK, "ordered_ids": [row["id"] for row in rows],
            "model": cfg["model"], "layer": cfg["layer"], "alpha": cfg["alpha"],
            "updates": cfg["steps"], "grad_accum": cfg["grad_accum"], "dtype": cfg["dtype"],
            "device": "cpu", "max_new_tokens": cfg["max_new_tokens"],
            "frozen_seed": 101, "development_seeds": cfg["seeds"], "draws_per_example": draws,
            "requests_with_one_seed": len(rows) * sum(draws.values()),
            "analysis": "Score every draw. Report strict protocol, recorded parser and exploratory Markdown separately. Pair by example within task. No efficacy or confirmation decision."}
    return plan, rows


def approved_sources(root, cfg, data, seed, commit, *, primary_only=False):
    """Bind all required transferred artifacts to the matching terminal notebook audit."""
    record = read_json(root / "notebook_shutdown_audit.json")
    report = record["budget"]
    arms = budget.NORMAL_F3_ARMS
    t4 = cfg["max_job_seconds"] == budget.T4_F3_JOB_SECONDS
    jobs = report["jobs"]
    expected_scope = budget.normal_training_scope(seed, t4)
    if primary_only:
        from tools import primary_seeds as primary
        primary.check_settings(cfg)
        primary.check_completed_budget(report, seed, root.name)
        if (record.get("primary_plan_sha256") != primary.PLAN_SHA
                or read_json(root / "train" / f"swpl_corr_{seed}" / "optimization_profile.json")
                != read_json(primary.PROFILE / "profile_results.json")
                or read_json(root / "train" / f"swpl_corr_{seed}" / "optimization_decision.json")
                != read_json(primary.DECISION)):
            raise ValueError("unmatched supplemental provenance")
        arms = ("swpl_corr",)
        expected_scope = budget.PRIMARY_TRAIN_SCOPES[seed]
    if (record["commit"] != commit or record["seed"] != seed
            or report["scope_kind"] != expected_scope
            or report["job_count"] != len(arms) or report["failed_jobs"] != []
            or any(report[k] is not False for k in (
                "work_budget_exceeded", "total_scope_exceeded", "command_budget_exceeded"))
            or [j["approval_job"] for j in jobs] != [budget.normal_training_job(a, seed, t4) for a in arms]
            or any(j["command"] != "train" or j["status"] != "complete" for j in jobs)
            or [a["arm"] for a in record["audits"]] != list(arms)):
        if primary_only:
            raise ValueError("incomplete or conflicting supplemental training record")
        raise ValueError("incomplete or conflicting five-arm training record")
    paths = {}
    for arm, entry, job in zip(arms, record["audits"], jobs, strict=True):
        folder = root / "train" / f"{arm}_{seed}"
        cli = read_json(folder / "checkpoint_audit.json")
        watch = read_json(folder / "checkpoint_watch.json")
        expected = {"seed": seed, "step": cfg["steps"], "configured_steps": cfg["steps"],
                    "uncheckpointed_log_bytes": 0, "run_dir": job["run_path"], "status": "complete"}
        if (cli["state"] != "passed" or watch["state"] != "passed" or watch["command_exit_code"] != 0
                or cli["result"] != entry or watch["final_audit"] != entry
                or entry["fallback_generation"] is not False
                or any(entry[k] != v for k, v in expected.items())):
            raise ValueError(f"missing or conflicting terminal audit for {arm}")
        source = argparse.Namespace(checkpoint=str(folder), data=str(data), seed=seed)
        info = run.validate_checkpoint_bundle(cfg, source, arm)["info"]
        if (info["artifact_sha"] != entry["inference_artifact_sha256"]
                or info["base_sha"] != entry["base_sha"]):
            raise ValueError(f"controller/base mismatch for {arm}")
        paths[arm] = str(folder)
    return paths


def verify_items(path, plan, arm):
    summary = read_json(path / "summary.json")
    rows = verified_log(path / "eval_items.jsonl", summary["eval_items_sha256"])
    frozen = read_json(EVIDENCE / "smoke" / "summary.json")["base_sha"]
    expected = [(key, i) for key in plan["ordered_ids"] for i in range(plan["draws_per_example"][arm])]
    if ([(r["id"], r["draw"]) for r in rows] != expected or summary["draws"] != len(expected)
            or summary["examples"] != len(plan["ordered_ids"])
            or summary["base_sha"] != frozen or summary["evaluation_base_sha"] != frozen
            or summary.get("evaluation_dtype") != "bfloat16"):
        raise ValueError("missing, repeated, reordered or model-mismatched panel draws")
    return len(rows)


def one_job(args, cfg, plan, rows, scope, limits):
    run.guard(cfg, args)
    started = time.perf_counter()
    args._scope_deadline_unix_seconds = scope["scope_deadline_unix_seconds"]
    args._deadline = Deadline(args.max_job_seconds)
    ledger = args.approval_ledger
    entry = budget.reserve(ledger, **limits, scope_kind=args.approval_scope_kind,
        scope_started_unix_seconds=args.approval_scope_started_unix_seconds,
        reservation_seconds=args.max_job_seconds, command="eval", approval_job=args.approval_job,
        run_path=args.out)
    args._approval_ledger_entry_id = entry
    success = False
    out = None
    try:
        out = run.initialize_run(args, cfg)
        record = read_json(out / "run.json")
        stamp = {"scope": plan["scope"], "panel_sha256": digest(plan), "matched_inputs": len(rows)}
        write_json(out / "run.json", {**record, **stamp})
        write_json(out / "panel.json", plan)
        # The evaluation library also accepts prevalidated rows. The original
        # full data and training config stay unchanged for checkpoint validation.
        args._shared_rows = rows
        check_deadline(args)
        run.evaluate(args, cfg, out)
        count = verify_items(out, plan, args.arm)
        summary = read_json(out / "summary.json")
        write_json(out / "summary.json", {**summary, **stamp})
        check_deadline(args)
        write_json(out / "status.json", {"state": "complete", **stamp,
                   "process_elapsed_seconds": time.perf_counter() - started})
        success = True
        print(args.arm, count, "individual requests verified", flush=True)
    except BaseException as exc:
        if out is not None:
            write_json(out / "status.json", {"state": "failed", "scope": plan["scope"],
                       "error": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        budget.finish(ledger, entry_id=entry, elapsed_seconds=time.perf_counter() - started,
                      succeeded=success)


def requested_panel(a, cfg):
    plan, rows = panel(a.data, cfg)
    if plan != read_json(PLAN):
        raise ValueError("development panel differs from fixed selection")
    if getattr(a, "primary", False):
        from tools.primary_seeds import panel_subset
        if (a.training is None or a.seed not in budget.PRIMARY_SEEDS or getattr(a, "format_probe", False)):
            raise ValueError("supplemental panel requires the trained controller for 102 or 103, original prompts only")
        return panel_subset(plan, rows, cfg)
    if getattr(a, "format_probe", False):
        from tools.format_probe import locked
        if a.training is not None or a.seed != 101:
            raise ValueError("format probe requires only the frozen seed-101 model")
        return locked(plan, rows)
    return plan, rows


def execute(a):
    if (not a.execute or not a.approval_reference.strip() or os.getenv("HF_HUB_OFFLINE") != "1"
            or os.getenv("CUDA_VISIBLE_DEVICES") != ""):
        raise ValueError("local panel requires opt-in, a scope reference, offline HF and no visible GPU")
    baseline = a.training is None
    if a.seed not in budget.NORMAL_F3_SEEDS or (baseline and a.seed != 101):
        raise ValueError("only one seed-101 frozen baseline can be paired across development seeds")
    commit = run.require_clean_checkout()
    cfg = run.read_config(a.config)
    primary_only = getattr(a, "primary", False)
    if primary_only:
        import torch
        from tools import primary_seeds as primary
        if (baseline or a.seed not in budget.PRIMARY_SEEDS or getattr(a, "format_probe", False)
                or cfg != run.read_config(primary.CONFIG) or torch.get_num_threads() != 4):
            raise ValueError("supplemental CPU execution requires the reviewed seed, settings and four threads")
        arms = budget.PRIMARY_EVAL_ARMS
        kind = budget.PRIMARY_EVAL_SCOPES[a.seed]
        seconds = budget.PRIMARY_EVAL_JOB_SECONDS
        total, command = budget.PRIMARY_EVAL_LIMITS
    else:
        if cfg != run.read_config(Q / "configs" / "f3.optimized.t4-r15.json"):
            raise ValueError("local execution requires the exact R15 reviewed compute settings")
        arms = ("frozen",) if baseline else METHODS
        kind = "local_normal_dev_eval_bf16_" + ("baseline" if baseline else f"seed_{a.seed}")
        seconds = 2700 if baseline else 4800
        command = seconds * len(arms)
        total = command + 900 + budget.SHUTDOWN_RESERVE_SECONDS
    limits = dict(approval_reference=a.approval_reference, total_seconds=total, command_budget_seconds=command)
    a.out.mkdir(parents=True, exist_ok=False)
    ledger = a.out / "ledger.json"
    scope = budget.initialize_scope(ledger, **limits, scope_kind=kind, local_eval_job_seconds=seconds)
    plan, rows = requested_panel(a, cfg)
    if digest(plan) != a.plan_sha256:
        raise ValueError("development panel differs from fixed selection")
    if primary_only:
        sources = approved_sources(a.training, cfg, a.data, a.seed, commit, primary_only=True)
    else:
        sources = {} if baseline else approved_sources(a.training, cfg, a.data, a.seed, commit)
    write_json(a.out / "panel.json", plan)
    previous = run.install_training_sigterm_handler("SIGTERM received during local panel evaluation")
    try:
        for arm, job in zip(arms, budget.JOB_SEQUENCES[kind], strict=True):
            source = "swpl_corr" if arm in ("swpl_corr_ind_eval", "swpl_corr_mean_eval") else arm
            args = argparse.Namespace(command="eval", execute=True, seed=a.seed, arm=arm,
                checkpoint=sources.get(source), data=str(a.data), split="dev", device="cpu",
                evaluation_dtype="bfloat16", max_job_seconds=seconds, confirm_plan_sha=None,
                shard_index=0, approval_ledger=ledger, approval_reference=a.approval_reference,
                approval_scope_started_unix_seconds=scope["scope_started_unix_seconds"],
                approved_command_budget_seconds=command, approved_total_runtime_seconds=total,
                approval_job=job, approval_scope_kind=kind, out=a.out / "panel" / f"{arm}_{a.seed}")
            one_job(args, cfg, plan, rows, scope, limits)
            gc.collect()
    finally:
        signal.signal(signal.SIGTERM, previous)
    report = budget.audit(ledger, **limits)
    write_json(a.out / "budget_audit.json", report)
    if (report["job_count"] != len(arms) or report["failed_jobs"] or report["remaining_command_seconds"]
            or any(report[k] for k in ("command_budget_exceeded", "work_budget_exceeded", "total_scope_exceeded"))):
        raise RuntimeError("review local panel budget and preserve all results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--training", type=Path, help="verified seed folder. Omit to run only the frozen model")
    parser.add_argument("--seed", type=int, choices=budget.NORMAL_F3_SEEDS, default=101)
    parser.add_argument("--approval-reference", default="")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--plan-sha256")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--format-probe", action="store_true", help="separate frozen-only diagnostic with its own locked prompt digest")
    mode.add_argument("--primary", action="store_true", help="supplemental seed 102 or 103, three arms on 16 locked inputs")
    parser.add_argument("--execute", action="store_true")
    a = parser.parse_args()
    if a.execute:
        if a.out is None or not a.plan_sha256:
            parser.error("execution needs a new output directory and reviewed plan digest")
        execute(a)
    else:
        plan, _ = requested_panel(a, run.read_config(a.config))
        print(json.dumps({"plan": plan, "sha256": digest(plan)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
