"""Offline resource and matched-work audit for normal or supplemental development."""
import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import statistics
import sys

from src.approval_budget import (NORMAL_F3_ARMS, PRIMARY_TRAIN_LIMITS, PRIMARY_TRAIN_SCOPES,
                                 T4_F3_COMMAND_SECONDS, T4_F3_TOTAL_SECONDS, normal_training_job,
                                 normal_training_scope)
from tools import primary_seeds as primary
from src.artifact_transfer import verify_runtime_artifacts
from src.data import digest, read_json
from src.run import file_sha, metrics_chain_digest
from tools.report_checkpoints import audit as audit_copies

Q = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q.parents[1] / "notebooks"))
from _qwen_handoff import verify_handoff

EXPERIMENT = "qwen3_4b_bf16_emulated"
EVIDENCE = Q / "results" / "normal_t4_emulated_r15"


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def summarize_run(folder, receipt, audit_entry, cfg, arm, seed):
    """The terminal restore binds both metrics and inference parameters."""
    raw = (folder / "train_metrics.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    n = cfg["steps"]
    last = receipt["copies"][-1]
    if (not rows or not receipt["terminal_copy_verified"] or last["step"] != n
            or receipt["arm"] != arm or receipt["seed"] != seed
            or receipt["config_sha"] != digest(cfg) or audit_entry["sha256"] != last["generation_sha256"]
            or last["metrics_sha256"] != metrics_chain_digest(raw) or last["last_update"] != rows[-1]
            or [r["step"] for r in rows] != list(range(1, n + 1))
            or any(not math.isfinite(v) or v < 0 for r in rows for v in (r["grad_norm"], r["loss"]))):
        raise ValueError("terminal state or ordered metrics do not match training")
    series = [(r["target_tokens"], r["length_skips"]) for r in rows]
    if any(b[0] <= a[0] or b[1] < a[1] for a, b in zip([(0, 0)] + series, series)):
        raise ValueError("training data counters are not monotone")
    status = read_json(folder / "status.json")
    env = read_json(folder / "environment.json")
    memory = read_json(folder / "resource_metrics.json")
    counts = read_json(folder / "parameter_counts.json")
    timing = memory["timing_components"]
    samples = timing["optimizer_update_checkpoint_seconds_samples"]
    wall = status["process_elapsed_seconds"]
    elapsed = memory["elapsed_seconds"]
    io = timing["update_checkpoint_io_seconds_total"]
    if (status["state"] != "complete" or timing["optimizer_updates"] != len(samples) or len(samples) != n
            or timing["training_step_start"] != 0 or timing["training_steps_target"] != n
            or not all(positive(t) for t in [*samples, wall, elapsed])
            or not (0 <= io <= sum(samples) <= elapsed <= wall <= cfg["max_job_seconds"])
            or not (0 < memory["peak_cuda_allocated_bytes"] <= memory["peak_cuda_reserved_bytes"] <= env["vram_bytes"])
            or counts["trainable_parameters"] != counts["additional_parameters"] or counts["trainable_parameters"] <= 0):
        raise ValueError("incomplete or inconsistent timing, memory or parameter count")
    window = min(n, 10)
    return {"arm": arm, "updates": n, "micro_forwards": n * cfg["grad_accum"], "process_seconds": wall,
            "loop_and_finalization_seconds": elapsed, "update_with_save_seconds": {
                "mean": statistics.mean(samples), "median": statistics.median(samples),
                "p95_nearest_rank": sorted(samples)[math.ceil(.95 * n) - 1], "max": max(samples)},
            "update_checkpoint_io_seconds": io, "update_checkpoint_bytes": timing["update_checkpoint_bytes_total"],
            "peak_allocated_bytes": memory["peak_cuda_allocated_bytes"],
            "peak_reserved_bytes": memory["peak_cuda_reserved_bytes"], "runtime_bytes": env["vram_bytes"],
            "parameters": counts, "target_tokens": series[-1][0], "length_skips": series[-1][1],
            "window_updates": window, "first_window_loss": statistics.mean(r["loss"] for r in rows[:window]),
            "last_window_loss": statistics.mean(r["loss"] for r in rows[-window:]),
            "max_preclip_grad_norm": max(r["grad_norm"] for r in rows),
            "steps_above_clip": sum(r["grad_norm"] > cfg["grad_clip"] for r in rows),
            "controller_sha256": audit_entry["inference_artifact_sha256"],
            "metrics_file_sha256": file_sha(folder / "train_metrics.jsonl"),
            "checkpoint_report": receipt}, series


def check_budget(report, seed, name, cfg):
    jobs = report["jobs"]
    if (report["scope_kind"] != normal_training_scope(seed, True)
            or report["failed_jobs"] or report["job_count"] != len(NORMAL_F3_ARMS)
            or len(jobs) != len(NORMAL_F3_ARMS) or report["remaining_command_seconds"] != 0
            or any(report[k] is not False for k in (
                "work_budget_exceeded", "total_scope_exceeded", "command_budget_exceeded"))):
        raise ValueError("incomplete or over-budget training scope")
    for job, arm in zip(jobs, NORMAL_F3_ARMS, strict=True):
        if (job["command"] != "train" or job["approval_job"] != normal_training_job(arm, seed, True)
                or job["status"] != "complete" or job["reserved_seconds"] != cfg["max_job_seconds"]
                or not 0 < job["actual_seconds"] <= job["reserved_seconds"]
                or PurePosixPath(job["run_path"]).parts[-3:] != (name, "train", f"{arm}_{seed}")):
            raise ValueError("training job does not belong to the selected seed directory")


def verify_ledger(root, budget, key):
    """Reconcile the archived ledger against the time-of-execution audit, without reopening it."""
    name = PurePosixPath(budget["path"]).name
    ref = name.removesuffix(".json")
    if not re.fullmatch(r"[0-9a-f]{64}\.json", name) or not ref.startswith(key):
        raise ValueError("unexpected training scope key")
    ledger = read_json(root / "approval_ledgers" / name)
    start = budget["scope_started_unix_seconds"]
    total, commands = (PRIMARY_TRAIN_LIMITS if budget["scope_kind"] in PRIMARY_TRAIN_SCOPES.values()
                       else (T4_F3_TOTAL_SECONDS, T4_F3_COMMAND_SECONDS))
    if (ledger["approval_reference_sha256"] != ref or ledger["scope_started_unix_seconds"] != start
            or ledger["scope_kind"] != budget["scope_kind"]
            or ledger["approved_total_runtime_seconds"] != total
            or ledger["approved_command_budget_seconds"] != commands
            or budget["work_deadline_unix_seconds"] != start + total - 900
            or len(ledger["entries"]) != len(budget["jobs"])):
        raise ValueError("training scope differs from archived budget")
    previous = start
    for item, job in zip(ledger["entries"], budget["jobs"], strict=True):
        if (any(item[k] != v for k, v in job.items()) or item["scope_kind"] != budget["scope_kind"]
                or item["id"] != hashlib.sha256(job["run_path"].encode("utf-8")).hexdigest()
                or not previous <= item["started_unix_seconds"] <= item["finished_unix_seconds"]
                <= budget["work_deadline_unix_seconds"]):
            raise ValueError("job identity, outcome or timing conflicts with archived ledger")
        previous = item["finished_unix_seconds"]
    return ledger


def verified_tree(archive, manifest, extracted, expected):
    transport = verify_runtime_artifacts(archive, manifest)
    if transport["archive_sha256"] != expected:
        raise ValueError("full transfer differs from remote export")
    root = extracted.resolve()
    files = read_json(manifest)["files"]
    if {x["path"] for x in files} != {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}:
        raise ValueError("extracted files differ from the recorded export")
    for entry in files:
        p = (root / entry["path"]).resolve()
        if (not p.is_relative_to(root) or p.stat().st_size != entry["size_bytes"]
                or file_sha(p) != entry["sha256"]):
            raise ValueError("extracted bytes differ from verified export")
    return root


def report(root, copies, seed, key, commit, *, previous=None):
    if not re.fullmatch("[a-f0-9]{12}", key) or not re.fullmatch("[a-f0-9]{40}", commit):
        raise ValueError("expected a training key and full commit")
    directory = root / ("normal_f3_" + EXPERIMENT) / f"seed_{seed}_{key}"
    note = read_json(directory / "notebook_shutdown_audit.json")
    budget = note["budget"]
    extra = {}
    if previous is None:
        arms = NORMAL_F3_ARMS
        scope = primary.NORMAL_REPORT
        cfg = read_json(Q / "configs/f3.optimized.t4-r15.json")
        evidence = EVIDENCE
        decision = read_json(Q / "configs/optimization_decision.t4-r15.json")
        check_budget(budget, seed, directory.name, cfg)
    else:
        arms = ("swpl_corr",)
        scope = primary.PRIMARY_REPORT
        cfg = read_json(primary.CONFIG)
        evidence = primary.PROFILE
        decision = read_json(primary.DECISION)
        primary.check_completed_budget(budget, seed, directory.name)
        prior_sha = primary.check_prior_report(previous, seed, commit, cfg)
        if (note["primary_plan_sha256"] != primary.PLAN_SHA or note["prior_report_sha256"] != prior_sha
                or read_json(evidence / "manifest.json") != read_json(EVIDENCE / "manifest.json")):
            raise ValueError("unmatched supplemental plan, data or previous transfer")
        extra = {"primary_plan_sha256": primary.PLAN_SHA, "prior_report_sha256": prior_sha,
                 "shared_method_sha256": primary.METHOD_SHA}
    smoke = read_json(evidence / "smoke/summary.json")
    profile = read_json(evidence / "profile_results.json")
    ledger = verify_ledger(root, budget, key)
    if (note["commit"] != commit or note["seed"] != seed
            or [a["arm"] for a in note["audits"]] != list(arms)):
        raise ValueError("wrong notebook shutdown audit")
    results, counts, tree = [], None, None
    for arm, entry, job in zip(arms, note["audits"], budget["jobs"], strict=True):
        folder = directory / "train" / f"{arm}_{seed}"
        cli = read_json(folder / "checkpoint_audit.json")
        watcher = read_json(folder / "checkpoint_watch.json")
        run = read_json(folder / "run.json")
        approval = run["execution_approval"]
        reference = hashlib.sha256(approval["reference"].encode("utf-8")).hexdigest()
        if tree is None:
            tree = run["code_tree_sha"]
        if (reference != ledger["approval_reference_sha256"] or approval["scope_kind"] != budget["scope_kind"]
                or approval["ledger_path"] != budget["path"] or approval["ledger_entry_id"] != ledger["entries"][len(results)]["id"]
                or approval["approval_job"] != job["approval_job"] or run["code_tree_sha"] != tree
                or run["git_commit"] != commit or run["training_step_start"] != 0 or run.get("resume_from")
                or run["config_sha"] != digest(cfg) or read_json(folder / "config.json") != cfg
                or read_json(folder / "optimization_profile.json") != profile
                or read_json(folder / "optimization_decision.json") != decision
                or read_json(folder / "data_manifest.json") != read_json(EVIDENCE / "manifest.json")
                or entry["run_dir"] != job["run_path"] or entry["status"] != "complete"
                or entry["step"] != cfg["steps"] or entry["seed"] != seed or entry["fallback_generation"]
                or entry["uncheckpointed_log_bytes"] != 0 or run["base_sha"] != entry["base_sha"]
                or entry["base_sha"] != smoke["base_sha"] or cli["state"] != "passed"
                or watcher["state"] != "passed" or watcher["command_exit_code"] != 0
                or cli["result"] != entry or watcher["final_audit"] != entry
                or file_sha(folder / "controller.safetensors") != entry["inference_artifact_sha256"]):
            raise ValueError("inconsistent training provenance or checkpoint audit for " + arm)
        stamp = root / "handoff" / f"normal_{EXPERIMENT}_s{seed}_{arm}_{key}"
        handoff = verify_handoff(stamp.with_suffix(".zip"), stamp.with_suffix(".manifest.json"))
        if not handoff["verified"] or any(run[k] != v for k, v in handoff["run"].items()):
            raise ValueError("independent handoff verification failed")
        for item in read_json(stamp.with_suffix(".manifest.json"))["entries"]:
            source, relative = item["path"].split("/", 1)
            base = folder if source == "checkpoint" else root / ("normal_data_" + EXPERIMENT)
            if file_sha(base / relative) != item["sha256"]:
                raise ValueError("handoff and full transfer disagree")
        receipt = audit_copies(folder.with_suffix(".checkpoint-watch.jsonl"), copies, commit)
        arm_report, series = summarize_run(folder, receipt, entry, cfg, arm, seed)
        if counts is not None and counts != series:
            raise ValueError("the cumulative target-token or length-skip sequence differs across arms")
        counts = series
        results.append({**arm_report, "handoff_sha256": handoff["archive_sha256"]})
    return {"schema": 1, "scope": scope, **extra, "seed": seed, "commit": commit,
            "code_tree_sha": tree, "config_sha": digest(cfg), "base_sha": smoke["base_sha"],
            "budget_audit_sha256": digest(budget), "notebook_audit_sha256": digest(note),
            "archived_ledger_sha256": digest(ledger),
            "sum_process_seconds": sum(r["process_seconds"] for r in results),
            "scope_elapsed_at_audit": budget["scope_elapsed_seconds"],
            "controls": ("Shared frozen base, configuration and per-step token/skip counters. No task scoring."
                         if previous is None else "Single supplemental controller. No comparison or task scoring."),
            "timing": "Process times include setup. Per-update samples include checkpoint saves. These clocks overlap.",
            "arms": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "manifest", "extracted", "copies", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(101, 102, 103), required=True)
    for field in ("key", "commit", "archive-sha256"):
        parser.add_argument("--" + field, required=True)
    parser.add_argument("--previous-report", type=Path,
                        help="only for a supplemental seed. Require the prior seed's host-verified report")
    a = parser.parse_args()
    root = verified_tree(a.archive, a.manifest, a.extracted, a.archive_sha256)
    previous = read_json(a.previous_report) if a.previous_report else None
    published = report(root, a.copies, a.seed, a.key, a.commit, previous=previous)
    published["archive_sha256"] = a.archive_sha256
    with a.out.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(published, output, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
