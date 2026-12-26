"""Replay and compare a complete fixed development panel, with no model access."""
import argparse
import json
from pathlib import Path
import re

from src.data import digest, read_json
from tools.compare_dev_scoring import audited_draws, paired_report, CONTRASTS
from tools.normal_panel import METHODS, PLAN, SCOPE, budget


def read_scope(root, data, baseline, *, primary_only=False):
    plan = read_json(root / "panel.json")
    if primary_only:
        from tools.primary_seeds import locked_plan
        if plan != locked_plan() or baseline:
            raise ValueError("expected a supplemental methods panel")
        arms = budget.PRIMARY_EVAL_ARMS
    else:
        if plan != read_json(PLAN):
            raise ValueError("unexpected development panel plan")
        arms = ("frozen",) if baseline else METHODS
    report = read_json(root / "budget_audit.json")
    if (report["job_count"] != len(arms) or len(report["jobs"]) != len(arms) or report["failed_jobs"]
            or report["remaining_command_seconds"] != 0
            or any(report[k] is not False for k in (
                "work_budget_exceeded", "total_scope_exceeded", "command_budget_exceeded"))):
        raise ValueError("expected a complete, audited local scope")
    folders = sorted(p for p in (root / "panel").iterdir() if p.is_dir())
    records = [audited_draws(p, data, panel_only=not primary_only, primary_only=primary_only) for p in folders]
    seeds = {r["seed"] for r in records}
    if len(seeds) != 1 or sorted(r["arm"] for r in records) != sorted(arms):
        raise ValueError("missing or duplicated panel arms or seeds")
    seed = seeds.pop()
    if seed not in plan["development_seeds"] or (baseline and seed != plan["frozen_seed"]):
        raise ValueError("unexpected panel seed")
    kind = "local_normal_dev_eval_bf16_" + ("baseline" if baseline else f"seed_{seed}")
    if primary_only:
        kind = budget.PRIMARY_EVAL_SCOPES[seed]
        if (report["local_eval_job_seconds"] != budget.PRIMARY_EVAL_JOB_SECONDS
                or report["charged_seconds"] != budget.PRIMARY_EVAL_LIMITS[1]
                or any(j["reserved_seconds"] != budget.PRIMARY_EVAL_JOB_SECONDS for j in report["jobs"])
                or len({r["controller_sha"] for r in records}) != 1):
            raise ValueError("supplemental methods require one generator and the fixed CPU budget")
    if (report["scope_kind"] != kind or tuple(j["approval_job"] for j in report["jobs"])
            != budget.JOB_SEQUENCES[kind]):
        raise ValueError("unexpected panel approval sequence")
    jobs = dict(zip(arms, report["jobs"], strict=True))
    for folder, record in zip(folders, records, strict=True):
        arm = record["arm"]
        job = jobs[arm]
        if (folder.name != f"{arm}_{seed}" or job["status"] != "complete" or job["command"] != "eval"
                or job["run_path"].replace("\\", "/").split("/")[-1] != folder.name
                or record["dtype"] != plan["dtype"] or record["panel_sha256"] != digest(plan)
                or (not baseline and not re.fullmatch("[0-9a-f]{64}", str(record["controller_sha"])))):
            raise ValueError("unmatched local evaluation run")
        summary = read_json(folder / "summary.json")
        if primary_only:
            environment = read_json(folder / "environment.json")
            if environment["device"] != "cpu" or environment.get("torch_num_threads") != plan["torch_threads"]:
                raise ValueError("unmatched CPU setup for supplemental panel")
        record["total_seconds"] = summary["evaluation_total_seconds"]
        record["seconds_per_request"] = summary["evaluation_loop_mean_seconds_per_request"]
        record["request_count"] = summary["draws"]
        record["parameter_counts"] = read_json(folder / "parameter_counts.json")
    return records


def report(baseline, methods, data):
    if not methods:
        raise ValueError("methods required for a comparison")
    records = read_scope(baseline, data, True)
    for root in methods:
        records.extend(read_scope(root, data, False))
    primary = {"swpl_corr"} | {control for control, _ in CONTRASTS.values()}
    pairs = paired_report([r for r in records if r["arm"] in primary])
    if pairs["scope"] != "development_subset_only":
        raise ValueError("not a development panel")
    for r in records:
        if any(r[key] != value for key, value in pairs["provenance"].items()):
            raise ValueError("all control arms must reproduce panel provenance")
    requests = sum(r["request_count"] for r in records)
    plan = read_json(PLAN)
    size = len(plan["ordered_ids"])
    if requests != size + len(methods) * (plan["requests_with_one_seed"] - size):
        raise ValueError("incomplete panel count")
    return {"scope": SCOPE, "requests": requests, "examples": size, "paired": pairs,
            "arms": [{k: v for k, v in record.items() if k != "scores"} for record in records]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", required=True, type=Path)
    p.add_argument("--methods", required=True, type=Path, nargs="+")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    result = report(args.baseline, args.methods, args.data)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
