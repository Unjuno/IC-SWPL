"""Frozen-only format sensitivity on the development IDs outside R7 and the R15 parent panel."""
import argparse
from collections import Counter
import gc
import json
import os
from pathlib import Path
import signal

from src import approval_budget as budget, run
from src.data import checked_rows, digest, read_json, write_json
from tools.diagnose_dev_scoring import RULES, audit_arm, values, verified_log
from tools.format_probe import LOCK, SUFFIX, derive
from tools.normal_panel import EVIDENCE, LABEL, PLAN, Q, TASKS, one_job, panel

REGISTERED = EVIDENCE / "remaining_format_plan.json"
SCOPE = "DEVELOPMENT_FROZEN_FORMAT_REMAINDER"
R7 = Q / "results/qwen3-4b-r7-minimum-local-eval-2026-12-12/arms/frozen_101"
CONFIG = Q / "configs/f3.optimized.t4-r15.json"
MODES = ("original", "reminder")
KIND = "local_normal_dev_eval_bf16_baseline"
SECONDS = 9000


def remaining(rows, previous, parent):
    if (Counter(r["task"] for r in rows) != {t: 128 for t in TASKS}
            or len({r["id"] for r in rows}) != 256 or len(previous) != 64 or len(parent) != 32):
        raise ValueError("unexpected development strata or prior studies")
    excluded = previous | parent
    eligible = [r for r in rows if r["id"] not in excluded]
    if Counter(r["task"] for r in eligible) != {"arc": 85, "gsm8k": 84}:
        raise ValueError("unexpected overlap with prior development inputs")
    return sorted(eligible, key=lambda r: (digest([LABEL, r["task"], r["id"]]), r["id"]))


def design(data, cfg):
    if cfg != run.read_config(CONFIG):
        raise ValueError("wrong frozen baseline configuration")
    parent, _ = panel(data, cfg)
    if parent != read_json(PLAN) or read_json(LOCK)["suffix"] != SUFFIX:
        raise ValueError("changed parent panel or prompt reminder")
    old_sha = read_json(R7 / "summary.json")["eval_items_sha256"]
    old = verified_log(R7 / "eval_items.jsonl", old_sha)
    if len(old) != 64 or any(item["draw"] != 0 for item in old):
        raise ValueError("R7 baseline must have exactly one record per ID")
    rows = remaining(checked_rows(data, "dev", cfg), {x["id"] for x in old}, set(parent["ordered_ids"]))
    ids = [r["id"] for r in rows]
    _, reminded = derive({**parent, "ordered_ids": ids}, rows)
    prompts = {key: [digest(r["prompt"]) for r in subset] for key, subset in zip(MODES, (rows, reminded))}
    plan = {"schema": 1, "scope": SCOPE, "config_sha256": digest(cfg),
            "parent_plan_sha256": digest(parent), "format_plan_sha256": digest(read_json(LOCK)),
            "prior_minimum_log_sha256": old_sha, "dev_sha256": parent["dev_sha256"], "ordered_ids": ids,
            "prompt_hashes": prompts, "suffix": SUFFIX, "model": parent["model"], "dtype": parent["dtype"],
            "device": "cpu", "threads": 4, "frozen_seed": 101, "max_new_tokens": parent["max_new_tokens"],
            "stages": list(MODES), "draws_per_example": {"frozen": 1}, "job_seconds_each": SECONDS,
            "requests_per_stage": len(rows), "counts": dict(Counter(r["task"] for r in rows)),
            "primary": "Paired count of newly accepted and lost bare formats per task, including invalid outputs.",
            "secondary": "Paired score transitions by task under the same three parsers, each request scored once.",
            "limits": "Frozen model. Post hoc development diagnostic. No inference about IC-SWPL or equivalence."}
    return plan, {"original": rows, "reminder": reminded}


def locked_inputs(data, cfg, mode):
    plan, batches = design(data, cfg)
    if mode not in MODES or plan != read_json(REGISTERED):
        raise ValueError("changed prompts, input order or condition")
    return {**plan, "variant": mode}, batches[mode]


def evaluate(a, mode, cfg, commit):
    plan, batch = locked_inputs(a.data, cfg, mode)
    if run.require_clean_checkout() != commit or digest(read_json(REGISTERED)) != a.plan_sha256:
        raise ValueError("diagnostic release changed")
    out = a.out / mode
    out.mkdir(exist_ok=False)
    limits = dict(approval_reference=a.approval_reference+"-"+mode,
                  total_seconds=SECONDS + 900 + budget.SHUTDOWN_RESERVE_SECONDS,
                  command_budget_seconds=SECONDS)
    ledger = out / "ledger.json"
    scope = budget.initialize_scope(ledger, **limits, scope_kind=KIND, local_eval_job_seconds=SECONDS)
    write_json(out / "panel.json", plan)
    args = argparse.Namespace(command="eval", execute=True, seed=101, arm="frozen", checkpoint=None,
        data=str(a.data), split="dev", device="cpu", evaluation_dtype="bfloat16", max_job_seconds=SECONDS,
        confirm_plan_sha=None, shard_index=0, approval_ledger=ledger,
        approval_reference=limits["approval_reference"],
        approval_scope_started_unix_seconds=scope["scope_started_unix_seconds"],
        approved_command_budget_seconds=SECONDS, approved_total_runtime_seconds=limits["total_seconds"],
        approval_job=budget.JOB_SEQUENCES[KIND][0], approval_scope_kind=KIND, out=out / "panel/frozen_101")
    print(mode, len(batch), "frozen requests", flush=True)
    try:
        one_job(args, cfg, plan, batch, scope, limits)
    finally:
        write_json(out / "budget_audit.json", budget.audit(ledger, **limits))
    audit_condition(out, a.data, mode, commit)


def execute(a):
    if (not a.execute or not a.approval_reference.strip() or os.getenv("CUDA_VISIBLE_DEVICES") != ""
            or os.getenv("HF_HUB_OFFLINE") != "1" or digest(read_json(REGISTERED)) != a.plan_sha256):
        raise ValueError("expected approved offline CPU diagnostic with exact plan")
    import torch
    if torch.get_num_threads() != 4:
        raise ValueError("expected four CPU threads")
    commit = run.require_clean_checkout()
    cfg = run.read_config(CONFIG)
    for mode in MODES:
        locked_inputs(a.data, cfg, mode)
    a.out.mkdir(parents=True, exist_ok=False)
    previous = run.install_training_sigterm_handler("SIGTERM during frozen format diagnostic")
    try:
        for mode in MODES:
            evaluate(a, mode, cfg, commit)
            gc.collect()
    finally:
        signal.signal(signal.SIGTERM, previous)


def audit_condition(root, data, mode, commit):
    path = root / "panel/frozen_101"
    b = read_json(root / "budget_audit.json")
    if (b["scope_kind"] != KIND or b["job_count"] != 1 or b["failed_jobs"] or len(b["jobs"]) != 1
            or b["remaining_command_seconds"] or b["local_eval_job_seconds"] != SECONDS
            or b["jobs"][0]["approval_job"] != budget.JOB_SEQUENCES[KIND][0]
            or b["jobs"][0]["command"] != "eval" or b["jobs"][0]["status"] != "complete"
            or any(b[k] is not False for k in ("total_scope_exceeded", "work_budget_exceeded", "command_budget_exceeded"))):
        raise ValueError("expected a completed local scope")
    cfg = read_json(path / "config.json")
    plan, rows = locked_inputs(data, cfg, mode)
    env, meta, summary = (read_json(path / (n+".json")) for n in ("environment", "run", "summary"))
    if (meta["git_commit"] != commit or meta["device"] != "cpu" or env["device"] != "cpu"
            or env["torch_num_threads"] != 4 or meta["evaluation_dtype"] != "bfloat16"
            or summary["checkpoint_artifact_sha"] is not None or read_json(root / "panel.json") != plan):
        raise ValueError("expected fixed frozen CPU evaluation")
    scores = {rule: [] for rule in RULES}
    arm = audit_arm(path, data, scored=scores, remaining_format=mode)
    items = verified_log(path / "eval_items.jsonl", arm["log_sha256"])
    bare = RULES.index("protocol")
    flags = []
    for row, item in zip(rows, items, strict=True):
        parsed = values(row["task"], item["answer"], row["labels"])
        flags.append(not item["length_failure"] and parsed[bare] is not None)
    scores["format"] = [{"task": r["task"], "id": r["id"], "draw": 0, "success": flag}
                        for r, flag in zip(rows, flags, strict=True)]
    return {**arm, "variant": mode, "seconds": summary["evaluation_total_seconds"],
            "base_sha": summary["base_sha"], "code_tree_sha": meta["code_tree_sha"],
            "scores": scores}


def paired_transitions(conditions, plan):
    left, right = conditions
    if ([r["variant"] for r in conditions] != list(MODES)
            or any(left[k] != right[k] for k in ("arm", "seed", "base_sha", "code_tree_sha", "commit", "dev_sha256"))
            or left["dev_sha256"] != plan["dev_sha256"] or left["arm"] != "frozen" or left["seed"] != 101):
        raise ValueError("mismatched frozen conditions")
    transitions = {}
    for rule in ("format", "protocol", "recorded", "markdown_sensitivity"):
        tables = {t: {"neither": 0, "reminder_only": 0, "original_only": 0, "both": 0} for t in TASKS}
        for item_id, x, y in zip(plan["ordered_ids"], left["scores"][rule], right["scores"][rule], strict=True):
            if (x["id"] != item_id or y["id"] != item_id or x["task"] != y["task"]
                    or x["task"] not in TASKS or x["draw"] or y["draw"]):
                raise ValueError("unaligned rows in diagnostic")
            flags = 2*int(x["success"]) + int(y["success"])
            tables[x["task"]][("neither", "reminder_only", "original_only", "both")[flags]] += 1
        for task, table in tables.items():
            count = sum(table.values())
            if count != plan["counts"][task]:
                raise ValueError("incorrect stratum size")
            for name, arm in zip(MODES, conditions):
                col = arm["tasks"][task]
                expected = col["protocol"]["parsed"] if rule == "format" else col[rule]["correct"]
                if table["both"] + table[name+"_only"] != expected:
                    raise ValueError("marginal count mismatch")
            table["n"] = count
            table["reminder_minus_original"] = (table["reminder_only"]-table["original_only"])/count
        transitions[rule] = tables
    return transitions


def report(root, data):
    commit = read_json(root / "original/panel/frozen_101/run.json")["git_commit"]
    plan = read_json(REGISTERED)
    arms = [audit_condition(root / mode, data, mode, commit) for mode in MODES]
    return {"scope": SCOPE, "plan_sha256": digest(plan), "transitions": paired_transitions(arms, plan),
            "conditions": [{k: v for k, v in arm.items() if k != "scores"} for arm in arms],
            "limits": plan["limits"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plan-sha256")
    p.add_argument("--approval-reference", default="")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--execute", action="store_true")
    group.add_argument("--replay", type=Path)
    group.add_argument("--design", action="store_true")
    args = p.parse_args()
    if args.execute:
        execute(args)
    else:
        obj = design(args.data, run.read_config(CONFIG))[0] if args.design else report(args.replay, args.data)
        with args.out.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(obj, stream, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
            stream.write("\n")
        print(digest(obj))
