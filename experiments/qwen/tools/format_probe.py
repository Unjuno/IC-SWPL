"""One post hoc format diagnostic on frozen development prompts, separate from method comparisons."""
import argparse
import json
from pathlib import Path

from src.data import digest, read_json
from tools.diagnose_dev_scoring import RULES, audit_arm, values, verified_log

ROOT = Path(__file__).resolve().parents[1] / "results/normal_t4_emulated_r15"
LOCK = ROOT / "format_probe_plan.json"
BASE = ROOT / "panel32/baseline/panel/frozen_101"
SCOPE = "DEVELOPMENT_FROZEN_FORMAT_DIAGNOSTIC"
SUFFIX = {
    "arc": "\n\nYour entire reply must be just the option label. Do not include punctuation, Markdown, answer text, or an explanation.",
    "gsm8k": "\n\nYour entire reply must be just the final number. Do not include units, Markdown, a label, or an explanation.",
}


def derive(parent, rows):
    """Only the task and original prompt determine the extra instruction."""
    if [r["id"] for r in rows] != parent["ordered_ids"] or set(r["task"] for r in rows) != set(SUFFIX):
        raise ValueError("unexpected source questions")
    modified = []
    for row in rows:
        new = row["prompt"] + SUFFIX[row["task"]]
        modified.append({**row, "prompt": new, "prompt_hash": digest(" ".join(new.casefold().split()))})
    plan = {"schema": 1, "scope": SCOPE, "parent_panel_sha256": digest(parent),
            "baseline_items_sha256": read_json(BASE / "summary.json")["eval_items_sha256"],
            "ordered_ids": parent["ordered_ids"], "suffix": SUFFIX,
            "modified_prompt_sha256": [digest(r["prompt"]) for r in modified],
            "model": parent["model"], "dtype": parent["dtype"], "device": "cpu",
            "max_new_tokens": parent["max_new_tokens"], "frozen_seed": 101,
            "draws_per_example": {"frozen": 1}, "requests": len(rows),
            "primary_diagnostic": "Count bare responses accepted by the original protocol, by task.",
            "secondary_diagnostic": "Count correct responses among all requests with each of the three pre-existing parsers.",
            "limits": "Designed after observing the frozen panel. One suffix per task. No prompt search or substitution in the primary comparison."}
    return plan, modified


def locked(parent, rows):
    plan, modified = derive(parent, rows)
    if plan != read_json(LOCK):
        raise ValueError("format diagnostic no longer matches its registered prompts")
    return plan, modified


def report(root, data):
    from tools.normal_panel import PLAN, panel
    trial = root / "panel/frozen_101"
    plan = read_json(LOCK)
    budget = read_json(root / "budget_audit.json")
    if (read_json(root / "panel.json") != plan or budget["failed_jobs"] or budget["job_count"] != 1
            or budget["remaining_command_seconds"] != 0 or budget["scope_kind"] != "local_normal_dev_eval_bf16_baseline"
            or budget["jobs"][0]["approval_job"] != "normal_bf16_dev_eval_frozen_101"
            or budget["jobs"][0]["status"] != "complete"
            or any(budget[k] for k in ("total_scope_exceeded", "work_budget_exceeded", "command_budget_exceeded"))):
        raise ValueError("only a completed diagnostic with its own budget is eligible")
    cfg = read_json(BASE / "config.json")
    parent, rows = panel(data, cfg)
    if parent != read_json(PLAN) or read_json(trial / "config.json") != cfg:
        raise ValueError("unmatched development configuration")
    records = []
    summaries = []
    logs = []
    for path, alternative in ((BASE, False), (trial, True)):
        records.append(audit_arm(path, data, panel_only=not alternative, format_only=alternative))
        summary = read_json(path / "summary.json")
        env = read_json(path / "environment.json")
        if (summary["evaluation_dtype"] != "bfloat16" or env["device"] != "cpu"
                or env["torch_num_threads"] != 4 or summary["checkpoint_artifact_sha"] is not None):
            raise ValueError("expected the frozen CPU baseline condition")
        summaries.append(summary)
        logs.append(verified_log(path / "eval_items.jsonl", summary["eval_items_sha256"]))
    if (summaries[0]["eval_items_sha256"] != plan["baseline_items_sha256"]
            or summaries[0]["base_sha"] != summaries[1]["base_sha"]):
        raise ValueError("baseline mismatch")
    table = {}
    for row, before, after in zip(rows, *logs, strict=True):
        task = row["task"]
        out = table.setdefault(task, {"requests": 0, "newly_formatted": 0, "lost_format": 0,
                                      "both_formatted": 0, "neither_formatted": 0})
        valid = [not item["length_failure"] and
                 values(task, item["answer"], row["labels"])[RULES.index("protocol")] is not None
                 for item in (before, after)]
        out["requests"] += 1
        out[["neither_formatted", "newly_formatted", "lost_format", "both_formatted"][2*int(valid[0])+int(valid[1])]] += 1
    return {"scope": SCOPE, "format_transitions": table, "plan_sha256": digest(plan),
            "original": records[0], "appended_instruction": records[1],
            "limits": plan["limits"], "elapsed_seconds": summaries[1]["evaluation_total_seconds"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "data", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    result = report(args.root, args.data)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
