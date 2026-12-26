"""Replay completed development draws with the documented and historical scoring rules."""
import argparse
import json
from pathlib import Path
import re

from src.data import (arc_choice, checked_rows, digest, digest_bytes, gsm8k_answer_value,
                      numeric, read_json, score)


STOCHASTIC = {"swpl_corr", "swpl_ind", "swpl_static", "swpl_corr_ind_eval"}
RULES = ("recorded", "protocol", "markdown_sensitivity")
MARKED_ANSWER = re.compile(
    r"(?:\*\*(?:final )?answer:\s*\$?([+\-0-9.,]+)\*\*|"
    r"\*\*(?:final )?answer:\*\*\s*\$?([+\-0-9.,]+))", re.IGNORECASE)


def values(task, text, labels):
    """Parse without looking at the reference. Only the last exploratory rule handles bold text."""
    text = text.strip()
    if task == "arc":
        actual = arc_choice(text, labels)
        return (actual, text if text in labels else None, actual)
    if task != "gsm8k":
        raise ValueError("unknown task")
    actual = gsm8k_answer_value(text)
    last = text.splitlines()[-1].strip() if text else ""
    marked = MARKED_ANSWER.fullmatch(last)
    sensitivity = actual
    if actual is None and marked:
        sensitivity = numeric(marked[1] or marked[2])
    return actual, numeric(text), sensitivity


def verified_log(path, expected):
    # R7 was generated on Windows. A Git checkout may normalize the tracked JSONL.
    # Accept a conversion only if it reconstructs the exact original checksum.
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    for candidate in (raw, lf, lf.replace(b"\n", b"\r\n")):
        if digest_bytes(candidate) == expected:
            return [json.loads(line) for line in candidate.splitlines()]
    raise ValueError("development log digest mismatch")


def audit_arm(path, data, *, scored=None, panel_only=False, format_only=False, primary_only=False,
              remaining_format=None):
    run = read_json(path / "run.json")
    config = read_json(path / "config.json")
    summary = read_json(path / "summary.json")
    manifest = read_json(path / "data_manifest.json")
    if (run["command"] != "eval" or run["split"] != "dev" or config["stage"] != "dev"
            or run["config_sha"] != digest(config) or run["eval_shards"] != 1
            or read_json(path / "status.json")["state"] != "complete"
            or manifest != read_json(data / "manifest.json") or "test" in manifest["files"]):
        raise ValueError("requires completed unsharded development results and matching development data")
    if sum(map(bool, (panel_only, format_only, primary_only, remaining_format is not None))) > 1:
        raise ValueError("frozen probe, supplemental and original panel must stay separate")
    if panel_only or format_only or primary_only or remaining_format is not None:
        from tools.normal_panel import PLAN, SCOPE, panel, verify_items
        plan, subset = panel(data, config)
        if plan != read_json(PLAN):
            raise ValueError("unexpected parent development panel")
        expected_scope = SCOPE
        if primary_only:
            from tools.primary_seeds import panel_subset, budget
            if run["arm"] not in budget.PRIMARY_EVAL_ARMS or run["seed"] not in budget.PRIMARY_SEEDS:
                raise ValueError("unexpected supplemental method or seed")
            plan, subset = panel_subset(plan, subset, config)
            expected_scope = plan["scope"]
        elif format_only:
            from tools.format_probe import SCOPE as expected_scope, locked
            if run["arm"] != "frozen" or run["seed"] != 101:
                raise ValueError("expected frozen format probe")
            plan, subset = locked(plan, subset)
        elif remaining_format is not None:
            from tools.format_remainder import SCOPE as expected_scope, locked_inputs
            if run["arm"] != "frozen" or run["seed"] != 101:
                raise ValueError("expected the frozen remainder diagnostic")
            plan, subset = locked_inputs(data, config, remaining_format)
        if (plan != read_json(path / "panel.json")
                or any(receipt.get("scope") != expected_scope or receipt.get("panel_sha256") != digest(plan)
                       or receipt.get("matched_inputs") != len(subset)
                       for receipt in (run, summary, read_json(path / "status.json")))):
            raise ValueError("run does not match the fixed development panel")
        verify_items(path, plan, run["arm"])
        rows = {row["id"]: row for row in subset}
    else:
        if "panel_sha256" in run or (path / "panel.json").exists():
            raise ValueError("a development panel cannot stand in for full evaluation")
        rows = {row["id"]: row for row in checked_rows(data, "dev", config)}
    items = verified_log(path / "eval_items.jsonl", summary["eval_items_sha256"])
    draws = config["draws"] if run["arm"] in STOCHASTIC else 1
    required = {(key, draw) for key in rows for draw in range(draws)}
    if (len(rows) != summary["examples"] or len(items) != summary["draws"] or len(items) != len(required)
            or {(x["id"], x["draw"]) for x in items} != required):
        raise ValueError("missing, repeated or unexpected item/draw")
    tasks = {}
    for item in items:
        row = rows[item["id"]]
        task, ref = row["task"], row["reference"]
        if item["task"] != task or item["length_failure"] != (not item["request_fits"]):
            raise ValueError("item metadata mismatch")
        result = tasks.setdefault(task, {"draws": 0, "input_length_failures": 0, "at_token_limit": 0,
                                         **{rule: {"parsed": 0, "correct": 0} for rule in RULES}})
        result["draws"] += 1
        result["input_length_failures"] += int(item["length_failure"])
        result["at_token_limit"] += int(item["generation_forward_calls"] == config["max_new_tokens"])
        recorded = not item["length_failure"] and score(task, item["answer"], ref, row["labels"])
        if item["success"] is not recorded:
            raise ValueError("stored score does not reproduce")
        parsed = values(task, item["answer"], row["labels"])
        target = numeric(ref) if task == "gsm8k" else ref
        for rule, value in zip(RULES, parsed):
            valid = value is not None and not item["length_failure"]
            result[rule]["parsed"] += int(valid)
            result[rule]["correct"] += int(valid and value == target)
            if scored is not None:
                scored[rule].append({"task": task, "id": item["id"], "draw": item["draw"],
                                     "success": bool(valid and value == target)})
    for task, counts in tasks.items():
        if counts["recorded"]["correct"] / counts["draws"] != summary["task_accuracy"][task]:
            raise ValueError("summary and per-draw scores disagree")
    return {"arm": run["arm"], "seed": run["seed"], "commit": run["git_commit"],
            "dev_sha256": manifest["files"]["dev"], "log_sha256": summary["eval_items_sha256"],
            "max_new_tokens": config["max_new_tokens"], "tasks": tasks,
            "macro_accuracy": {rule: sum(t[rule]["correct"] / t["draws"] for t in tasks.values())
                               / len(tasks) for rule in RULES}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--arms", nargs="+", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = [audit_arm(path, args.data) for path in args.arms]
    if len({(r["arm"], r["seed"]) for r in records}) != len(records):
        raise ValueError("duplicate arm and seed")
    report = {"scope": "development_only", "records": records,
              "note": "Protocol requires a bare number or label. Markdown sensitivity is post hoc. "
                      "Token-limit counts include possible EOS on the final step. No draw is discarded."}
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
