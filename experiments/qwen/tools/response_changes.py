"""Compare decoded responses and individual scores on the audited seed-101 development panel."""
import argparse
from collections import defaultdict
from itertools import combinations, product
import json
from math import isfinite
from pathlib import Path
from statistics import fmean, median

from src.data import digest, read_json
from tools.diagnose_dev_scoring import RULES, verified_log
from tools.normal_panel import METHODS, PLAN, TASKS
from tools.report_panel import read_scope, report

TIMES = ("controller_seconds", "generation_seconds", "evaluation_request_seconds")


def index_draws(record, folder, plan):
    items = verified_log(folder / "eval_items.jsonl", record["log_sha256"])
    arm = record["arm"]
    if len(items) != len(plan["ordered_ids"]) * plan["draws_per_example"][arm]:
        raise ValueError("incomplete audited panel")
    rows = defaultdict(list)
    for i, item in enumerate(items):
        key = (item["task"], item["id"])
        if key[0] not in TASKS or item["draw"] != len(rows[key]):
            raise ValueError("unexpected task or draw")
        values = {}
        for rule in RULES:
            row = record["scores"][rule][i]
            if (row["task"], row["id"]) != key or row["draw"] != item["draw"] or type(row["success"]) is not bool:
                raise ValueError("unmatched rescored panel draw")
            values[rule] = row["success"]
        if item["length_failure"] and any(values.values()):
            raise ValueError("an unavailable response must score zero")
        if not isinstance(item["answer"], str):
            raise ValueError("invalid decoded response")
        for field in TIMES:
            value = item[field]
            missing = item["length_failure"] and field != "evaluation_request_seconds"
            if (value is None) != missing or (value is not None and (not isfinite(value) or value < 0)):
                raise ValueError("invalid timing")
        rows[key].append({"text": None if item["length_failure"] else item["answer"], "scores": values,
                          "tokens": item["prompt_tokens"], **{field: item[field] for field in TIMES}})
    if (list(key[1] for key in rows) != plan["ordered_ids"]
            or any(len(items) != plan["draws_per_example"][arm] for items in rows.values())):
        raise ValueError("unmatched input sequence")
    return dict(rows)


def frequencies(count, total):
    return {"count": count, "total": total, "rate": count / total if total else None}


def changes(inputs, left, right=None):
    """Cross all observed requests within input, or distinct unordered draws within an arm."""
    pairs = compared = changed = differing_inputs = 0
    directions = {rule: dict(left_only=0, right_only=0, both_correct=0, both_incorrect=0) for rule in RULES}
    for key in inputs:
        a = left[key]
        b = right[key] if right is not None else a
        if len({row["tokens"] for row in a + b}) != 1:
            raise ValueError("mismatched prompt length")
        if len({row["text"] is None for row in a + b}) != 1:
            raise ValueError("mismatched generation availability")
        different = False
        for x, y in (product(a, b) if right is not None else combinations(a, 2)):
            pairs += 1
            if x["text"] is not None:
                compared += 1
                diff = x["text"] != y["text"]
                changed += int(diff)
                different |= diff
            for rule in RULES:
                u, v = x["scores"][rule], y["scores"][rule]
                field = ("both_correct" if u else "both_incorrect") if u == v else ("left_only" if u else "right_only")
                directions[rule][field] += 1
        differing_inputs += int(different)
    out = {"inputs": len(inputs), "pairs": pairs, "different_text": frequencies(changed, compared),
           "inputs_with_text_variation": differing_inputs, "score": {}}
    for rule, counts in directions.items():
        discordant = counts["left_only"] + counts["right_only"]
        result = {"discordance": frequencies(discordant, pairs)}
        if right is not None:
            result.update(counts, gap=(counts["left_only"] - counts["right_only"]) / pairs)
        out["score"][rule] = result
    return out


def timing(inputs, arm):
    out = {}
    for field in TIMES:
        values = [row[field] for key in inputs for row in arm[key] if row[field] is not None]
        out[field] = {"requests": len(values), "mean": fmean(values) if values else None,
                      "median": median(values) if values else None}
    return out


def summarize(index, records):
    frozen = index["frozen"]
    if any(list(items) != list(frozen) for items in index.values()):
        raise ValueError("unmatched panel IDs")
    targets = ("frozen", "swpl_corr")
    result = {}
    for task in (*TASKS, "combined"):
        keys = [k for k in frozen if k[0] == task or task == "combined"]
        if not keys:
            raise ValueError("missing task")
        result[task] = {}
        for arm, draws in index.items():
            row = {"timing": timing(keys, draws)}
            if len(draws[keys[0]]) > 1:
                row["within"] = changes(keys, draws)
            for control in targets:
                if arm == control:
                    continue
                contrast = changes(keys, draws, index[control])
                for rule in RULES:
                    def accuracy(name):
                        if task == "combined":
                            return records[name]["macro_accuracy"][rule]
                        counts = records[name]["tasks"][task]
                        return counts[rule]["correct"] / counts["draws"]
                    if abs(contrast["score"][rule]["gap"] - (accuracy(arm)-accuracy(control))) > 1e-12:
                        raise ValueError("pairwise transitions do not reproduce the score difference")
                row["vs_" + control] = contrast
            result[task][arm] = row
    return result


def analyze(baseline, methods, data):
    confirmed = report(baseline, [methods], data)
    if confirmed["paired"]["seeds"] != [101]:
        raise ValueError("requires the complete original seed-101 study")
    plan = read_json(PLAN)
    records, index = {}, {}
    for root, baseline_only in ((baseline, True), (methods, False)):
        for record in read_scope(root, data, baseline_only):
            arm = record["arm"]
            records[arm] = record
            index[arm] = index_draws(record, root / "panel" / (arm + "_101"), plan)
    if set(index) != {"frozen", *METHODS}:
        raise ValueError("incomplete arm set")
    return {"scope": confirmed["scope"], "seed": 101, "analysis": "descriptive",
            "score_report_sha256": digest(confirmed), "provenance": confirmed["paired"]["provenance"],
            "inputs": confirmed["examples"], "requests": confirmed["requests"],
            "logs": {arm: r["log_sha256"] for arm, r in records.items()},
            "notes": [
                "Compare exact decoded strings, including whitespace. Length failures have no generated string and score zero.",
                "Within an arm compare every unordered pair of its draws per prompt. Across arms use the Cartesian product per prompt.",
                "Pairs overlap and cannot be treated as independent trials. Each pair compares separately scored requests.",
                "Gaps equal the named arm minus its control. Each original request is scored separately. No efficacy decisions.",
                "Request times may include diagnostics and preprocessing. Controller and generation times are subintervals."],
            "by_task": summarize(index, records)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "methods", "data", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    out = analyze(args.baseline, args.methods, args.data)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
