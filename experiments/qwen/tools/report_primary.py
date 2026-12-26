"""Compare primary hypotheses across audited development seeds without hiding release changes."""
import argparse
import json
from pathlib import Path
import re
from statistics import mean, stdev

from src.approval_budget import NORMAL_F3_ARMS, PRIMARY_EVAL_ARMS
from src.data import digest, read_json
from tools import compare_dev_scoring as comparison, primary_seeds as primary
from tools.report_panel import read_scope


def score_counts(scores, ids, draws):
    """Summarize every individual request and within-input disagreement."""
    if [(row["id"], row["draw"]) for row in scores] != [(k, i) for k in ids for i in range(draws)]:
        raise ValueError("incomplete or reordered subset")
    groups = {}
    for row in scores:
        if row["task"] != row["id"].split(":")[0] or type(row["success"]) is not bool:
            raise ValueError("invalid task or outcome")
        groups.setdefault(row["task"], {}).setdefault(row["id"], []).append(row["success"])
    if set(groups) != {"arc", "gsm8k"} or any(len(g) != 8 for g in groups.values()):
        raise ValueError("nonmatching development strata")
    tasks = {}
    for task, cells in groups.items():
        correct = [sum(v) for v in cells.values()]
        tasks[task] = {"requests": len(cells)*draws, "correct": sum(correct),
                       "examples_with_mixed_scores": sum(0 < c < draws for c in correct) if draws > 1 else None,
                       "mean_within_input_sample_variance": (
                           mean(c*(draws-c)/(draws*(draws-1)) for c in correct) if draws > 1 else None)}
    return {"tasks": tasks, "accuracy": mean(item["correct"]/item["requests"] for item in tasks.values())}


def checked_seed(records, training, seed, cfg, plan):
    if seed not in plan["development_seeds"]:
        raise ValueError("unexpected seed")
    is_parent = seed == 101
    expected = set(PRIMARY_EVAL_ARMS) | ({"frozen"} if is_parent else set())
    expected_scope = primary.NORMAL_REPORT if is_parent else primary.PRIMARY_REPORT
    train_arms = list(NORMAL_F3_ARMS) if is_parent else ["swpl_corr"]
    commit = training["commit"]
    if (training["scope"] != expected_scope or training["seed"] != seed
            or training["config_sha"] != digest(cfg) or training["base_sha"] != plan["base_sha256"]
            or [a["arm"] for a in training["arms"]] != train_arms
            or not re.fullmatch("[0-9a-f]{40}", commit)
            or not all(re.fullmatch("[0-9a-f]{64}", training[k]) for k in
                       ("archive_sha256", "code_tree_sha", "notebook_audit_sha256", "archived_ledger_sha256", "budget_audit_sha256"))
            or (is_parent and commit != plan["trained_reference_commit"])
            or (not is_parent and (training["primary_plan_sha256"] != primary.PLAN_SHA
                                   or training["shared_method_sha256"] != primary.METHOD_SHA))):
        raise ValueError("training report from a different study or release")
    parent = read_json(primary.Q / "results/normal_t4_emulated_r15/local_panel_plan.json")
    registered = parent if is_parent else plan
    ids = plan["ordered_ids"]
    if (digest(parent) != plan["source_panel_sha256"] or ids != parent["ordered_ids"][:16]
            or len(records) != len(expected) or {r["arm"] for r in records} != expected):
        raise ValueError("missing or repeated arm or changed subset")
    trained = training["arms"][0]
    if (trained["updates"] != plan["steps"] or trained["checkpoint_report"]["terminal_copy_verified"] is not True
            or not re.fullmatch("[0-9a-f]{64}", trained["controller_sha256"])):
        raise ValueError("missing restored terminal controller")
    selected, summaries = {}, {}
    for row in records:
        arm = row["arm"]
        expected_sha = None if arm == "frozen" else trained["controller_sha256"]
        if (row["seed"] != seed or row["commit"] != commit or row["config_sha"] != digest(cfg)
                or row["code_tree_sha"] != training["code_tree_sha"]
                or row["base_sha"] != plan["base_sha256"] or row["evaluation_base_sha"] != plan["base_sha256"]
                or row["dev_sha256"] != plan["dev_sha256"] or row["panel_sha256"] != digest(registered)
                or row["dtype"] != plan["dtype"] or row["max_new_tokens"] != plan["max_new_tokens"]
                or row["controller_sha"] != expected_sha):
            raise ValueError("unmatched release, source or generator")
        draws = plan["draws_per_example"][arm]
        if (row["request_count"] != len(registered["ordered_ids"]) * draws
                or not re.fullmatch("[0-9a-f]{64}", row["log_sha256"])):
            raise ValueError("source request count or response digest mismatch")
        scores, rules = {}, {}
        for rule in comparison.RULES:
            raw = row["scores"][rule]
            if [(x["id"], x["draw"]) for x in raw] != [(k, d) for k in registered["ordered_ids"] for d in range(draws)]:
                raise ValueError("wrong full source panel or duplicate request")
            scores[rule] = [x for x in raw if x["id"] in ids]
            rules[rule] = score_counts(scores[rule], ids, draws)
        selected[arm, seed] = {"scores": scores}
        summaries[arm] = {"requests": len(ids)*draws, "source_requests": row["request_count"],
                          "source_log_sha256": row["log_sha256"], "rules": rules}
    return selected, {"commit": commit, "config_sha256": digest(cfg), "training_report_sha256": digest(training),
                      "generator_sha256": trained["controller_sha256"], "arms": summaries}


def analyze(groups):
    plan = primary.locked_plan()
    seeds = [seed for seed, *_ in groups]
    if (not seeds or seeds != plan["development_seeds"][:len(seeds)]
            or {h: c for h, (_, c) in comparison.CONTRASTS.items()} != plan["interval_confidence"]):
        raise ValueError("missing, reordered or repeated seed or wrong confidence")
    indexed, observed, configurations = {}, {}, {}
    previous = None
    supplemental_commit = None
    for seed, records, training, cfg in groups:
        primary.check_settings(cfg)
        if seed != 101:
            if supplemental_commit is None:
                supplemental_commit = training["commit"]
            prior_digest = primary.check_prior_report(previous, seed, supplemental_commit, cfg)
            if training["commit"] != supplemental_commit or training["prior_report_sha256"] != prior_digest:
                raise ValueError("unmatched chain of transferred controllers")
        subset, observed[str(seed)] = checked_seed(records, training, seed, cfg, plan)
        indexed.update(subset)
        configurations.setdefault(digest(cfg), []).append(seed)
        previous = training
    by_seed = {str(s): comparison.paired_effects(indexed, [s]) for s in seeds}
    # Recompute all central effects directly from per-task numerators.
    for s in seeds:
        counts = observed[str(s)]["arms"]
        for h, (control, _) in comparison.CONTRASTS.items():
            other = observed["101"]["arms"]["frozen"] if control == "frozen" else counts[control]
            for rule in comparison.RULES:
                effect = counts["swpl_corr"]["rules"][rule]["accuracy"] - other["rules"][rule]["accuracy"]
                if abs(effect - by_seed[str(s)][h]["rules"][rule]["effect"]) > 1e-12:
                    raise ValueError("paired analysis disagrees with request counts")
    combined = []
    for cfg_sha, same_config in configurations.items():
        if len(same_config) < 2:
            continue
        contrasts = comparison.paired_effects(indexed, same_config)
        for item in contrasts.values():
            for summary in item["rules"].values():
                summary["seed_effect_sample_sd"] = stdev(summary["seed_effects"].values())
        combined.append({"config_sha256": cfg_sha, "seeds": same_config, "contrasts": contrasts})
    return {"schema": 1, "scope": plan["scope"], "primary_plan_sha256": primary.PLAN_SHA,
            "shared_method_sha256": primary.METHOD_SHA, "seeds": seeds, "matched_examples": 16,
            "reference_requests_reused": 16 + plan["new_evaluations_per_seed"],
            "additional_requests": plan["new_evaluations_per_seed"] * (len(seeds)-1),
            "observations": observed, "per_seed": by_seed, "by_identical_configuration": combined,
            "primary_rule": plan["scoring_primary"], "sensitivity_rules": plan["sensitivity"],
            "bootstrap_seed": comparison.BOOTSTRAP_SEED, "bootstrap_repeats": comparison.REPEATS,
            "interpretation": [
                "Exploratory development only. Each request received its own score. No test split.",
                "The seed-101 rows overlap the original panel. One frozen response is reused per input.",
                "Report each seed separately. Aggregate only identical settings. Code revisions and fingerprints are retained.",
                "Effects are correlated minus control in equal-task-weighted accuracy. H-F2/H-F3 use Bonferroni.",
                "A zero-width interval is withheld. Equality of the observed scores cannot establish equivalence.",
                "With one seed, input resampling does not cover training-seed variation. Three seeds remain a small sample.",
                "The expected-weight contrast includes finite-precision effects. H-F4 is outside this study."
            ]}


def report(data, baseline, methods, training_report, supplements):
    full = read_scope(baseline, data, True) + read_scope(methods, data, False)
    parent = [r for r in full if r["arm"] in ("frozen", *PRIMARY_EVAL_ARMS)]
    groups = [(101, parent, read_json(training_report), read_json(primary.Q / "configs/f3.optimized.t4-r15.json"))]
    for folder, previous in supplements:
        records = read_scope(folder, data, False, primary_only=True)
        groups.append((records[0]["seed"], records, read_json(previous), read_json(primary.CONFIG)))
    return analyze(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "baseline", "methods", "training-report", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--supplement", metavar=("PANEL", "REPORT"), nargs=2, type=Path, action="append", default=[])
    args = parser.parse_args()
    result = report(args.data, args.baseline, args.methods, args.training_report, args.supplement)
    with args.out.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(result, output, sort_keys=True, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
