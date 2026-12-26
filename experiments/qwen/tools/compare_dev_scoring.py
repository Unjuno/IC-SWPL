"""Paired development-only score sensitivity analysis of independent requests."""
import argparse
import json
from pathlib import Path
import re

from src.analysis import paired_bootstrap, repeat_deterministic_rows
from src.data import read_json
from tools.diagnose_dev_scoring import RULES, audit_arm

TARGET = "swpl_corr"
CONTRASTS = {"H-F1": ("frozen", .95), "H-F2": ("swpl_corr_ind_eval", .975),
             "H-F3": ("swpl_corr_mean_eval", .975)}
REPEATS = 10000
BOOTSTRAP_SEED = 741


def audited_draws(folder, data, *, panel_only=False, primary_only=False):
    scores = {rule: [] for rule in RULES}
    arm = audit_arm(folder, data, scored=scores, panel_only=panel_only, primary_only=primary_only)
    summary, run = (read_json(folder / (key + ".json")) for key in ("summary", "run"))
    if (run["device"] != "cpu" or run["evaluation_dtype"] != summary["evaluation_dtype"]
            or summary.get("evaluation_dtype") not in ("bfloat16", "float32")):
        raise ValueError("expected local, precision-matched evaluation")
    return {**arm, **({"panel_sha256": run["panel_sha256"]} if panel_only or primary_only else {}),
            "config_sha": run["config_sha"], "code_tree_sha": run["code_tree_sha"],
            "dtype": run["evaluation_dtype"], "base_sha": summary["base_sha"],
            "evaluation_base_sha": summary["evaluation_base_sha"],
            "controller_sha": summary["checkpoint_artifact_sha"], "scores": scores}


def paired_report(records):
    if not records:
        raise ValueError("empty development comparison")
    common = ("commit", "code_tree_sha", "config_sha", "dev_sha256", "dtype",
              "base_sha", "evaluation_base_sha")
    provenance = {key: records[0][key] for key in common}
    panels = {row.get("panel_sha256") for row in records}
    if len(panels) != 1:
        raise ValueError("cannot mix different development panels or full evaluations")
    if records[0].get("panel_sha256") is not None:
        provenance["panel_sha256"] = records[0]["panel_sha256"]
        common += ("panel_sha256",)
    if any(not re.fullmatch("[0-9a-f]{40}" if k == "commit" else "[0-9a-f]{64}", str(v))
           for k, v in provenance.items() if k != "dtype"):
        raise ValueError("incomplete comparison provenance")
    indexed = {}
    for r in records:
        if any(r[key] != value for key, value in provenance.items()):
            raise ValueError("mixed development provenance")
        key = (r["arm"], r["seed"])
        if key in indexed:
            raise ValueError("duplicate development arm")
        indexed[key] = r
    seeds = sorted(s for arm, s in indexed if arm == TARGET)
    required = {("frozen", 101)} | {(a, s) for s in seeds for a in (
        TARGET, "swpl_corr_ind_eval", "swpl_corr_mean_eval")}
    if not seeds or set(indexed) != required or indexed["frozen", 101]["controller_sha"] is not None:
        raise ValueError("expected one frozen baseline and all three matched arms per seed")
    for s in seeds:
        sha = indexed[TARGET, s]["controller_sha"]
        if not re.fullmatch("[0-9a-f]{64}", str(sha)) or any(
                indexed[a, s]["controller_sha"] != sha
                for a in ("swpl_corr_ind_eval", "swpl_corr_mean_eval")):
            raise ValueError("mismatched generator in a paired ablation")
    comparisons = paired_effects(indexed, seeds)
    return {"schema": 1, "scope": ("development_subset_only" if "panel_sha256" in provenance
                                  else "development_only"), "primary_rule": "protocol",
            "estimand": "correlated minus control in macro accuracy after independent scoring",
            "seeds": seeds, "provenance": provenance, "comparisons": comparisons,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "interpretation": [
                "Descriptive development data. No confirmatory decision.",
                "With one training seed, only observed examples are resampled and between-seed uncertainty is unknown.",
                "Replicating deterministic scores aligns cells without creating independent observations.",
                "H-F1 is separate. H-F2 and H-F3 use Bonferroni within their family. Sensitivity rules are exploratory.",
                "H-F3 includes the finite-precision difference between the expectation and the rounded controller mean."],
            "input_log_sha256": {f"{a}_{s}": indexed[a, s]["log_sha256"] for a,s in sorted(indexed)},
            "generator_sha256": {str(s): indexed[TARGET, s]["controller_sha"] for s in seeds}}


def paired_effects(indexed, seeds):
    """After panel and release checks, compare only matched scores and draw IDs."""
    comparisons = {}
    for hypothesis, (control, confidence) in CONTRASTS.items():
        rules = {}
        for rule in RULES:
            a = {s: indexed[TARGET, s]["scores"][rule] for s in seeds}
            b = {s: indexed[control, 101 if control == "frozen" else s]["scores"][rule]
                 for s in seeds}
            if control in ("frozen", "swpl_corr_mean_eval"):
                b = {s: repeat_deterministic_rows(b[s], a[s]) for s in seeds}
            result = paired_bootstrap(a, b, repeats=REPEATS, seed=BOOTSTRAP_SEED, confidence=confidence)
            if result["ci"][0] == result["ci"][1]:
                result["ci"] = None
                result["interval_warning"] = "No spread in the estimated interval. Equivalence is not established."
            components = result.get("combined_variance_components")
            if components and components["degrees_freedom"] == float("inf"):
                if components["grand_mean_standard_uncertainty"] != 0 or result["ci"] is not None:
                    raise ValueError("unexpected nonfinite degrees of freedom")
                # The variance estimate is zero. No finite df or threshold can
                # turn the degenerate interval into evidence for equivalence.
                components["degrees_freedom"] = None
                components["critical_value"] = None
            rules[rule] = result
        comparisons[hypothesis] = {"control": control, "status": "UNCERTAIN", "rules": rules}
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--arms", nargs="+", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = paired_report([audited_draws(folder, args.data) for folder in args.arms])
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(report, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
