#!/usr/bin/env python3
"""Paired, exploratory analysis of the fixed IC-SWPL Phase 3 matrix.

This module reads results and saved per-input losses.  It never trains models,
chooses model checkpoints, or changes the predeclared experimental matrix.
The primary score is expected SINGLE-DRAW MSE, not ensemble-mean MSE.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
TASKS = ("smooth2", "switch2")
WIDTHS = (8, 32, 128, 512)
SEEDS = set(range(5))
REQUIRED_COLUMNS = {
    "task", "width", "seed", "method", "rank", "cap_mode", "cap",
    "rho", "budget", "model_key", "origin", "probe_mse",
}
CONFIG_FIELDS = ("method", "rank", "cap_mode", "cap", "budget")
GROUP_FIELDS = [
    "hypothesis", "primary", "comparison", "task", "width",
    "candidate_method", "candidate_rank", "candidate_cap_mode",
    "candidate_cap", "candidate_budget", "reference_method",
    "reference_rank", "reference_cap_mode", "reference_cap", "reference_budget",
]


def norm_float(value: Any) -> float:
    return round(float(value), 12)


def config_key(row: dict[str, Any], **updates: Any) -> tuple[Any, ...]:
    r = dict(row)
    r.update(updates)
    return (
        r["task"], int(r["width"]), int(r["seed"]), str(r["method"]),
        int(r["rank"]), str(r["cap_mode"]), norm_float(r["cap"]), int(r["budget"]),
    )


def artifact_key(row: dict[str, Any]) -> tuple[str, int, int, str]:
    return str(row["task"]), int(row["width"]), int(row["seed"]), str(row["model_key"])


def find_one(index: dict, row: dict, **updates: Any) -> dict | None:
    return index.get(config_key(row, **updates))


def load_data(directory: Path, expected_rows: int) -> tuple[pd.DataFrame, dict, dict]:
    path = directory / "all_results.csv"
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required result columns: {sorted(missing)}")
    if len(df) != expected_rows:
        raise ValueError(f"Expected the COMPLETE {expected_rows}-row matrix, got {len(df)}")
    for field in ("width", "seed", "rank", "budget"):
        df[field] = df[field].astype(int)
    for field in ("cap", "rho"):
        df[field] = df[field].fillna(0.0).astype(float)
    df["cap_mode"] = df["cap_mode"].fillna("none")
    if not np.isfinite(df["probe_mse"]).all() or (df["probe_mse"] < 0).any():
        raise ValueError("Primary MSE must be finite and nonnegative")
    rows = df.to_dict("records")
    index: dict[tuple, dict] = {}
    for row in rows:
        key = config_key(row)
        if key in index:
            raise ValueError(f"Duplicate configuration/seed record: {key}")
        index[key] = row

    losses: dict[tuple, np.ndarray] = {}
    loss_metadata: dict[tuple, dict] = {}
    for path in sorted((directory / "groups").glob("*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            if "rows" not in archive:
                continue
            saved_rows = json.loads(str(archive["rows"]))
            for row in saved_rows:
                key = artifact_key(row)
                for metric, suffix in (("mse", "probe_loss"), ("map", "probe_map_loss")):
                    array_key = f"{row['model_key']}__{suffix}"
                    if array_key not in archive:
                        if metric == "mse":
                            raise ValueError(f"Missing {array_key} in {path.name}")
                        continue
                    loss = np.asarray(archive[array_key], dtype=np.float64)
                    if loss.shape != (8192,) or not np.isfinite(loss).all():
                        raise ValueError(f"Invalid per-input loss array: {path.name}:{array_key}")
                    item_key = (*key, metric)
                    if item_key in losses:
                        raise ValueError(f"Duplicate per-input loss artifact: {item_key}")
                    losses[item_key] = loss
                    loss_metadata[item_key] = {"npz": path.name, "array": array_key}
    for row in rows:
        key = (*artifact_key(row), "mse")
        if key not in losses:
            raise ValueError(f"No primary per-input loss artifact for {key}")
        delta = abs(float(losses[key].mean()) - float(row["probe_mse"]))
        if delta > 1e-9:
            raise ValueError(f"CSV/per-input risk discrepancy {delta:g}: {key}")
    return df, index, losses


def make_comparisons(df: pd.DataFrame, index: dict, losses: dict) -> pd.DataFrame:
    result: list[dict] = []

    def append(candidate: dict, reference: dict | None, name: str,
               hypothesis: str = "control", primary: bool = False,
               ref_metric: str = "mse") -> None:
        if reference is None:
            return
        candidate_mse = float(candidate["probe_mse"])
        metric_column = "probe_" + ref_metric
        if metric_column not in reference or not np.isfinite(reference[metric_column]):
            return
        reference_mse = float(reference[metric_column])
        if reference_mse <= 0:
            raise ValueError("Relative MSE requires a strictly positive reference MSE")
        row = {
            "hypothesis": hypothesis, "primary": bool(primary), "comparison": name,
            "task": candidate["task"], "width": int(candidate["width"]),
            "seed": int(candidate["seed"]),
            "candidate_model_key": candidate["model_key"],
            "reference_model_key": reference["model_key"],
            "candidate_origin": candidate["origin"], "reference_origin": reference["origin"],
            "candidate_mse": candidate_mse, "reference_mse": reference_mse,
            "mse_ratio": candidate_mse / reference_mse,
            "absolute_improvement": reference_mse - candidate_mse,
            "relative_improvement": 1.0 - candidate_mse / reference_mse,
            "win": candidate_mse < reference_mse,
            "five_pct_improvement": candidate_mse <= 0.95 * reference_mse,
            "five_pct_degradation": candidate_mse >= 1.05 * reference_mse,
            "reference_metric": ref_metric,
        }
        ood_column = "probe_ood_" + ref_metric
        if ("probe_ood_mse" in candidate and ood_column in reference
                and np.isfinite(candidate["probe_ood_mse"]) and np.isfinite(reference[ood_column])):
            row["candidate_ood_mse"] = float(candidate["probe_ood_mse"])
            row["reference_ood_mse"] = float(reference[ood_column])
            row["ood_mse_ratio"] = row["candidate_ood_mse"] / row["reference_ood_mse"]
            row["ood_absolute_improvement"] = row["reference_ood_mse"] - row["candidate_ood_mse"]
            row["ood_win"] = row["candidate_ood_mse"] < row["reference_ood_mse"]
        for prefix, item in (("candidate", candidate), ("reference", reference)):
            for field in CONFIG_FIELDS:
                row[f"{prefix}_{field}"] = item[field]
            row[f"{prefix}_rho"] = float(item["rho"])
        if ref_metric == "map":
            row["reference_method"] = "same_fit_MAP"
        key_c = (*artifact_key(candidate), "mse")
        key_r = (*artifact_key(reference), ref_metric)
        row["input_n"] = 0
        row["input_paired_se"] = np.nan
        row["input_loss_difference_mean"] = np.nan
        if key_c in losses and key_r in losses:
            difference = losses[key_r] - losses[key_c]
            row["input_n"] = int(difference.size)
            row["input_paired_se"] = float(difference.std(ddof=1) / math.sqrt(difference.size))
            row["input_loss_difference_mean"] = float(difference.mean())
            if abs(row["input_loss_difference_mean"] - row["absolute_improvement"]) > 1e-9:
                raise ValueError(f"Paired per-input difference differs from CSV means: {name}")
        result.append(row)

    for c in df.to_dict("records"):
        method = str(c["method"])
        if method == "cond":
            base = find_one(index, c, method="base", rank=0, cap_mode="none", cap=0., budget=0)
            append(c, base, "cond_vs_base")
            det = find_one(index, c, method="det")
            is_h3 = c["cap_mode"] == "absolute" and math.isclose(c["cap"], .05)
            append(c, det, "cond_vs_det", "H3", is_h3)
            append(c, c, "cond_vs_MAP", "H3", is_h3, "map")
            uncond = find_one(index, c, method="uncond")
            append(c, uncond, "cond_vs_uncond")
            residual = find_one(index, c, method="resid", cap_mode="none", cap=0.)
            append(c, residual, "cond_vs_resid")
            continuation = find_one(index, c, method="continue", rank=0, cap_mode="none", cap=0.)
            append(c, continuation, "cond_vs_continue")

        # H1 is predeclared at width 512 for cond; other widths / det are controls.
        if (method in ("cond", "det") and c["cap_mode"] == "absolute"
                and math.isclose(c["cap"], .05) and c["rank"] == 2 and c["budget"] == 600):
            reference = find_one(index, c, cap_mode="relative", cap=.1)
            append(c, reference, "absolute_005_vs_relative_010", "H1",
                   method == "cond" and c["width"] == 512)

        # K labels count shared latent signs, not matrix rank.
        if (method in ("cond", "det") and c["cap_mode"] == "absolute"
                and math.isclose(c["cap"], .05) and c["width"] in (32, 512)):
            if c["rank"] in (1, 4):
                reference = find_one(index, c, rank=2)
                append(c, reference, f"direction_K{c['rank']}_vs_K2", "H2",
                       method == "cond" and c["rank"] == 4 and c["budget"] == 600)
            if c["rank"] == 4:
                reference = find_one(index, c, rank=1)
                append(c, reference, "direction_K4_vs_K1", "H2",
                       method == "cond" and c["budget"] == 600)

        if c["budget"] == 2400:
            reference = find_one(index, c, budget=600)
            append(c, reference, "budget_2400_vs_600", "H4", True)

    pairs = pd.DataFrame(result)
    if pairs.empty:
        raise ValueError("No paired comparisons could be constructed")
    return pairs.sort_values(GROUP_FIELDS + ["seed"]).reset_index(drop=True)


def summarize(pairs: pd.DataFrame) -> pd.DataFrame:
    summaries: list[dict] = []
    for key, group in pairs.groupby(GROUP_FIELDS, dropna=False, sort=True):
        if set(group.seed.tolist()) != SEEDS or len(group) != 5:
            raise ValueError(f"Every comparison must contain exactly seeds 0..4: {key}")
        row = dict(zip(GROUP_FIELDS, key))
        absolute = group.absolute_improvement.to_numpy()
        wins = int(group.win.sum())
        improved = int(group.five_pct_improvement.sum())
        degraded = int(group.five_pct_degradation.sum())
        median_gain = float(np.median(absolute))
        decision = "UNCERTAIN"
        if improved >= 4 and median_gain >= 1e-4:
            decision = "PASS"
        elif degraded >= 4 and median_gain <= -1e-4:
            decision = "FAIL"
        row.update(n_seeds=len(group), wins=wins, five_pct_improved=improved,
                   five_pct_degraded=degraded, decision=decision)
        if "ood_win" in group:
            row["ood_wins"] = int(group.ood_win.fillna(False).sum())
        for field in ("candidate_mse", "reference_mse", "mse_ratio", "absolute_improvement",
                      "relative_improvement", "input_paired_se", "candidate_ood_mse",
                      "reference_ood_mse", "ood_mse_ratio", "ood_absolute_improvement"):
            if field not in group:
                continue
            values = group[field].dropna().to_numpy()
            median = float(np.median(values)) if len(values) else np.nan
            lower = float(np.min(values)) if len(values) else np.nan
            upper = float(np.max(values)) if len(values) else np.nan
            row[field + "_median"] = median
            row[field + "_min"] = lower
            row[field + "_max"] = upper
            row[field + "_median_range"] = (f"{median:.6g} [{lower:.6g}, {upper:.6g}]"
                                                   if len(values) else "unavailable")
        row["absolute_improvement_mean"] = float(absolute.mean())
        row["seed_difference_sd"] = float(absolute.std(ddof=1))
        row["seed_difference_se"] = float(absolute.std(ddof=1) / math.sqrt(len(absolute)))
        row["descriptive_2se_lower"] = row["absolute_improvement_mean"] - 2 * row["seed_difference_se"]
        row["descriptive_2se_upper"] = row["absolute_improvement_mean"] + 2 * row["seed_difference_se"]
        row["input_se_available_seeds"] = int(group.input_paired_se.notna().sum())
        row["uncertainty_note"] = "2SE descriptive; not exact95% CI; seed SE and input SE not combined"
        summaries.append(row)
    return pd.DataFrame(summaries).sort_values(GROUP_FIELDS).reset_index(drop=True)


def _base_ratios(df: pd.DataFrame) -> pd.DataFrame:
    base = df.loc[df.method.eq("base"), ["task", "width", "seed", "probe_mse"]]
    base = base.rename(columns={"probe_mse": "base_mse"})
    out = df.merge(base, on=["task", "width", "seed"], validate="many_to_one")
    out["base_ratio"] = out.probe_mse / out.base_mse
    return out


def diagnostic_tables(df: pd.DataFrame, directory: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Label-aware decomposition for the currently selected finite-state model.

    A gap is an algebraic diagnostic, not a clean attribution to optimization,
    representation, or statistical estimation.  In particular the MAP state
    is not necessarily the loss-minimizing state.
    """
    values = _base_ratios(df)
    selected = values.loc[values.method.eq("cond") & values.cap_mode.eq("absolute")
                          & np.isclose(values.cap, .05)].copy()
    selected["current_state_set_gap"] = selected.probe_oracle - selected.probe_box_oracle_mse
    selected["current_MAP_selection_gap"] = selected.probe_map - selected.probe_oracle
    selected["sampling_vs_MAP_gap"] = selected.probe_mse - selected.probe_map
    selected["total_gap_from_box"] = selected.probe_mse - selected.probe_box_oracle_mse
    selected["decomposition_residual"] = (
        selected.current_state_set_gap + selected.current_MAP_selection_gap
        + selected.sampling_vs_MAP_gap - selected.total_gap_from_box)
    if ((selected.current_state_set_gap < -1e-9).any()
            or (selected.current_MAP_selection_gap < -1e-9).any()
            or (selected.decomposition_residual.abs() > 1e-9).any()):
        raise ValueError("Label-aware oracle nesting/decomposition failed")
    selected["risk_variance_residual"] = (
        selected.probe_mse - selected.probe_ensemble_mse - selected.probe_output_variance)
    if (selected.risk_variance_residual.abs() > 1e-9).any():
        raise ValueError("Expected MSE must equal ensemble-mean MSE plus output variance")
    metrics = [
        "base_mse", "probe_box_oracle_mse", "probe_oracle", "probe_map", "probe_mse",
        "probe_ensemble_mse", "probe_output_variance", "current_state_set_gap",
        "current_MAP_selection_gap", "sampling_vs_MAP_gap", "total_gap_from_box",
        "probe_half_rms_ratio", "probe_noise_sd_ratio", "probe_p_input_sd",
        "probe_p_certainty", "probe_coordinate_saturation_fraction", "initial_noise_sd_ratio",
    ]
    for metric in ("probe_box_oracle_mse", "probe_oracle", "probe_map", "probe_mse",
                   "current_state_set_gap", "current_MAP_selection_gap", "sampling_vs_MAP_gap"):
        name = metric + "_over_base"
        selected[name] = selected[metric] / selected.base_mse
        metrics.append(name)
    metadata = ["task", "width", "seed", "rank", "budget", "cap_mode", "cap", "rho",
                "model_key", "best_step", "stored_params", "trainable_params"]
    metrics = [name for name in metrics if name in selected.columns]
    output = selected[metadata + metrics + ["decomposition_residual", "risk_variance_residual"]].copy()
    output["diagnostic_scope"] = "Post-hoc label-aware; current learned states/gate; not pure optimizer or representation errors"
    output = output.sort_values(["task", "width", "rank", "budget", "seed"])
    groups = ["task", "width", "rank", "budget", "cap_mode", "cap"]
    records = []
    for key, sub in output.groupby(groups, dropna=False, sort=True):
        if len(sub) != 5 or set(sub.seed) != SEEDS:
            raise ValueError(f"Incomplete diagnostic seed group: {key}")
        record = dict(zip(groups, key))
        record["n_seeds"] = len(sub)
        for metric in metrics:
            series = sub[metric].dropna()
            record[metric + "_mean"] = float(series.mean())
            record[metric + "_median"] = float(series.median())
            record[metric + "_min"] = float(series.min())
            record[metric + "_max"] = float(series.max())
        record["diagnostic_scope"] = output.diagnostic_scope.iloc[0]
        record["aggregation_note"] = "Means of gaps add; medians of separate gaps need not sum to the median total gap"
        records.append(record)
    summary = pd.DataFrame(records)
    output.to_csv(directory / "diagnostics.csv", index=False)
    summary.to_csv(directory / "diagnostic_summary.csv", index=False)
    return output, summary


def _curve(ax: Any, frame: pd.DataFrame, x: str, y: str, label: str, color: str,
           linestyle: str = "-", marker: str = "o", band: bool = True) -> None:
    if frame.empty:
        return
    stat = frame.groupby(x)[y].agg(["median", "min", "max"]).sort_index()
    xx = stat.index.to_numpy(dtype=float)
    ax.plot(xx, stat["median"].to_numpy(), color=color, label=label,
            linestyle=linestyle, marker=marker, linewidth=1.8, markersize=4)
    if band:
        ax.fill_between(xx, stat["min"].to_numpy(), stat["max"].to_numpy(), color=color, alpha=.10)


def figures(df: pd.DataFrame, pairs: pd.DataFrame, directory: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 170})
    values = _base_ratios(df)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.4), sharex=True, sharey="row")
    for row, task in enumerate(TASKS):
        for col, cap in enumerate((.02, .05, .10)):
            ax = axes[row, col]
            frame = values.loc[values.task.eq(task) & values["rank"].eq(2) & values.budget.eq(600)]
            selected = frame.loc[frame.cap_mode.eq("absolute") & np.isclose(frame.cap, cap)]
            _curve(ax, selected.loc[selected.method.eq("cond")], "width", "base_ratio",
                   "Stochastic, absolute bound", "#0072B2")
            _curve(ax, selected.loc[selected.method.eq("det")], "width", "base_ratio",
                   "Trained deterministic, absolute bound", "#009E73", marker="s")
            relative = frame.loc[frame.cap_mode.eq("relative") & np.isclose(frame.cap, .1)
                                 & frame.method.eq("cond")]
            _curve(ax, relative, "width", "base_ratio", "Stochastic, 10% RMS bound",
                   "#D55E00", "--", "^")
            ax.axhline(1., color="0.4", linewidth=.9, linestyle=":")
            ax.set_xscale("log", base=2)
            ax.set_xticks(WIDTHS, [str(w) for w in WIDTHS])
            ax.grid(axis="y", alpha=.18)
            ax.set_title(f"{task} | absolute half-width {cap:.2f}")
            if col == 0:
                ax.set_ylabel("Expected one-draw MSE / frozen base")
            if row == 1:
                ax.set_xlabel("Hidden width")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(.5, .97), frameon=False)
    fig.suptitle("Absolute bounds and model width | 600 updates", y=1.01, fontsize=14)
    fig.text(.5, .01, "Medians across 5 paired seeds; shading shows min-max. Lower ratios are better.", ha="center")
    fig.tight_layout(rect=(0, .035, 1, .91))
    fig.savefig(directory / "absolute_scaling.png", bbox_inches="tight")
    fig.savefig(directory / "absolute_scaling.svg", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for row, task in enumerate(TASKS):
        for col, width in enumerate((32, 512)):
            ax = axes[row, col]
            frame = values.loc[values.task.eq(task) & values.width.eq(width)
                               & values.cap_mode.eq("absolute") & np.isclose(values.cap, .05)]
            for method, color, label, marker in (("cond", "#0072B2", "Stochastic", "o"),
                                                 ("det", "#009E73", "Trained deterministic", "s")):
                for budget, style in ((600, "-"), (2400, "--")):
                    selected = frame.loc[frame.method.eq(method) & frame.budget.eq(budget)]
                    _curve(ax, selected, "rank", "base_ratio", f"{label}, {budget}", color, style, marker)
            ax.axhline(1., color="0.4", linewidth=.9, linestyle=":")
            ax.set_xticks([1, 2, 4])
            ax.grid(axis="y", alpha=.18)
            ax.set_title(f"{task} | width {width}")
            if col == 0:
                ax.set_ylabel("Expected one-draw MSE / frozen base")
            if row == 1:
                ax.set_xlabel("Number of shared directions K")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(.5, .975), frameon=False)
    fig.suptitle("Shared directions and training budget | absolute half-width 0.05", y=1.01, fontsize=14)
    fig.text(.5, .01, "Medians and min-max over 5 seeds. Extended runs use repeated cosine cycles; K is not matrix rank.", ha="center")
    fig.tight_layout(rect=(0, .04, 1, .89))
    fig.savefig(directory / "direction_budget.png", bbox_inches="tight")
    fig.savefig(directory / "direction_budget.svg", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for row, task in enumerate(TASKS):
        for col, width in enumerate((32, 512)):
            ax = axes[row, col]
            frame = pairs.loc[pairs.task.eq(task) & pairs.width.eq(width)
                              & pairs.candidate_cap_mode.eq("absolute")
                              & np.isclose(pairs.candidate_cap, .05)]
            for comparison, label, color, marker in (("cond_vs_MAP", "Same-fit MAP", "#D55E00", "o"),
                                                      ("cond_vs_det", "Trained deterministic", "#0072B2", "s")):
                for budget, style in ((600, "-"), (2400, "--")):
                    selected = frame.loc[frame.comparison.eq(comparison)
                                         & frame.candidate_budget.eq(budget)]
                    _curve(ax, selected, "candidate_rank", "mse_ratio", f"vs {label}, {budget}", color, style, marker)
            ax.axhline(1., color="0.3", linewidth=1., linestyle=":")
            ax.set_xticks([1, 2, 4])
            ax.grid(axis="y", alpha=.18)
            ax.set_title(f"{task} | width {width}")
            if col == 0:
                ax.set_ylabel("Stochastic MSE / comparator MSE")
            if row == 1:
                ax.set_xlabel("Number of shared directions K")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(.5, .975), frameon=False)
    fig.suptitle("Does a random draw improve accuracy? | absolute half-width 0.05", y=1.01, fontsize=14)
    fig.text(.5, .01, "Below 1 favors stochastic inference. Medians and min-max over 5 paired seeds; no ensemble scoring.", ha="center")
    fig.tight_layout(rect=(0, .04, 1, .89))
    fig.savefig(directory / "stochasticity.png", bbox_inches="tight")
    fig.savefig(directory / "stochasticity.svg", bbox_inches="tight")
    plt.close(fig)


def write_overview(df: pd.DataFrame, pairs: pd.DataFrame, summary: pd.DataFrame, directory: Path) -> dict:
    overview: dict[str, Any] = {
        "records": len(df), "paired_seed_comparisons": len(pairs),
        "comparison_conditions": len(summary), "n_seeds_per_condition": 5,
        "score": "Exact expected single-draw standardized MSE on new 8192-point IID probe",
        "decision": "Exploratory: >=4/5 each improve >=5%, median absolute gain >=1e-4; FAIL symmetric",
        "uncertainty": "Paired input SE and across-seed SE reported separately; no fabricated combined uncertainty or corrected inference",
        "by_origin": {str(k): int(v) for k, v in df.groupby("origin").size().items()},
        "by_budget": {str(k): int(v) for k, v in df.groupby("budget").size().items()},
        "all_comparisons": {}, "primary_hypotheses": {},
    }
    for name, sub in pairs.groupby("comparison"):
        conditions = summary.loc[summary.comparison.eq(name)]
        overview["all_comparisons"][str(name)] = {
            "seed_pairs": len(sub), "wins": int(sub.win.sum()),
            "five_pct_wins": int(sub.five_pct_improvement.sum()),
            "condition_decisions": {str(k): int(v) for k, v in conditions.decision.value_counts().items()},
            "input_se_available_pairs": int(sub.input_paired_se.notna().sum()),
        }
    for name, sub in summary.loc[summary.primary].groupby("hypothesis"):
        fields = ["comparison", "task", "width", "candidate_method", "candidate_rank",
                  "candidate_budget", "reference_rank", "mse_ratio_median", "mse_ratio_min",
                  "mse_ratio_max", "wins", "five_pct_improved", "five_pct_degraded", "decision"]
        overview["primary_hypotheses"][str(name)] = sub[fields].to_dict("records")
    if "best_step" in df.columns:
        trained = df.loc[df.budget.gt(0)]
        overview["selected_at_budget_end"] = {
            str(budget): {"n": len(sub), "at_end": int((sub.best_step == budget).sum())}
            for budget, sub in trained.groupby("budget")
        }
    (directory / "analysis_summary.json").write_text(json.dumps(overview, indent=2, ensure_ascii=False) + "\n")
    return overview


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE, help="Directory containing completed result artifacts")
    parser.add_argument("--expected-rows", type=int, default=750)
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()
    directory = args.out.resolve()
    df, index, losses = load_data(directory, args.expected_rows)
    pairs = make_comparisons(df, index, losses)
    summary = summarize(pairs)
    pairs.to_csv(directory / "paired_comparisons.csv", index=False)
    summary.to_csv(directory / "summary.csv", index=False)
    diagnostic_tables(df, directory)
    overview = write_overview(df, pairs, summary, directory)
    if not args.skip_figures:
        figures(df, pairs, directory)
    brief = {key: overview[key] for key in ("records", "paired_seed_comparisons", "comparison_conditions",
                                           "by_origin", "by_budget", "all_comparisons")}
    print(json.dumps(brief, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
