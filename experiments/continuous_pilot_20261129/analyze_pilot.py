"""Descriptive analysis of the frozen IC-SWPL development pilot.

This module never trains or selects models. All reported intervals are observed
three-seed ranges, NOT confidence intervals. No confirmatory PASS/FAIL decision
is applied. It refuses an incomplete full-development CSV by default.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

TASKS = ("quadratic", "cubic", "quartic", "sine")
SEEDS = (100, 101, 102)
MODES = ("B", "S0", "S", "D", "C", "U")
LABELS = {"B": "Frozen base", "S0": "Zero-mean stochastic",
          "S": "Free-mean stochastic", "D": "Deterministic control",
          "C": "Ordinary continuation", "U": "Unconditional stochastic"}
COLORS = {"S0": "#2563a6", "S": "#e07a23", "D": "#27845e",
          "C": "#8055a7", "U": "#657584", "B": "#303640"}


def filehash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ident(mode, cap=.1, amplitude=.2):
    return f"{mode}_cap{cap:.2f}_init{amplitude:.2f}"


def expected_records():
    rows = set()
    for task in TASKS:
        for seed in SEEDS:
            rows.add((task, seed, "B"))
            for cap in (.02, .1, .5):
                for mode in ("S0", "S", "D"):
                    rows.add((task, seed, ident(mode, cap, .2)))
            for mode in ("S0", "S"):
                rows.add((task, seed, ident(mode, .1, .8)))
            if task in ("quartic", "sine"):
                for mode in ("C", "U"):
                    rows.add((task, seed, ident(mode)))
    return rows


def bool_value(value):
    return value is True or str(value).lower() == "true"


def stats(values):
    a = np.asarray(list(values), dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"n": 0, "median": None, "min": None, "max": None}
    return {"n": int(len(a)), "median": float(np.median(a)),
            "min": float(a.min()), "max": float(a.max())}


def flat_stats(row, key, values):
    s = stats(values)
    for k, v in s.items():
        row[key+"_"+k] = v


def safe_ratio(new, ref):
    return float(new/ref) if ref > 0 else np.nan


def add_base_ratios(frame):
    bases = frame.loc[frame["mode"] == "B", ["task", "seed", "iid_mse", "ood_mse"]]
    bases = bases.rename(columns={"iid_mse": "iid_base_mse", "ood_mse": "ood_base_mse"})
    out = frame.merge(bases, on=["task", "seed"], validate="many_to_one")
    for split in ("iid", "ood"):
        den = out[split+"_base_mse"].replace(0, np.nan)
        out[split+"_ratio_to_base"] = out[split+"_mse"]/den
        out[split+"_improvement_pct_vs_base"] = 100*(1-out[split+"_ratio_to_base"])
    return out


def primary_rows(frame):
    return frame.loc[(frame["mode"] == "B") | (
        np.isclose(frame["kappa"], .1) & np.isclose(frame["init_scale"], .2)
    )].copy()


def summarize_conditions(frame):
    metrics = ["iid_mse", "ood_mse", "iid_ratio_to_base", "ood_ratio_to_base",
               "iid_improvement_pct_vs_base", "ood_improvement_pct_vs_base",
               "val_mse", "best_step", "training_seconds", "iid_mc_se", "ood_mc_se",
               "iid_draws", "ood_draws", "mean_weight_mse", "input_shuffled_mse",
               "independent_mse", "mean_shift_rms", "conditional_noise_rms_about_true_mean",
               "amplitude_rms", "actual_delta_rms", "noise_rms_over_base_rms",
               "mean_shift_rms_over_base_rms", "context_mean_sd_rms",
               "context_amplitude_sd_rms", "iid_prediction_variance_mean",
               "max_bound_violation", "near_boundary_fraction"]
    records = []
    for (task, model_id), g in frame.groupby(["task", "model_id"], sort=False):
        first = g.iloc[0]
        row = {"task": task, "model_id": model_id, "mode": first["mode"],
               "kappa": first["kappa"], "init_scale": first["init_scale"],
               "n_seeds": int(g["seed"].nunique()),
               "seeds": ",".join(map(str, sorted(g["seed"].tolist()))),
               "trainable_params": int(first["trainable_params"]),
               "stored_params": int(first["stored_params"]),
               "scope": "development; observed median/range; no confirmatory decision"}
        for metric in metrics:
            if metric in g:
                flat_stats(row, metric, g[metric])
        for split in ("iid", "ood"):
            row[split+"_mc_precision_ok_seeds"] = int(g[split+"_mc_precision_ok"].map(bool_value).sum())
        records.append(row)
    return pd.DataFrame(records)


def paired_comparisons(frame):
    records = []
    for (task, seed), g in frame.groupby(["task", "seed"], sort=False):
        lookup = {row["model_id"]: row for _, row in g.iterrows()}
        if g["data_sha256"].nunique() != 1:
            raise ValueError(f"Data fingerprints differ within {(task, seed)}")
        for _, new in g.iterrows():
            if new["mode"] == "B":
                continue
            refs = ["B", ident("D", float(new["kappa"]), .2), ident("C"), ident("U")]
            for ref_id in refs:
                if ref_id not in lookup or ref_id == new["model_id"]:
                    continue
                ref = lookup[ref_id]
                for split in ("iid", "ood"):
                    new_mse, ref_mse = float(new[split+"_mse"]), float(ref[split+"_mse"])
                    delta = ref_mse-new_mse
                    threshold = max(.05*ref_mse, 1e-4)
                    # Conservative sum of marginal MC SE estimates: not a paired
                    # confidence interval and not a formal uncertainty guarantee.
                    mc_bound = float(new[split+"_mc_se"])+float(ref[split+"_mc_se"])
                    records.append({
                        "task": task, "seed": int(seed), "split": split,
                        "new_model": new["model_id"], "new_mode": new["mode"],
                        "reference_model": ref_id, "reference_mode": ref["mode"],
                        "new_mse": new_mse, "reference_mse": ref_mse,
                        "mse_ratio": safe_ratio(new_mse, ref_mse),
                        "improvement_pct": 100*delta/ref_mse if ref_mse > 0 else np.nan,
                        "absolute_improvement": delta, "practical_threshold": threshold,
                        "practical_surplus": delta-threshold, "improved": bool(delta > 0),
                        "practical_improved": bool(delta >= threshold),
                        "practical_worsened": bool(-delta >= threshold),
                        "insufficient_absolute_headroom": bool(ref_mse < 1e-4),
                        "mc_se_sum_diagnostic": mc_bound,
                        "mc_se_sum_below_precision_target": bool(mc_bound <= .1*threshold),
                        "note": "development diagnostic only; no formal PASS/FAIL",
                    })
    return pd.DataFrame(records)


def summarize_pairs(pairs):
    records = []
    for key, g in pairs.groupby(["task", "split", "new_model", "reference_model"], sort=False):
        row = dict(zip(("task", "split", "new_model", "reference_model"), key))
        row.update(n_seeds=int(g["seed"].nunique()),
                   improved_seeds=int(g["improved"].sum()),
                   practical_improved_seeds=int(g["practical_improved"].sum()),
                   practical_worsened_seeds=int(g["practical_worsened"].sum()),
                   insufficient_headroom_seeds=int(g["insufficient_absolute_headroom"].sum()),
                   decision="NOT_APPLIED_DEVELOPMENT_3_SEEDS")
        for metric in ("mse_ratio", "improvement_pct", "absolute_improvement", "practical_surplus",
                       "mc_se_sum_diagnostic"):
            flat_stats(row, metric, g[metric])
        records.append(row)
    return pd.DataFrame(records)


def diagnostic_comparisons(frame):
    rows = []
    for _, row in frame.loc[frame["mode"].isin(("S0", "S", "U", "I"))].iterrows():
        for diagnostic in ("mean_weight", "input_shuffled", "independent"):
            key = diagnostic+"_mse"
            if key not in row or not np.isfinite(row[key]):
                continue
            measured, original = float(row[key]), float(row["iid_mse"])
            rows.append({"task": row["task"], "seed": int(row["seed"]),
                         "model_id": row["model_id"], "mode": row["mode"],
                         "diagnostic": diagnostic, "diagnostic_mse": measured,
                         "stochastic_mse": original,
                         "diagnostic_to_stochastic_ratio": safe_ratio(measured, original),
                         "stochastic_to_diagnostic_ratio": safe_ratio(original, measured),
                         "diagnostic_worsened": bool(measured > original),
                         "note": "same fitted model; not a retrained ablation"})
    return pd.DataFrame(rows)


def summarize_diagnostics(frame):
    rows = []
    for (task, model_id, diagnostic), g in frame.groupby(["task", "model_id", "diagnostic"], sort=False):
        row = {"task": task, "model_id": model_id, "diagnostic": diagnostic,
               "n_seeds": int(g["seed"].nunique()),
               "diagnostic_worsened_seeds": int(g["diagnostic_worsened"].sum())}
        for name in ("diagnostic_to_stochastic_ratio", "stochastic_to_diagnostic_ratio", "diagnostic_mse"):
            flat_stats(row, name, g[name])
        rows.append(row)
    return pd.DataFrame(rows)


def plot_results(root, frame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 12, "axes.labelsize": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "savefig.dpi": 200})
    env = json.loads((root/"environment.json").read_text())
    cpu = env.get("cpu", "CPU recorded in environment.json")
    mhz = env.get("observed_mhz", "unrecorded")
    footer = ("Exploratory development pilot: 3 paired seeds per task; error bars show observed min-max, not confidence intervals.\n"
              f"{cpu}; observed {mhz} MHz (clock not fixed); CPU FP64; train batch 64; eval chunk 128; 1 BLAS thread/worker.")

    primary = primary_rows(frame)

    def decorate(ax, ylabel=False):
        ax.set_yscale("log")
        ax.axhline(1, color="#555555", linestyle="--", linewidth=.85, zorder=1)
        ax.grid(axis="y", which="major", alpha=.22)
        if ylabel:
            ax.set_ylabel("IID MSE / paired frozen-base MSE")

    def range_point(ax, position, values, color, marker="o"):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values) & (values > 0)]
        if not len(values):
            return
        med = np.median(values)
        ax.errorbar(position, med, yerr=[[med-values.min()], [values.max()-med]],
                    fmt=marker, color=color, capsize=3, markersize=6, linewidth=1.4, zorder=3)
        ax.scatter(position+np.linspace(-.10, .10, len(values)), values,
                   color=color, alpha=.42, s=17, zorder=2)

    fig, axes = plt.subplots(2, 4, figsize=(15.2, 9.7), squeeze=False)
    for col, task in enumerate(TASKS):
        g = primary.loc[primary["task"] == task]
        ax = axes[0, col]
        for j, mode in enumerate(("S0", "S", "D", "C", "U")):
            values = g.loc[g["mode"] == mode, "iid_ratio_to_base"].to_numpy()
            if len(values):
                range_point(ax, j, values, COLORS[mode])
            else:
                ax.text(j, .04, "not run", transform=ax.get_xaxis_transform(), rotation=90,
                        ha="center", va="bottom", color="#666666", fontsize=8)
        ax.set_xticks(range(5), ("S0", "S", "D", "C", "U"))
        ax.set_xlim(-.5, 4.5)
        ax.set_title(task.capitalize())
        decorate(ax, col == 0)
        ax.set_xlabel("Primary cap 0.10; initial amplitude 0.20")

        ax = axes[1, col]
        labels = []
        for j, mode in enumerate(("S0", "S")):
            rows = g.loc[g["mode"] == mode]
            for k, diagnostic in enumerate((False, True)):
                pos = 2*j+k
                vals = (rows["mean_weight_mse"]/rows["iid_base_mse"]).to_numpy() if diagnostic else rows["iid_ratio_to_base"].to_numpy()
                vals = vals[np.isfinite(vals) & (vals > 0)]
                labels.append(mode+(" mean" if diagnostic else " sample"))
                if not len(vals):
                    continue
                med = np.median(vals)
                ax.bar(pos, med, width=.65, color=COLORS[mode], alpha=.35 if diagnostic else .85,
                       hatch="//" if diagnostic else None, edgecolor=COLORS[mode], linewidth=.8)
                ax.errorbar(pos, med, yerr=[[med-vals.min()], [vals.max()-med]],
                            fmt="none", color="#25313a", capsize=3, linewidth=1)
        ax.set_xticks(range(4), labels, rotation=30, ha="right")
        ax.set_title("Same-fit mean weights vs one draw", fontsize=10)
        decorate(ax, col == 0)
    handles = [Line2D([0], [0], marker="o", linestyle="none", color=COLORS[m], label=m+": "+LABELS[m])
               for m in ("S0", "S", "D", "C", "U")]
    fig.suptitle("IC-SWPL: primary comparisons and same-fit mean-weight diagnostics", fontsize=16, y=.995)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .960), ncol=3, frameon=False, fontsize=9)
    fig.text(.5, .012, footer, ha="center", va="bottom", fontsize=8)
    fig.tight_layout(rect=(0, .075, 1, .90), h_pad=2.2)
    for suffix in ("png", "svg"):
        fig.savefig(root/("primary_results."+suffix), bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(15.2, 9.7), squeeze=False)
    for col, task in enumerate(TASKS):
        g = frame.loc[frame["task"] == task]
        ax = axes[0, col]
        for mode in ("S0", "S", "D"):
            medians, lows, highs = [], [], []
            for cap in (.02, .1, .5):
                vals = g.loc[(g["mode"] == mode) & np.isclose(g["kappa"], cap)
                             & np.isclose(g["init_scale"], .2), "iid_ratio_to_base"].to_numpy()
                vals = vals[np.isfinite(vals) & (vals > 0)]
                if len(vals):
                    medians.append(np.median(vals)); lows.append(vals.min()); highs.append(vals.max())
                else:
                    medians.append(np.nan); lows.append(np.nan); highs.append(np.nan)
            ax.plot((.02, .1, .5), medians, "o-", color=COLORS[mode], linewidth=1.4, label=mode)
            ax.fill_between((.02, .1, .5), lows, highs, color=COLORS[mode], alpha=.12)
        ax.set_xscale("log")
        ax.set_xticks((.02, .1, .5), ("0.02", "0.10", "0.50"))
        ax.minorticks_off()
        ax.set_title(task.capitalize())
        ax.set_xlabel("Coordinate cap / frozen-layer RMS")
        decorate(ax, col == 0)

        ax = axes[1, col]
        for mode in ("S0", "S"):
            medians, lows, highs = [], [], []
            for amp in (.2, .8):
                vals = g.loc[(g["mode"] == mode) & np.isclose(g["kappa"], .1)
                             & np.isclose(g["init_scale"], amp), "iid_ratio_to_base"].to_numpy()
                vals = vals[np.isfinite(vals) & (vals > 0)]
                if len(vals):
                    medians.append(np.median(vals)); lows.append(vals.min()); highs.append(vals.max())
                else:
                    medians.append(np.nan); lows.append(np.nan); highs.append(np.nan)
            ax.errorbar((.2, .8), medians,
                        yerr=[np.asarray(medians)-lows, np.asarray(highs)-medians],
                        fmt="o-", color=COLORS[mode], capsize=3, linewidth=1.4)
        ax.set_xticks((.2, .8), ("0.20", "0.80"))
        ax.set_xlim(.10, .90)
        ax.set_xlabel("Initial amplitude / cap (cap fixed at 0.10)")
        ax.set_title("Initialization sensitivity", fontsize=10)
        decorate(ax, col == 0)
    fig.suptitle("IC-SWPL: all prespecified cap and initialization sensitivities", fontsize=16, y=.995)
    handles = [Line2D([0], [0], marker="o", color=COLORS[m], label=m+": "+LABELS[m]) for m in ("S0", "S", "D")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .955), ncol=3, frameon=False, fontsize=10)
    fig.text(.5, .012, footer, ha="center", va="bottom", fontsize=8)
    fig.tight_layout(rect=(0, .075, 1, .90), h_pad=2.2)
    for suffix in ("png", "svg"):
        fig.savefig(root/("sensitivity_results."+suffix), bbox_inches="tight")
    plt.close(fig)


def analyze(root, allow_partial=False, make_plots=True):
    root = Path(root)
    source = root/"all_results.csv"
    frame = pd.read_csv(source)
    if frame.duplicated(["task", "seed", "model_id"]).any():
        raise ValueError("Duplicate task/seed/model records")
    observed = {(str(r.task), int(r.seed), str(r.model_id)) for r in frame.itertuples()}
    expected = expected_records()
    missing, unexpected = sorted(expected-observed), sorted(observed-expected)
    if unexpected or (missing and not allow_partial):
        raise ValueError(f"Incomplete/changed design: missing={missing}, unexpected={unexpected}")
    for col in ("iid_mse", "ood_mse", "val_mse", "training_seconds"):
        if not np.isfinite(frame[col]).all() or (frame[col] < 0).any():
            raise ValueError(f"Invalid numeric values in {col}")
    frame = add_base_ratios(frame)
    primary = primary_rows(frame)
    condition_summary = summarize_conditions(frame)
    primary_summary = summarize_conditions(primary)
    pairs = paired_comparisons(frame)
    pair_summary = summarize_pairs(pairs)
    diagnostic = diagnostic_comparisons(frame)
    diagnostic_summary = summarize_diagnostics(diagnostic)
    for name, data in (("results_with_base_ratios.csv", frame),
                       ("condition_summary.csv", condition_summary),
                       ("primary_summary.csv", primary_summary),
                       ("paired_comparisons.csv", pairs), ("paired_summary.csv", pair_summary),
                       ("diagnostic_comparisons.csv", diagnostic),
                       ("diagnostic_summary.csv", diagnostic_summary)):
        data.to_csv(root/name, index=False)

    primary_ids = set(primary["model_id"])
    chosen_pairs = pair_summary.loc[(pair_summary["new_model"].isin(primary_ids))
                                    & (pair_summary["reference_model"].isin(primary_ids))]
    compact = []
    for row in primary_summary.to_dict("records"):
        keys = ("task", "mode", "n_seeds", "stored_params", "iid_mse_median", "iid_mse_min", "iid_mse_max",
                "iid_ratio_to_base_median", "iid_ratio_to_base_min", "iid_ratio_to_base_max",
                "ood_ratio_to_base_median", "ood_ratio_to_base_min", "ood_ratio_to_base_max",
                "noise_rms_over_base_rms_median", "mean_shift_rms_over_base_rms_median",
                "iid_prediction_variance_mean_median", "iid_mc_precision_ok_seeds")
        compact.append({k: row[k] for k in keys if k in row})
    summary = {
        "scope": "development pilot; 3 paired seeds/task; no confirmatory claims",
        "source_csv_sha256": filehash(source), "analysis_source_sha256": filehash(__file__),
        "unique_development_seeds": sorted(map(int, frame["seed"].unique())),
        "task_seed_groups": int(frame.groupby(["task", "seed"]).ngroups),
        "trajectories": int(len(frame)), "expected_trajectories": len(expected),
        "primary_and_control_trajectories": int(len(primary)),
        "condition_groups": len(condition_summary), "missing_records": missing,
        "complete_finite_design": not missing and not unexpected,
        "records_per_task": frame.groupby("task").size().astype(int).to_dict(),
        "primary": compact,
        "primary_paired_comparisons": chosen_pairs.to_dict("records"),
        "iid_mc_precision_failures": int((~frame["iid_mc_precision_ok"].map(bool_value)).sum()),
        "ood_mc_precision_failures": int((~frame["ood_mc_precision_ok"].map(bool_value)).sum()),
        "max_reported_bound_violation": float(frame["max_bound_violation"].max()),
        "max_mse_decomposition_error": float(max(frame["iid_mse_decomposition_error"].max(),
                                                  frame["ood_mse_decomposition_error"].max())),
        "limitations": [
            "Three development seeds; not the planned twenty-seed confirmatory phase.",
            "156 trajectories reuse twelve bases; they are not 156 independent seeds.",
            "Observed seed ranges are not confidence intervals.",
            "Primary score averages losses of single draws, not loss of averaged predictions.",
            "Reported input_se still contains finite Monte Carlo variability.",
            "Evaluation MC precision criterion uses the frozen-base MSE; comparison-specific precision is diagnostic only here.",
            "per_input_p95_loss is a quantile of per-input draw-averaged losses, not a single-draw loss quantile.",
            "Weight noise and output variance are separate measurements.",
            "Sensitivity winners do not replace the cap=.10, initial-amplitude=.20 primary condition.",
            "No language-model experiment or compute-efficiency claim is implied.",
        ],
    }
    # Convert pandas/NumPy NaN into JSON null rather than nonstandard NaN tokens.
    def clean(value):
        if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)): return [clean(v) for v in value]
        if isinstance(value, (float, np.floating)): return float(value) if np.isfinite(value) else None
        if isinstance(value, np.integer): return int(value)
        if isinstance(value, np.bool_): return bool(value)
        return value
    (root/"analysis_summary.json").write_text(json.dumps(clean(summary), ensure_ascii=False, indent=2))
    if make_plots:
        plot_results(root, frame)
    print(json.dumps({"rows": len(frame), "condition_groups": len(condition_summary),
                      "paired_rows": len(pairs), "complete": not missing and not unexpected}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    analyze(args.root, args.allow_partial, not args.no_plots)
