"""Simulation calibration for the crossed seed/example/draw bootstrap."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .analysis import paired_bootstrap_arrays


def _wilson(successes, trials, z=1.959963984540054):
    """95% Wilson interval for a binomial Monte Carlo rate."""
    p = successes / trials
    denom = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denom
    half = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    lower, upper = max(0.0, center - half), min(1.0, center + half)
    if lower < 1e-15:
        lower = 0.0
    if 1 - upper < 1e-15:
        upper = 1.0
    return [float(lower), float(upper)]


def simulate_pair(seeds, examples, draws, effect, rng, effect_heterogeneity=False,
                  task_effect_offset=0.0):
    """Balanced two-task Bernoulli data with shared seed/example heterogeneity.

    The probability-scale treatment effect is exactly ``effect``; arm outcomes
    are otherwise independent.
    """
    if not 0 <= task_effect_offset <= .5:
        raise ValueError("task effect offset must be in [0, 0.5]")
    example_counts = [examples, examples] if isinstance(examples, int) else list(examples)
    if len(example_counts) != 2 or min(example_counts) < 1:
        raise ValueError("provide positive example counts for both tasks")
    control = [np.empty((seeds, count, draws), dtype=np.uint8) for count in example_counts]
    treated = [np.empty_like(task) for task in control]
    # Each task's sampled evaluation examples are shared across training seeds.
    example_shifts = [rng.uniform(-.06, .06, size=count) for count in example_counts]
    for seed in range(seeds):
        seed_shift = rng.uniform(-.04, .04)
        for task, count in enumerate(example_counts):
            task_effect = effect + (task_effect_offset if task == 0 else -task_effect_offset)
            base = .5 + seed_shift + example_shifts[task]
            if effect_heterogeneity:
                p0 = np.full(count, .5)
                p1 = base + task_effect
            else:
                p0 = base - task_effect / 2
                p1 = base + task_effect / 2
            if np.any((p0 < 0) | (p0 > 1) | (p1 < 0) | (p1 > 1)):
                raise ValueError("selected task effect and probability shifts produce invalid Bernoulli probabilities")
            y0 = rng.binomial(1, p0[:, None], size=(count, draws))
            y1 = rng.binomial(1, p1[:, None], size=(count, draws))
            control[task][seed], treated[task][seed] = y0, y1
    return treated, control


def simulate_shared_target_null_family(seeds, examples, draws, rng,
                                       effect_heterogeneity=False,
                                       task_effect_offset=0.0):
    """Simulate two null contrasts that reuse one observed proposal arm.

    The two baseline arms are independently sampled, while the same target
    outcome arrays are reused in both paired comparisons. This captures the
    leading shared-arm dependence without claiming a Qwen outcome model.
    """
    if not 0 <= task_effect_offset <= .5:
        raise ValueError("task effect offset must be in [0, 0.5]")
    example_counts = [examples, examples] if isinstance(examples, int) else list(examples)
    if len(example_counts) != 2 or min(example_counts) < 1:
        raise ValueError("provide positive example counts for both tasks")
    target = [np.empty((seeds, count, draws), dtype=np.uint8) for count in example_counts]
    baselines = [[np.empty_like(task) for task in target] for _ in range(2)]
    example_shifts = [rng.uniform(-.06, .06, size=count) for count in example_counts]
    for seed in range(seeds):
        seed_shift = rng.uniform(-.04, .04)
        for task, count in enumerate(example_counts):
            base = .5 + seed_shift + example_shifts[task]
            task_offset = task_effect_offset if task == 0 else -task_effect_offset
            p_target = base + task_offset
            p_baseline = np.full(count, .5) if effect_heterogeneity else base
            if np.any((p_target < 0) | (p_target > 1)):
                raise ValueError("task offset and probability shifts produce invalid Bernoulli probabilities")
            target[task][seed] = rng.binomial(1, p_target[:, None], size=(count, draws))
            for baseline in baselines:
                baseline[task][seed] = rng.binomial(1, p_baseline[:, None], size=(count, draws))
    return [(target, baseline) for baseline in baselines]


def calibrate(seeds=20, examples=(128, 128), draws=16, simulation_reps=500,
              bootstrap_reps=1000, simulation_seed=20261204, effect_heterogeneity=False,
              task_effect_offset=0.0,
              effects=(0.0, .05, .075, .10), confidences=(.95, .975),
              mc_modes=(False, True), family_size=1,
              family_dependence="independent"):
    example_counts = [examples, examples] if isinstance(examples, int) else list(examples)
    if (len(example_counts) != 2 or min([seeds, *example_counts, draws, simulation_reps, bootstrap_reps]) < 1
            or not effects or any(not 0 <= e <= 1 for e in effects)
            or not confidences or any(not 0 < c < 1 for c in confidences)
            or not mc_modes or family_size < 1 or not 0 <= task_effect_offset <= .5
            or family_dependence not in {"independent", "shared_target"}
            or (family_dependence == "shared_target" and family_size != 2)):
        raise ValueError("all simulation sizes must be positive")
    rng = np.random.default_rng(simulation_seed)
    scenarios = []
    for mc_normal_approx in mc_modes:
        for effect in effects:
            for confidence in confidences:
                covered = 0
                excludes_zero = 0
                passes_protocol = 0
                familywise_any_exclusion = 0
                familywise_all_exclusion = 0
                shared_family_any_exclusion = 0
                shared_family_all_exclusion = 0
                bootstrap_covered = 0
                bootstrap_excludes_zero = 0
                bootstrap_passes = 0
                estimates = []
                widths = []
                component_samples = {}
                for _ in range(simulation_reps):
                    treated, control = simulate_pair(seeds, examples, draws, effect, rng,
                                                     effect_heterogeneity=effect_heterogeneity,
                                                     task_effect_offset=task_effect_offset)
                    report = paired_bootstrap_arrays(treated, control, repeats=bootstrap_reps,
                                                     seed=int(rng.integers(2**31)), confidence=confidence,
                                                     mc_normal_approx=mc_normal_approx)
                    lo, hi = report["ci"]
                    blo, bhi = report["bootstrap_ci"]
                    covered += lo <= effect <= hi
                    excludes_zero += lo > 0
                    if effect == 0:
                        family_any = lo > 0 or hi < 0
                        family_all = family_any
                        for _ in range(family_size - 1):
                            ft, fc = simulate_pair(seeds, examples, draws, 0.0,
                                                   np.random.default_rng(int(rng.integers(2**31))),
                                                   effect_heterogeneity=effect_heterogeneity,
                                                   task_effect_offset=task_effect_offset)
                            fr = paired_bootstrap_arrays(ft, fc, repeats=bootstrap_reps,
                                                         seed=int(rng.integers(2**31)), confidence=confidence,
                                                         mc_normal_approx=mc_normal_approx)
                            rejected = fr["ci"][0] > 0 or fr["ci"][1] < 0
                            family_any = family_any or rejected
                            family_all = family_all and rejected
                        familywise_any_exclusion += family_any
                        familywise_all_exclusion += family_all
                        if family_dependence == "shared_target" and family_size > 1:
                            family_pairs = simulate_shared_target_null_family(
                                seeds, examples, draws,
                                np.random.default_rng(int(rng.integers(2**31))),
                                effect_heterogeneity=effect_heterogeneity,
                                task_effect_offset=task_effect_offset)
                            rejected = []
                            for family_target, family_baseline in family_pairs[:family_size]:
                                family_report = paired_bootstrap_arrays(
                                    family_target, family_baseline, repeats=bootstrap_reps,
                                    seed=int(rng.integers(2**31)), confidence=confidence,
                                    mc_normal_approx=mc_normal_approx)
                                ci = family_report["ci"]
                                rejected.append(ci[0] > 0 or ci[1] < 0)
                            shared_family_any_exclusion += any(rejected)
                            shared_family_all_exclusion += all(rejected)
                    passes_protocol += effect >= .05 and report["effect"] >= .05 and lo > 0
                    bootstrap_covered += blo <= effect <= bhi
                    bootstrap_excludes_zero += blo > 0
                    bootstrap_passes += effect >= .05 and report["effect"] >= .05 and blo > 0
                    estimates.append(report["effect"])
                    widths.append(hi - lo)
                    for task, estimate in report["variance_components_by_task"].items():
                        if estimate["status"] != "ESTIMATED":
                            continue
                        record = component_samples.setdefault(task, {"raw": {}, "nonnegative": {}})
                        for kind in ("raw_variance_components", "nonnegative_variance_components"):
                            target = "raw" if kind.startswith("raw") else "nonnegative"
                            for name, value in estimate[kind].items():
                                record[target].setdefault(name, []).append(value)
                seed_var = .04**2 / 3 if effect_heterogeneity else 0.0
                example_var = .06**2 / 3 if effect_heterogeneity else 0.0
                shift_var = .04**2 / 3 + .06**2 / 3
                mc_var = ((.5 - shift_var - effect**2) if effect_heterogeneity else
                          (.5 - 2 * shift_var - effect**2 / 2)) / draws
                component_summary = {
                    "population_truth": {"seed_variance": seed_var, "example_variance": example_var,
                                         "seed_example_variance": 0.0,
                                         "mc_cell_mean_variance": mc_var},
                    "mean_estimates_by_task": {
                        task: {kind: {name: float(np.mean(values)) for name, values in metrics.items()}
                               for kind, metrics in record.items()}
                        for task, record in component_samples.items()},
                }
                scenarios.append({
                    "true_effect": effect,
                    "confidence": confidence,
                    "mc_normal_approx": mc_normal_approx,
                    "effect_heterogeneity": effect_heterogeneity,
                    "coverage": covered / simulation_reps,
                    "coverage_mc_se": float(np.sqrt((covered / simulation_reps) *
                                                       (1 - covered / simulation_reps) / simulation_reps)),
                    "coverage_mc_wilson95": _wilson(covered, simulation_reps),
                    "bootstrap_coverage": bootstrap_covered / simulation_reps,
                    "bootstrap_coverage_mc_wilson95": _wilson(bootstrap_covered, simulation_reps),
                    "ci_excludes_zero_rate": excludes_zero / simulation_reps,
                    "ci_excludes_zero_mc_wilson95": _wilson(excludes_zero, simulation_reps),
                    "family_size": family_size,
                    "family_dependence": family_dependence,
                    "familywise_null_exclusion_rate": (familywise_any_exclusion / simulation_reps
                                                        if effect == 0 else None),
                    "familywise_null_exclusion_mc_wilson95": (_wilson(familywise_any_exclusion, simulation_reps)
                                                                if effect == 0 else None),
                    "shared_target_familywise_null_exclusion_rate": (
                        shared_family_any_exclusion / simulation_reps
                        if effect == 0 and family_dependence == "shared_target" and family_size > 1 else None),
                    "shared_target_familywise_null_exclusion_mc_wilson95": (
                        _wilson(shared_family_any_exclusion, simulation_reps)
                        if effect == 0 and family_dependence == "shared_target" and family_size > 1 else None),
                    "all_null_comparisons_exclude_zero_rate": (familywise_all_exclusion / simulation_reps
                                                               if effect == 0 else None),
                    "all_null_comparisons_exclude_zero_mc_wilson95": (_wilson(familywise_all_exclusion, simulation_reps)
                                                                       if effect == 0 else None),
                    "bootstrap_ci_excludes_zero_rate": bootstrap_excludes_zero / simulation_reps,
                    "bootstrap_ci_excludes_zero_mc_wilson95": _wilson(bootstrap_excludes_zero, simulation_reps),
                    "protocol_pass_rate": passes_protocol / simulation_reps,
                    "protocol_pass_mc_wilson95": _wilson(passes_protocol, simulation_reps),
                    "bootstrap_protocol_pass_rate": bootstrap_passes / simulation_reps,
                    "bootstrap_protocol_pass_mc_wilson95": _wilson(bootstrap_passes, simulation_reps),
                    "mean_estimated_effect": float(np.mean(estimates)),
                    "effect_sd": float(np.std(estimates, ddof=1)) if simulation_reps > 1 else 0.0,
                    "mean_ci_width": float(np.mean(widths)),
                    "variance_component_calibration": component_summary,
                })
    return {
        "method": "primary crossed variance-components Satterthwaite-t interval; crossed percentile bootstrap retained as sensitivity comparison",
        "data_generating_process": "2 fixed tasks; shared Uniform(-0.04,0.04) seed and Uniform(-0.06,0.06) example probability shifts; independent Bernoulli arm draws; symmetric probability-scale treatment effect, with opposite task offsets when configured",
        "design": {"seeds": seeds, "examples_per_task_seed": examples, "draws_per_example": draws,
                   "simulation_replicates": simulation_reps, "bootstrap_replicates": bootstrap_reps,
                   "simulation_seed": simulation_seed, "effect_heterogeneity": effect_heterogeneity,
                   "task_effect_offset": task_effect_offset, "family_dependence": family_dependence,
                   "tested_effects": list(effects), "confidence_levels": list(confidences),
                   "mc_normal_modes": list(mc_modes)},
        "scenarios": scenarios,
        "limitations": ["synthetic Bernoulli outcomes only; task example counts may be unequal", "coverage Monte Carlo error is reported",
                        "does not establish validity under missingness, task-specific effect heterogeneity, other sample-size patterns, non-Bernoulli outcomes, or model misspecification",
                        "power is reported for CI excluding zero and current protocol PASS rule separately"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--examples-per-task", type=int, nargs=2, default=[128, 128])
    p.add_argument("--draws", type=int, default=16)
    p.add_argument("--simulation-reps", type=int, default=500)
    p.add_argument("--bootstrap-reps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--effect-heterogeneity", action="store_true",
                   help="let the treatment effect vary by shared training seed and task input")
    p.add_argument("--task-effect-offset", type=float, default=0.0,
                   help="apply opposite probability-scale treatment-effect offsets to the two fixed tasks")
    p.add_argument("--effects", type=float, nargs="+", default=[0.0, .05, .075, .10])
    p.add_argument("--confidence-levels", type=float, nargs="+", default=[.95, .975])
    p.add_argument("--family-size", type=int, default=1,
                   help="number of independent null comparisons calibrated per family")
    p.add_argument("--family-dependence", choices=("independent", "shared_target"), default="independent",
                   help="sensitivity model for the familywise error-rate comparison family")
    p.add_argument("--mc-mode", choices=("base", "normal", "both"), default="both")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    mc_modes = {"base": (False,), "normal": (True,), "both": (False, True)}[a.mc_mode]
    started = time.perf_counter()
    result = calibrate(a.seeds, a.examples_per_task, a.draws, a.simulation_reps,
                       a.bootstrap_reps, a.seed, a.effect_heterogeneity,
                       a.task_effect_offset, a.effects, a.confidence_levels, mc_modes,
                       a.family_size, a.family_dependence)
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                                capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root, check=True,
                                    capture_output=True, text=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    result["provenance"] = {
        "command": [sys.executable, "-m", "src.calibrate", *sys.argv[1:]],
        "git_commit_at_launch": commit,
        "git_worktree_dirty_at_launch": dirty,
        "source_sha256": {
            name: hashlib.sha256((root / "src" / name).read_bytes()).hexdigest()
            for name in ("analysis.py", "calibrate.py")
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "wall_seconds": time.perf_counter() - started,
    }
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
