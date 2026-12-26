"""CPU-only sensitivity of the actual two small development designs to simulated binary scores."""
import argparse
import json
from pathlib import Path
import platform
from statistics import NormalDist
import time

import numpy as np

from src.analysis import paired_bootstrap_arrays
from src.calibrate import _wilson
from src.data import digest, read_json
from src.run import code_tree_file_sha, require_clean_checkout

Q = Path(__file__).resolve().parents[1]
PLAN = Q / "plans/r15-panel-calibration.json"
GRID = Q / "plans/r15-budget-calibration.json"


def regime_settings(cfg, label):
    """Only change the prespecified spread of the shared and target-only seed offsets."""
    offsets = cfg.get("offset_overrides", {})
    if set(offsets) - set(cfg["task_probabilities"]):
        raise ValueError("unknown sensitivity regime")
    changes = offsets.get(label, {})
    if set(changes) - {"shared_seed_offset", "target_seed_offset"}:
        raise ValueError("only seed spread may vary across regimes")
    settings = {**cfg, **changes}
    p = cfg["task_probabilities"][label]
    shared, extra = settings["shared_seed_offset"], settings["target_seed_offset"]
    bounds = [0, *cfg["target_effects"]]
    if (min(shared, extra) < 0 or min(p) + min(bounds) - shared - extra <= 0
            or max(p) + max(bounds) + shared + extra >= 1):
        raise ValueError("invalid conditional success probabilities")
    return settings


def validate_grid(designs):
    for row in designs:
        s, n, d = (row[k] for k in ("training_seeds", "inputs_per_task", "draws"))
        if (any(type(x) is not int or x < 2 for x in (s, n, d))
                or row["requests"] != 2*n*s*(2 + 2*d) or row["id"] != f"s{s}_n{n}_d{d}"):
            raise ValueError("grid row has incompatible counts or id")
    if not designs or len(set(v["id"] for v in designs)) != len(designs):
        raise ValueError("require distinct designs")


def simulated_cells(rng, cfg, design, probabilities, effect):
    """Return matched binary arrays, and true effects conditional on sampled seed offsets."""
    seeds, examples, draws = (design[k] for k in ("training_seeds", "inputs_per_task", "draws"))
    var = cfg["latent_variance"]
    if min(seeds, examples, draws) <= 0 or not np.isclose(sum(var.values()), 1.) or len(probabilities) != 2:
        raise ValueError("invalid paired design or variance components")
    shape = (seeds, 2, examples, draws)
    frozen_latent = rng.standard_normal((1, 2, examples, 1))
    common = (np.sqrt(var["example"])*frozen_latent +
              np.sqrt(var["trained_example"])*rng.standard_normal((seeds, 2, examples, 1)))
    shared = cfg["shared_seed_offset"]*rng.choice([-1., 1.], size=(seeds, 1))
    extra = cfg["target_seed_offset"]*rng.choice([-1., 1.], size=(seeds, 1))
    p = np.asarray(probabilities)[None, :]
    normal = NormalDist()

    def cutoff(values):
        return np.array([[normal.inv_cdf(float(value)) for value in row] for row in values])[:, :, None, None]

    frozen = np.broadcast_to(frozen_latent < cutoff(p), shape)
    mean_cut = cutoff(p + shared)
    expected_weight = np.broadcast_to(
        common/np.sqrt(var["example"] + var["trained_example"]) < mean_cut, shape)

    def stochastic(threshold):
        return common + np.sqrt(var["independent_request"])*rng.standard_normal(shape) < threshold

    target = stochastic(cutoff(p + shared + extra + effect))
    independent = stochastic(mean_cut)
    truth = effect + float(extra.mean())
    return target, {"H-F1": frozen, "H-F2": independent, "H-F3": expected_weight}, {
        "H-F1": truth + float(shared.mean()), "H-F2": truth, "H-F3": truth}


def rate(count, n):
    return {"count": int(count), "denominator": int(n), "fraction": count/n if n else None,
            "wilson_95": _wilson(count, n) if n else None}


def simulate(cfg, design, probabilities, effect, rng):
    arms = cfg["confidence"]
    n = cfg["simulation_reps"]
    observed = {h: [] for h in arms}
    any_exclusion = 0
    for _ in range(n):
        target, controls, conditional = simulated_cells(rng, cfg, design, probabilities, effect)
        secondary = []
        for h, confidence in arms.items():
            control = controls[h]
            result = paired_bootstrap_arrays(target, control, repeats=cfg["bootstrap_reps"],
                                             seed=cfg["bootstrap_seed"], confidence=confidence)
            if ("requests" in design and result["interval_method"] != "crossed variance-components Satterthwaite-t"):
                raise ValueError("resource grid requires seed, input and draw variance components")
            estimate = result["effect"]
            if abs(estimate - float(target.mean()-control.mean())) > 1e-12:
                raise ArithmeticError("paired estimate differs from direct score check")
            low, high = result["ci"]
            if not np.isfinite([low, high, estimate]).all() or high < low:
                raise ArithmeticError("invalid interval")
            available = high > low
            excludes = available and (low > 0 or high < 0)
            if h in ("H-F2", "H-F3"):
                secondary.append(excludes)
            observed[h].append((estimate, high-low, available, low <= effect <= high,
                                low <= conditional[h] <= high, excludes, available and low > 0,
                                available and low > 0 and estimate >= cfg["positive_threshold"]))
        any_exclusion += int(any(secondary))
    outputs = {}
    for h, rows in observed.items():
        estimates, widths, usable, raw, given_seed, rejected, positive, passed = np.asarray(rows).T
        valid = int(usable.sum())
        covers = int((usable*raw).sum())
        outputs[h] = {
            "confidence": arms[h], "mean_effect": float(estimates.mean()),
            "mean_raw_width": float(widths.mean()), "unavailable": rate(n-valid, n),
            "raw_coverage": rate(int(raw.sum()), n),
            "usable_and_covers_population": rate(covers, n),
            "covers_population_given_usable": rate(covers, valid),
            "usable_and_covers_given_seed_effect": rate(int((usable*given_seed).sum()), n),
            "usable_excludes_zero": rate(int(rejected.sum()), n),
            "usable_above_zero": rate(int(positive.sum()), n),
            "usable_above_zero_and_reaches_threshold": rate(int(passed.sum()), n)}
    return {"comparisons": outputs, "shared_secondary_family_null_exclusion": (
        rate(any_exclusion, n) if effect == 0 else None)}


def execute(out, *, budget_grid=False):
    commit = require_clean_checkout()
    cfg = read_json(GRID if budget_grid else PLAN)
    if budget_grid:
        validate_grid(cfg["scenarios"])
    regimes = {name: regime_settings(cfg, name) for name in cfg["task_probabilities"]}
    if out.exists():
        raise FileExistsError("preserve earlier calibration results")
    out.mkdir(parents=True)
    root_seed = np.random.SeedSequence(cfg["simulation_seed"])
    parameters = [(d, name, probs, e) for d in cfg["scenarios"]
                  for name, probs in cfg["task_probabilities"].items() for e in cfg["target_effects"]]
    provenance = {"scope": cfg["name"], "commit": commit, "plan_sha256": digest(cfg),
                  "python": platform.python_version(), "numpy": np.__version__,
                  "source": {path: code_tree_file_sha(Q / path) for path in (
                      "src/analysis.py", "src/calibrate.py", "tools/calibrate_panels.py")}}
    results = []
    start = time.perf_counter()
    for i, ((design, label, probabilities, effect), seed) in enumerate(zip(parameters, root_seed.spawn(len(parameters)), strict=True)):
        t0 = time.perf_counter()
        cells = simulate(regimes[label], design, probabilities, effect, np.random.default_rng(seed))
        row = {"design": design, "regime": label, "task_probabilities": probabilities,
               "population_gap": effect, "rng_spawn_key": list(seed.spawn_key), **cells,
               "elapsed_seconds": time.perf_counter()-t0}
        results.append(row)
        (out / f"scenario_{i:02d}.json").write_text(
            json.dumps({"provenance": provenance, "scenario": row}, indent=2, allow_nan=False)+"\n",
            encoding="utf-8", newline="\n")
        print(i+1, design["id"], label, effect, round(row["elapsed_seconds"], 2), flush=True)
    final = {**provenance, "elapsed_seconds": time.perf_counter()-start, "scenarios": results}
    (out / "simulation.json").write_text(json.dumps(final, indent=2, sort_keys=True, allow_nan=False)+"\n",
                                          encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget-grid", action="store_true", help="Use the separate synthetic resource grid")
    args = parser.parse_args()
    execute(args.out, budget_grid=args.budget_grid)
