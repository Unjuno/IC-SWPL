"""Paired seed/example bootstrap for independent single-draw observations."""
import numpy as np
import math
from statistics import NormalDist


def summarize(rows):
    grouped = {}
    for row in rows:
        key = (row["task"], row["id"])
        grouped.setdefault(key, []).append(int(row["success"]))
    by_task = {}
    for (task, _), vals in grouped.items():
        by_task.setdefault(task, []).append(np.mean(vals))
    if not by_task:
        raise ValueError("empty evaluation")
    task_acc = {task: float(np.mean(vals)) for task, vals in by_task.items()}
    return {"macro_accuracy": float(np.mean(list(task_acc.values()))), "task_accuracy": task_acc,
            "examples": len(grouped), "draws": len(rows)}


def repeat_deterministic_rows(rows, target_rows):
    """Pair a deterministic one-draw arm with every stochastic target draw.

    Repeating the same deterministic outcome does not create new observations;
    it only gives the paired bootstrap the target arm's rectangular draw axis.
    The resulting inference remains conditional on observed examples/seeds.
    """
    baseline = {}
    for row in rows:
        key = (row["task"], row["id"])
        if key in baseline:
            raise ValueError("deterministic baseline must have one row per example")
        if row.get("draw") != 0:
            raise ValueError("deterministic baseline draw index must be zero")
        baseline[key] = row
    targets = {}
    for row in target_rows:
        key = (row["task"], row["id"])
        targets.setdefault(key, []).append(row)
    if not baseline or set(baseline) != set(targets):
        raise ValueError("deterministic baseline and stochastic target examples differ")
    expanded = []
    for key, target in targets.items():
        target = sorted(target, key=lambda row: row.get("draw", -1))
        if [row.get("draw") for row in target] != list(range(len(target))):
            raise ValueError("stochastic target draws must be zero-based and contiguous")
        expanded.extend({**baseline[key], "draw": row["draw"]} for row in target)
    return expanded


def _collect(group, seeds):
    """Return task -> seed -> example -> draw-index -> outcome, validating a rectangle."""
    out = {}
    for seed in seeds:
        for row in group[seed]:
            task, example, draw = row["task"], row["id"], row["draw"]
            if not isinstance(draw, int) or draw < 0:
                raise ValueError("draw indices must be non-negative integers")
            cell = out.setdefault(task, {}).setdefault(seed, {}).setdefault(example, {})
            if draw in cell:
                raise ValueError("duplicate draw")
            value = row["success"]
            if value not in (0, 1, False, True):
                raise ValueError("success must be binary")
            cell[draw] = int(value)
    return out


def estimate_variance_components(target, baseline):
    """Method-of-moments variance decomposition of paired cell means by task.

    Separates seed, example, seed×example interaction, and within-cell MC
    variance under a balanced crossed random-effects model. Raw and nonnegative
    components are both returned because finite-sample estimates can be negative.
    """
    if sorted(target) != sorted(baseline) or not target:
        raise ValueError("unpaired seeds")
    seeds = sorted(target)
    x, y = _collect(target, seeds), _collect(baseline, seeds)
    return _variance_components_from_collected(x, y, seeds)


def _variance_components_from_collected(x, y, seeds):
    if x.keys() != y.keys() or not x:
        raise ValueError("unpaired tasks")
    result = {}
    for task in sorted(x):
        if set(x[task]) != set(seeds) or set(y[task]) != set(seeds):
            raise ValueError("missing paired seed/task")
        examples = sorted(x[task][seeds[0]])
        if not examples or any(set(x[task][s]) != set(examples) or
                               set(y[task][s]) != set(examples) for s in seeds):
            raise ValueError("missing paired example")

        def stack(group):
            values = []
            draw_ids = None
            for s in seeds:
                row = []
                for example in examples:
                    cell = group[task][s][example]
                    ids = tuple(sorted(cell))
                    if not ids or ids != tuple(range(len(ids))):
                        raise ValueError("draw indices must be zero-based and contiguous")
                    if draw_ids is None:
                        draw_ids = ids
                    elif ids != draw_ids:
                        raise ValueError("inconsistent draw count")
                    row.append([cell[i] for i in ids])
                values.append(row)
            return np.asarray(values, dtype=float)

        a, b = stack(x), stack(y)
        if a.shape != b.shape:
            raise ValueError("arms have different paired data shape")
        result[task] = _variance_components_from_arrays(a, b)
    return result


def _variance_components_from_arrays(a, b):
    s_count, n_count, r_count = a.shape
    if s_count < 2 or n_count < 2 or r_count < 2:
        return {"status": "UNCERTAIN", "reason": "need at least two seeds, examples, and draws"}
    paired_draws = a.astype(float) - b.astype(float)
    cell_mean = paired_draws.mean(axis=-1)
    grand = cell_mean.mean()
    seed_means = cell_mean.mean(axis=1)
    example_means = cell_mean.mean(axis=0)
    residual = cell_mean - seed_means[:, None] - example_means[None, :] + grand
    ms_seed = n_count * np.var(seed_means, ddof=1)
    ms_example = s_count * np.var(example_means, ddof=1)
    ms_interaction = np.square(residual).sum() / ((s_count - 1) * (n_count - 1))
    mc_cell_variance = float(np.var(paired_draws, axis=-1, ddof=1).mean() / r_count)
    raw = {
        "seed_variance": float((ms_seed - ms_interaction) / n_count),
        "example_variance": float((ms_example - ms_interaction) / s_count),
        "seed_example_variance": float(ms_interaction - mc_cell_variance),
        "mc_cell_mean_variance": mc_cell_variance,
    }
    nonnegative = {key: max(0.0, value) for key, value in raw.items()}
    mean_variance = {
        "seed": nonnegative["seed_variance"] / s_count,
        "example": nonnegative["example_variance"] / n_count,
        "seed_example": nonnegative["seed_example_variance"] / (s_count * n_count),
        "mc": nonnegative["mc_cell_mean_variance"] / (s_count * n_count),
    }
    return {"status": "ESTIMATED", "raw_variance_components": raw,
            "nonnegative_variance_components": nonnegative,
            "grand_mean_variance_components": mean_variance,
            "grand_mean_standard_uncertainty": float(np.sqrt(sum(mean_variance.values()))),
            "seeds": s_count, "examples": n_count, "draws_per_cell": r_count,
            "model": "balanced crossed random-effects method of moments; interaction corrected by within-cell MC variance"}


def _student_t_cdf(value, degrees_freedom):
    if value == 0:
        return .5
    sign = 1 if value > 0 else -1
    x = abs(value)
    if degrees_freedom > 1e5:
        return NormalDist().cdf(value)
    log_norm = (math.lgamma((degrees_freedom + 1) / 2)
                - math.lgamma(degrees_freedom / 2)
                - .5 * math.log(degrees_freedom * math.pi))
    intervals = 512
    step = x / intervals
    grid = np.arange(intervals + 1) * step
    values = np.exp(log_norm - ((degrees_freedom + 1) / 2) * np.log1p(grid*grid/degrees_freedom))
    total = values[0] + values[-1] + 4 * values[1:-1:2].sum() + 2 * values[2:-1:2].sum()
    area = step * total / 3
    return .5 + sign * area


def _student_t_quantile(probability, degrees_freedom):
    if probability <= .5 or probability >= 1 or degrees_freedom <= 0:
        raise ValueError("invalid Student-t quantile parameters")
    if degrees_freedom > 1e5:
        return NormalDist().inv_cdf(probability)
    low, high = 0.0, 100.0
    for _ in range(48):
        mid = (low + high) / 2
        if _student_t_cdf(mid, degrees_freedom) < probability:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def paired_bootstrap(a, b, repeats=2000, seed=741, confidence=.95, mc_normal_approx=False):
    """Crossed bootstrap over paired training seeds/examples and independent MC draws.

    Draw indices identify replicate positions, not common random numbers. The
    seed/example bootstrap is crossed. Optional conditional arm-specific MC
    variance is added with a normal approximation. Every task/seed/example cell
    must be complete and rectangular, and both arms must use equal draw counts.
    """
    if sorted(a) != sorted(b) or not a or repeats < 100:
        raise ValueError("unpaired seeds or insufficient bootstrap replicates")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    seeds = sorted(a)
    x, y = _collect(a, seeds), _collect(b, seeds)
    if x.keys() != y.keys() or not x:
        raise ValueError("unpaired tasks")

    arrays = []
    components = {}
    observed_by_seed = np.zeros(len(seeds), dtype=float)
    for task in sorted(x):
        if set(x[task]) != set(seeds) or set(y[task]) != set(seeds):
            raise ValueError("missing paired seed/task")
        examples = sorted(x[task][seeds[0]])
        if not examples or any(set(x[task][s]) != set(examples) or
                               set(y[task][s]) != set(examples) for s in seeds):
            raise ValueError("missing paired example")

        def stack(group):
            draw_ids = None
            values = []
            for s in seeds:
                row_values = []
                for example in examples:
                    cell = group[task][s][example]
                    ids = tuple(sorted(cell))
                    if not ids or ids != tuple(range(len(ids))):
                        raise ValueError("draw indices must form a zero-based contiguous range")
                    if draw_ids is None:
                        draw_ids = ids
                    elif ids != draw_ids:
                        raise ValueError("inconsistent draw count or indices")
                    row_values.append([cell[i] for i in ids])
                values.append(row_values)
            return np.asarray(values, dtype=np.int64)

        aa, bb = stack(x), stack(y)
        if aa.shape != bb.shape:
            raise ValueError("arms have different examples or draw counts")
        components[task] = _variance_components_from_arrays(aa, bb)
        draws_per_cell = aa.shape[-1]
        observed_by_seed += (aa.mean(axis=(1, 2)) - bb.mean(axis=(1, 2))) / len(x)
        # Store binary success counts; the MC component is handled by a normal
        # approximation to the aggregate of within-cell sample means below.
        arrays.append((aa.sum(axis=-1), bb.sum(axis=-1), draws_per_cell))

    return _bootstrap_core(arrays, len(seeds), repeats, seed, confidence, mc_normal_approx, seeds, components)


def paired_bootstrap_arrays(a, b, repeats=2000, seed=741, confidence=.95, mc_normal_approx=False):
    """Binary array interface; ndarray or per-task arrays shaped seed/example/draw."""
    if repeats < 100 or not 0 < confidence < 1:
        raise ValueError("invalid bootstrap replicates or confidence")
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        if not isinstance(a, (list, tuple)) or not isinstance(b, (list, tuple)) or not a or len(a) != len(b):
            raise ValueError("arms must contain matching non-empty task arrays")
        task_pairs = [(np.asarray(x), np.asarray(y)) for x, y in zip(a, b)]
    else:
        aa, bb = np.asarray(a), np.asarray(b)
        if aa.ndim != 4 or aa.shape != bb.shape:
            raise ValueError("arrays must have matching seed/task/example/draw shape")
        task_pairs = [(aa[:, task], bb[:, task]) for task in range(aa.shape[1])]
    seed_count = task_pairs[0][0].shape[0] if task_pairs[0][0].ndim == 3 else 0
    arrays = []
    components = {}
    for task, (aa, bb) in enumerate(task_pairs):
        if (aa.ndim != 3 or aa.shape != bb.shape or min(aa.shape) < 1
                or aa.shape[0] != seed_count or aa.shape[-1] != task_pairs[0][0].shape[-1]):
            raise ValueError("task arrays must match seed/draw dimensions and have non-empty examples")
        if not np.isin(aa, (0, 1)).all() or not np.isin(bb, (0, 1)).all():
            raise ValueError("success arrays must be binary")
        components[str(task)] = _variance_components_from_arrays(aa, bb)
        arrays.append((aa.sum(axis=-1), bb.sum(axis=-1), aa.shape[-1]))
    return _bootstrap_core(arrays, seed_count, repeats, seed, confidence, mc_normal_approx,
                           variance_components=components)


def _bootstrap_core(arrays, seed_count, repeats, seed, confidence, mc_normal_approx,
                    seed_labels=None, variance_components=None):
    """Shared vectorized crossed-bootstrap kernel over validated task arrays.

    Resampling crossed seed/example cell means carries their observed MC noise.
    Optional normal MC variance is a sensitivity mode, not added by default, to
    avoid double counting within-cell noise in this crossed resampling design.
    """
    observed_by_seed = np.zeros(seed_count, dtype=float)
    for aa_count, bb_count, draw_count in arrays:
        observed_by_seed += ((aa_count.mean(axis=1) - bb_count.mean(axis=1)) /
                             (draw_count * len(arrays)))

    rng = np.random.default_rng(seed)
    sims = np.empty(repeats, dtype=float)
    batch_size = min(64, repeats)
    for start in range(0, repeats, batch_size):
        stop = min(start + batch_size, repeats)
        batch = stop - start
        ss = rng.integers(seed_count, size=(batch, seed_count))
        task_effects = np.zeros(batch, dtype=float)
        for aa_count, bb_count, draw_count in arrays:
            ii = rng.integers(aa_count.shape[1], size=(batch, aa_count.shape[1]))
            pa = aa_count[ss[:, :, None], ii[:, None, :]] / draw_count
            pb = bb_count[ss[:, :, None], ii[:, None, :]] / draw_count
            base = (pa - pb).mean(axis=(1, 2))
            cells = seed_count * aa_count.shape[1]
            if mc_normal_approx:
                mc_variance = (pa * (1 - pa) + pb * (1 - pb)).sum(axis=(1, 2)) / (draw_count * cells**2)
                base = rng.normal(base, np.sqrt(mc_variance))
            task_effects += base / len(arrays)
        sims[start:stop] = task_effects
    lo, hi = np.quantile(sims, [(1-confidence)/2, (1+confidence)/2])
    labels = range(seed_count) if seed_labels is None else seed_labels
    bootstrap_ci = [float(lo), float(hi)]
    component_summary = None
    inference_ci = bootstrap_ci
    interval_method = "crossed percentile bootstrap"
    if variance_components and all(v.get("status") == "ESTIMATED" for v in variance_components.values()):
        task_count = len(variance_components)
        seed_sampling_noise = 0.0
        mean_variance = {"seed": 0.0, "example": 0.0, "seed_example": 0.0, "mc": 0.0}
        df_terms = []
        for item in variance_components.values():
            values = item["nonnegative_variance_components"]
            n_count, r_count = item["examples"], item["draws_per_cell"]
            scale = task_count**2
            interaction = values["seed_example_variance"]
            mc = values["mc_cell_mean_variance"]
            input_term = values["example_variance"] / (scale * n_count)
            # The same task examples are shared across training seeds, so their
            # main effect does not contribute to the variance of seed means.
            seed_sampling_noise += (interaction + mc) / (scale * n_count)
            interaction_term = interaction / (scale * seed_count * n_count)
            mc_term = mc / (scale * seed_count * n_count)
            mean_variance["example"] += input_term
            mean_variance["seed_example"] += interaction_term
            mean_variance["mc"] += mc_term
            df_terms.extend(((input_term, n_count - 1),
                             (interaction_term, (seed_count - 1) * (n_count - 1)),
                             (mc_term, seed_count * n_count * max(1, r_count - 1))))
        seed_variance_of_seed_means = float(np.var(observed_by_seed, ddof=1))
        seed_population_variance = max(0.0, seed_variance_of_seed_means - seed_sampling_noise)
        seed_term = seed_population_variance / seed_count
        mean_variance["seed"] = seed_term
        df_terms.append((seed_term, seed_count - 1))
        total_variance = sum(mean_variance.values())
        denominator = sum((component**2) / df for component, df in df_terms if component > 0 and df > 0)
        degrees_freedom = total_variance**2 / denominator if denominator > 0 else float("inf")
        critical = NormalDist().inv_cdf((1 + confidence) / 2) if not np.isfinite(degrees_freedom) else _student_t_quantile((1 + confidence) / 2, degrees_freedom)
        half_width = critical * np.sqrt(total_variance)
        inference_ci = [float(observed_by_seed.mean() - half_width),
                        float(observed_by_seed.mean() + half_width)]
        interval_method = "crossed variance-components Satterthwaite-t"
        component_summary = {"grand_mean_variance_components": mean_variance,
                             "grand_mean_standard_uncertainty": float(np.sqrt(total_variance)),
                             "degrees_freedom": float(degrees_freedom),
                             "critical_value": float(critical),
                             "seed_variance_of_seed_means": seed_variance_of_seed_means,
                             "seed_sampling_noise_removed": seed_sampling_noise}
    return {"effect": float(observed_by_seed.mean()), "ci": inference_ci,
            "bootstrap_ci": bootstrap_ci, "interval_method": interval_method,
            "combined_variance_components": component_summary,
            "confidence": confidence, "seed_effects": dict(zip(map(str, labels), map(float, observed_by_seed))),
            "variance_components_by_task": variance_components,
            "seeds": seed_count, "bootstrap_reps": repeats}


def decision(report, threshold=.05, required_seeds=2):
    """Classify an effect only when the prespecified seed floor is met."""
    if type(required_seeds) is not int or required_seeds < 2:
        raise ValueError("required_seeds must be an integer >= 2")
    effect, (lo, hi) = report["effect"], report["ci"]
    if report["seeds"] < required_seeds:
        return "UNCERTAIN"
    if effect >= threshold and lo > 0:
        return "PASS"
    if hi < threshold:
        return "FAIL"
    return "UNCERTAIN"
