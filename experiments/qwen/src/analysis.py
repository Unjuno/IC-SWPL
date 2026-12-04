"""Paired seed/example bootstrap for independent single-draw observations."""
import numpy as np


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
    return {"effect": float(observed_by_seed.mean()), "ci": [float(lo), float(hi)],
            "confidence": confidence, "seed_effects": dict(zip(map(str, labels), map(float, observed_by_seed))),
            "variance_components_by_task": variance_components,
            "seeds": seed_count, "bootstrap_reps": repeats}


def decision(report, threshold=.05, required_seeds=20):
    effect, (lo, hi) = report["effect"], report["ci"]
    if report["seeds"] < required_seeds:
        return "UNCERTAIN"
    if effect >= threshold and lo > 0:
        return "PASS"
    if hi < threshold:
        return "FAIL"
    return "UNCERTAIN"
