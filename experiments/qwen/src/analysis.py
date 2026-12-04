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
        draws_per_cell = aa.shape[-1]
        observed_by_seed += (aa.mean(axis=(1, 2)) - bb.mean(axis=(1, 2))) / len(x)
        # Store binary success counts; the MC component is handled by a normal
        # approximation to the aggregate of within-cell sample means below.
        arrays.append((aa.sum(axis=-1), bb.sum(axis=-1), draws_per_cell))

    return _bootstrap_core(arrays, len(seeds), repeats, seed, confidence, mc_normal_approx, seeds)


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
    for aa, bb in task_pairs:
        if (aa.ndim != 3 or aa.shape != bb.shape or min(aa.shape) < 1
                or aa.shape[0] != seed_count or aa.shape[-1] != task_pairs[0][0].shape[-1]):
            raise ValueError("task arrays must match seed/draw dimensions and have non-empty examples")
        if not np.isin(aa, (0, 1)).all() or not np.isin(bb, (0, 1)).all():
            raise ValueError("success arrays must be binary")
        arrays.append((aa.sum(axis=-1), bb.sum(axis=-1), aa.shape[-1]))
    return _bootstrap_core(arrays, seed_count, repeats, seed, confidence, mc_normal_approx)


def _bootstrap_core(arrays, seed_count, repeats, seed, confidence, mc_normal_approx, seed_labels=None):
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
