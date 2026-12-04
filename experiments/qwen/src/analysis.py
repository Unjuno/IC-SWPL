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


def paired_bootstrap(a, b, repeats=2000, seed=741, confidence=.95):
    """Crossed bootstrap over paired training seeds/examples and independent MC draws.

    Draw indices identify replicate positions, not common random numbers. The two
    arms' MC draws are therefore resampled independently while retaining their
    respective draw counts. Every task/seed/example cell must be complete and
    rectangular, and both arms must evaluate the same examples with equal draws.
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
            return np.asarray(values, dtype=float)

        aa, bb = stack(x), stack(y)
        if aa.shape != bb.shape:
            raise ValueError("arms have different examples or draw counts")
        observed_by_seed += (aa.mean(axis=(1, 2)) - bb.mean(axis=(1, 2))) / len(x)
        arrays.append((aa, bb))

    rng = np.random.default_rng(seed)
    sims = np.empty(repeats, dtype=float)
    for rep in range(repeats):
        ss = rng.integers(len(seeds), size=len(seeds))
        task_effects = []
        for aa, bb in arrays:
            ii = rng.integers(aa.shape[1], size=aa.shape[1])
            u, v = aa[ss[:, None], ii], bb[ss[:, None], ii]
            # Distinct, independently sampled one-draw observations per arm.
            ur = rng.integers(u.shape[-1], size=u.shape)
            vr = rng.integers(v.shape[-1], size=v.shape)
            task_effects.append(np.take_along_axis(u, ur, axis=-1).mean() -
                                np.take_along_axis(v, vr, axis=-1).mean())
        sims[rep] = np.mean(task_effects)
    lo, hi = np.quantile(sims, [(1-confidence)/2, (1+confidence)/2])
    return {"effect": float(observed_by_seed.mean()), "ci": [float(lo), float(hi)],
            "confidence": confidence, "seed_effects": dict(zip(map(str, seeds), map(float, observed_by_seed))),
            "seeds": len(seeds), "bootstrap_reps": repeats}


def decision(report, threshold=.05, required_seeds=20):
    effect, (lo, hi) = report["effect"], report["ci"]
    if report["seeds"] < required_seeds:
        return "UNCERTAIN"
    if effect >= threshold and lo > 0:
        return "PASS"
    if hi < threshold:
        return "FAIL"
    return "UNCERTAIN"
