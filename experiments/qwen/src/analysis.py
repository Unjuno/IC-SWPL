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


def paired_bootstrap(a, b, repeats=2000, seed=741, confidence=.95):
    """Inputs: dict[training_seed] -> per-draw eval rows. Crossed example/seed design."""
    if sorted(a) != sorted(b) or not a or repeats < 100:
        raise ValueError("unpaired seeds or insufficient bootstrap replicates")
    seeds = sorted(a)
    def collect(group):
        out = {}
        for s, rows in group.items():
            for r in rows:
                k = (r["task"], r["id"])
                draws = out.setdefault(k, {}).setdefault(s, {})
                if r["draw"] in draws:
                    raise ValueError("duplicate draw")
                draws[r["draw"]] = int(r["success"])
        return out
    x, y = collect(a), collect(b)
    if x.keys() != y.keys() or not x:
        raise ValueError("unpaired examples")
    tasks = sorted({k[0] for k in x})
    arrays = []
    for task in tasks:
        keys = sorted(k for k in x if k[0] == task)
        def stack(group):
            if any(set(group[k]) != set(seeds) for k in keys):
                raise ValueError("missing paired seed/example")
            return np.asarray([[list(v for _, v in sorted(group[k][s].items()))
                                for k in keys] for s in seeds], dtype=float)
        arrays.append((stack(x), stack(y)))
    observed = np.mean([aa.mean(axis=(1,2)) - bb.mean(axis=(1,2)) for aa,bb in arrays], axis=0)
    rng = np.random.default_rng(seed)
    sims = []
    for _ in range(repeats):
        ss = rng.integers(len(seeds), size=len(seeds))
        vals = []
        for aa, bb in arrays:
            ii = rng.integers(aa.shape[1], size=aa.shape[1])
            u, v = aa[ss[:, None], ii], bb[ss[:, None], ii]
            # MC draws are independent between arms in this harness.
            def mc(z):
                rr = rng.integers(z.shape[-1], size=z.shape)
                return np.take_along_axis(z, rr, axis=-1).mean()
            vals.append(mc(u) - mc(v))
        sims.append(np.mean(vals))
    lo, hi = np.quantile(sims, [(1-confidence)/2, (1+confidence)/2])
    return {"effect": float(observed.mean()), "ci": [float(lo),float(hi)],
            "confidence": confidence, "seed_effects": dict(zip(map(str,seeds), map(float,observed))),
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
