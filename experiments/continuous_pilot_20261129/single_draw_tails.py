"""Optional descriptive single-draw tail measurements, without any training.

Replay the FIRST already-defined IID evaluation draw (stream 60, repeat 0).
This makes the distinction from draw-averaged per-input loss quantiles explicit.
Results are supplementary, post-training diagnostics, never model selection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run_pilot import load_model, rng


def main(root):
    root = Path(root)
    frame = pd.read_csv(root/"all_results.csv")
    records = []
    replay_errors = []
    with threadpool_limits(limits=1):
        for (task, seed), group in frame.groupby(["task", "seed"], sort=False):
            folder = root/"results"/f"{task}_{int(seed)}"
            data = np.load(folder/"data.npz", allow_pickle=False)
            x, y = data["x_iid"], data["y_iid"]
            for row in group.itertuples():
                model, phi, checkpoint = load_model(folder/(row.model_id+".npz"))
                stochastic = model.mode in model.stochastic_modes
                generator = rng(task, int(seed), 60, 0)
                prediction = np.empty(len(x), dtype=np.float64)
                for lo in range(0, len(x), 128):
                    hi = min(len(x), lo+128)
                    eps = generator.normal(size=(hi-lo, model.spec.P))[:, None, :] if stochastic else None
                    prediction[lo:hi] = model.forward(phi, x[lo:hi], eps)[:, 0]
                loss = (prediction-y)**2
                saved = np.load(folder/(row.model_id+"_evaluation.npz"), allow_pickle=False)
                expected_mean = float(saved["iid_rep_means"][0])
                replay_error = float(abs(loss.mean()-expected_mean))
                replay_errors.append(replay_error)
                if replay_error > 1e-12:
                    raise AssertionError(f"First evaluation draw replay mismatch: {task}/{seed}/{row.model_id}: {replay_error}")
                records.append({
                    "task": task, "seed": int(seed), "model_id": row.model_id,
                    "mode": row.mode, "kappa": row.kappa, "init_scale": row.init_scale,
                    "n_inputs": len(x), "draws_per_input": 1,
                    "iid_single_draw_mse": float(loss.mean()),
                    "iid_single_draw_median_loss": float(np.median(loss)),
                    "iid_single_draw_p90_loss": float(np.quantile(loss, .90)),
                    "iid_single_draw_p95_loss": float(np.quantile(loss, .95)),
                    "iid_single_draw_p99_loss": float(np.quantile(loss, .99)),
                    "iid_single_draw_max_loss": float(loss.max()),
                    "first_draw_mean_replay_error": replay_error,
                    "note": "first evaluation draw replay; supplementary, not model selection",
                })
    out = pd.DataFrame(records)
    out.to_csv(root/"single_draw_tails.csv", index=False)
    verification = {"single_draw_tail_records": len(out), "new_training": False,
                    "compared_against": "saved iid_rep_means[0] from each evaluation checkpoint",
                    "absolute_tolerance": 1e-12,
                    "max_replay_error": max(replay_errors, default=0.0),
                    "passed": all(e <= 1e-12 for e in replay_errors)}
    (root/"single_draw_tail_verification.json").write_text(json.dumps(verification, indent=2))
    print(json.dumps(verification))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    main(args.root)
