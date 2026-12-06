"""Offline workload accounting. No model, data, CUDA or provider calls."""
import argparse
import json
import math
from pathlib import Path

TRAIN = {"swpl_corr", "swpl_ind", "swpl_static", "det", "lora", "sft"}
STOCHASTIC = {"swpl_corr", "swpl_ind", "swpl_static", "swpl_corr_ind_eval"}
PRIMARY = ["frozen", "swpl_corr", "swpl_corr_ind_eval", "swpl_corr_mean_eval"]


def workload(cfg, arms=None, seeds=None, test_examples=None, train_step_seconds=None,
             eval_draw_seconds=None, hourly_usd=None, max_hours=None):
    if cfg["stage"] not in {"dev", "confirm"}:
        raise ValueError("use dev or confirm configuration, not smoke")
    compute_nll=cfg.get("compute_nll",False)
    if type(compute_nll) is not bool:
        raise ValueError("compute_nll must be boolean")
    arms = list(arms if arms is not None else [a for a in cfg["arms"] if a != "sft"])
    seeds = list(seeds if seeds is not None else cfg["seeds"])
    if (not arms or not seeds or len(set(arms)) != len(arms) or len(set(seeds)) != len(seeds)
            or not set(arms) <= set(cfg["arms"]) or not set(seeds) <= set(cfg["seeds"])):
        raise ValueError("invalid arm/seed selection")
    if cfg["stage"] == "confirm":
        if type(test_examples) is not int or test_examples <= 0:
            raise ValueError("supply official test-example count explicitly; no test read")
        n = test_examples
    else:
        n = 2 * cfg["dev_per_task"]
    for x in (train_step_seconds, eval_draw_seconds, hourly_usd, max_hours):
        if x is not None and (not math.isfinite(x) or x < 0):
            raise ValueError("invalid timing, price or budget")
    rows, cols = cfg["shape"]
    m = rows * cols
    k = len(seeds)
    shards = cfg.get("eval_shards", 1)
    if type(shards) is not int or not 1 <= shards <= n:
        raise ValueError("invalid eval shard count")
    shards_per_process=cfg.get("eval_shards_per_process",1)
    if type(shards_per_process) is not int or not 1<=shards_per_process<=shards:
        raise ValueError("invalid eval shard process batch size")
    counts = {}
    for arm in arms:
        updates = k * cfg["steps"] if arm in TRAIN else 0
        evaluations = k * n * (cfg["draws"] if arm in STOCHASTIC else 1)
        group_size=shards_per_process if arm!="sft" else 1
        counts[arm] = {"training_runs": k if arm in TRAIN else 0,
                       "optimizer_updates": updates, "training_micro_forwards": updates * cfg["grad_accum"],
                       "eval_runs": k * shards,
                       "eval_processes": k * math.ceil(shards/group_size),
                       "eval_requests": evaluations,
                       "generation_forward_calls_upper": evaluations * cfg["max_new_tokens"],
                       "nll_extra_forwards_upper": evaluations if compute_nll else 0}
    totals = {field: sum(v[field] for v in counts.values()) for field in next(iter(counts.values()))}
    missing = (totals["optimizer_updates"] and train_step_seconds is None) or (totals["eval_requests"] and eval_draw_seconds is None)
    hours = None if missing else (totals["optimizer_updates"] * (train_step_seconds or 0) + totals["eval_requests"] * (eval_draw_seconds or 0)) / 3600
    job_limit=cfg.get("max_job_seconds")
    if job_limit is not None and (type(job_limit) is not int or job_limit<=0):
        raise ValueError("max_job_seconds must be a positive integer")
    deadline_reservations={
        "max_job_seconds_each":job_limit,
        "training_job_reservation_seconds":None if job_limit is None else totals["training_runs"]*job_limit,
        "evaluation_process_reservation_seconds":None if job_limit is None else totals["eval_processes"]*job_limit,
    }
    chunk = min(m, cfg["chunk"])
    estimate = {"phase": cfg["stage"], "examples_per_arm_seed": n, "seeds": seeds,
                "arms": counts, "totals": totals, "estimated_serial_hours": hours,
                "cooperative_deadline_reservations":deadline_reservations,
                "eval_shards_per_arm_seed": shards,
                "eval_shards_per_process": shards_per_process,
                "max_eval_requests_per_shard": {a: math.ceil(n / shards) * (cfg["draws"] if a in STOCHASTIC else 1) for a in arms},
                "max_eval_requests_per_process": {a: min(shards_per_process if a!="sft" else 1,shards)
                    * math.ceil(n / shards) * (cfg["draws"] if a in STOCHASTIC else 1) for a in arms},
                "estimated_compute_usd": None if hours is None or hourly_usd is None else hours * hourly_usd,
                "time_budget_check": "NOT_SPECIFIED" if max_hours is None else "UNCERTAIN" if hours is None else "WITHIN_ESTIMATE" if hours <= max_hours else "OVER_ESTIMATE",
                "individual_tensor_bytes_not_peak": {"target_fp32": m * 4, "target_bf16": m * 2,
                    "chunk_features_fp32": chunk * 25 * 4, "chunk_hidden_fp32": chunk * 16 * 4,
                    "chunk_logits_fp32": chunk * (10 + cfg["copula_dim"]) * 4,
                    "full_coordinate_noise_fp32": m * 4},
                "notes": ["Counts are planned upper bounds for eval calls; early EOS or length failures reduce actual calls.",
                          f"Answer NLL extra forwards are {'included' if compute_nll else 'disabled'} by compute_nll={compute_nll}.",
                          "Times are user-supplied per optimizer update and per complete eval request, not measured here; the train-step rate should include per-update metrics fsync and checkpoint writes.",
                          "The workload formula has no separate model/data setup or final-artifact term; confirmation budgeting adds a user-supplied per-job overhead.",
                          "Cooperative deadline reservations multiply configured per-job limits; they are budget guardrails, not measured runtime, provider hard stops, or a single combined GPU/local cost.",
                          "Scalar rates do not account for arm-specific speed or billing policy; they are not a provider quote.",
                          "Tensor sizes are individual allocations, not additive peak VRAM or a fit guarantee.",
                          "No jobs are launched. A timing estimate is not a provider quote or authorization."]}
    return estimate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--arms", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--test-examples", type=int)
    p.add_argument("--train-step-seconds", type=float)
    p.add_argument("--eval-draw-seconds", type=float)
    p.add_argument("--hourly-usd", type=float)
    p.add_argument("--max-hours", type=float)
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    print(json.dumps(workload(cfg, a.arms, a.seeds, a.test_examples, a.train_step_seconds,
                              a.eval_draw_seconds, a.hourly_usd, a.max_hours), indent=2))


if __name__ == "__main__":
    main()
