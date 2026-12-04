"""Offline confirmation budget checks and cooperative per-job deadline."""
import math
import time
from .planning import workload, PRIMARY


def positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def confirmation_budget(cfg):
    if cfg["stage"] != "confirm":
        raise ValueError("confirmation budget requires confirm configuration")
    b = cfg.get("confirmation_budget")
    if not isinstance(b, dict) or not isinstance(b.get("timing_source"), str) or not b["timing_source"].strip():
        raise ValueError("confirmation requires reviewed timing source and budget; template is not runnable")
    task_counts=b.get("test_examples_by_task")
    if (not isinstance(task_counts,dict) or set(task_counts)!={"gsm8k","arc"}
            or any(type(value) is not int or value<=0 for value in task_counts.values())
            or sum(task_counts.values())!=b.get("test_examples")):
        raise ValueError("confirmation budget must fix positive official test counts by task")
    if not set(PRIMARY) <= set(cfg["arms"]) or cfg["draws"] < 2:
        raise ValueError("confirmation requires all primary arms and at least two draws")
    step = positive(b.get("train_step_seconds"), "train_step_seconds")
    draw = positive(b.get("eval_draw_seconds"), "eval_draw_seconds")
    overhead = positive(b.get("job_overhead_seconds"), "job_overhead_seconds")
    max_hours = positive(b.get("max_hours"), "max_hours")
    job_limit = positive(cfg.get("max_job_seconds"), "max_job_seconds")
    report = workload(cfg, arms=cfg["arms"], test_examples=b.get("test_examples"),
                      train_step_seconds=step, eval_draw_seconds=draw, max_hours=max_hours)
    totals = report["totals"]
    jobs = totals["training_runs"] + totals["eval_processes"]
    hours = report["estimated_serial_hours"] + jobs * overhead / 3600
    longest_train = cfg["steps"] * step + overhead if totals["training_runs"] else 0
    longest_eval = max(report["max_eval_requests_per_process"].values()) * draw + overhead
    if hours > max_hours or max(longest_train, longest_eval) > job_limit:
        raise ValueError("estimated total or individual job exceeds approved time budget")
    hourly, max_usd = b.get("hourly_usd"), b.get("max_usd")
    if (hourly is None) != (max_usd is None):
        raise ValueError("provide both hourly_usd and max_usd or neither")
    cost = None
    if hourly is not None:
        cost = hours * positive(hourly, "hourly_usd")
        if cost > positive(max_usd, "max_usd"):
            raise ValueError("estimated total exceeds approved cost budget")
    return {"status": "PASS_ESTIMATE_ONLY", "timing_source": b["timing_source"],
            "test_examples": b["test_examples"], "job_count": jobs,
            "serial_hours_including_overhead": hours, "estimated_compute_usd": cost,
            "longest_train_job_seconds_est": longest_train,
            "longest_eval_job_seconds_est": longest_eval,
            "max_job_seconds": job_limit,
            "note": "manual measurement/quote review still required; no provider admission or hard timeout"}


class Deadline:
    def __init__(self, seconds, clock=time.monotonic):
        self.clock = clock
        self.end = None if seconds is None else clock() + positive(seconds, "max_job_seconds")

    def check(self):
        if self.end is not None and self.clock() >= self.end:
            raise TimeoutError("cooperative job deadline exceeded; partial run is not complete")


def check_deadline(args):
    deadline = getattr(args, "_deadline", None)
    if deadline is not None:
        deadline.check()
