"""Offline confirmation budget checks and cooperative per-job deadline."""
import math
import re
import time
from pathlib import Path
from .planning import workload, PRIMARY
from .data import digest, read_json


QWEN_ROOT = Path(__file__).resolve().parents[1]


def positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def verified_timing_report(source, cfg):
    if (not isinstance(source,dict) or set(source)!={"path","report_sha256"}
            or not isinstance(source.get("path"),str) or not source["path"].strip()
            or not isinstance(source.get("report_sha256"),str)
            or not re.fullmatch(r"[0-9a-f]{64}",source["report_sha256"])):
        raise ValueError("confirmation timing_source must identify a report path and SHA-256")
    path=Path(source["path"]).expanduser()
    if not path.is_absolute():
        path=QWEN_ROOT/path
    path=path.resolve()
    if not path.is_file():
        raise ValueError("confirmation timing report does not exist")
    report=read_json(path)
    recorded=report.get("report_sha256")
    canonical={key:value for key,value in report.items() if key!="report_sha256"}
    if recorded!=source["report_sha256"] or digest(canonical)!=recorded:
        raise ValueError("confirmation timing report SHA-256 mismatch")
    review=report.get("review")
    if (report.get("schema")!=3 or report.get("scope")!="development timing only; reads run artifacts, not model/data/test files"
            or not isinstance(review,dict) or review.get("required") is not True
            or review.get("add_runtime_and_storage_margin") is not True
            or review.get("not_an_approval_or_provider_quote") is not True):
        raise ValueError("confirmation timing report is not a reviewed development timing artifact")
    sources=report.get("sources")
    if (not isinstance(sources,dict) or not sources.get("training") or not sources.get("evaluation")
            or type(report.get("minimum_evaluation_generation_requests_per_source")) is not int
            or report["minimum_evaluation_generation_requests_per_source"]<100):
        raise ValueError("confirmation timing report lacks representative train/evaluation sources")
    measurements=report.get("measurements")
    candidates=report.get("budget_candidates_without_safety_margin")
    if (not isinstance(measurements,dict) or not isinstance(candidates,dict)
            or type(measurements.get("training_update_samples_min_per_source")) is not int
            or measurements["training_update_samples_min_per_source"]<100):
        raise ValueError("confirmation timing report has fewer than 100 train-update samples per source")
    train_candidate=positive(candidates.get("train_step_seconds"),"reported train-step candidate")
    eval_candidate=positive(candidates.get("eval_draw_seconds"),"reported eval-draw candidate")
    overhead_candidate=candidates.get("job_overhead_seconds")
    if (isinstance(overhead_candidate,bool) or not isinstance(overhead_candidate,(int,float))
            or not math.isfinite(overhead_candidate) or overhead_candidate<0):
        raise ValueError("reported job-overhead candidate must be finite and nonnegative")
    train_max=positive(measurements.get("training_update_sample_max_seconds"),
                       "reported maximum training update sample")
    eval_p95=positive(measurements.get("evaluation_request_p95_max_seconds"),
                      "reported maximum evaluation p95")
    eval_loop=positive(measurements.get("evaluation_loop_mean_max_seconds"),
                       "reported maximum evaluation loop mean")
    train_overhead=measurements.get("training_job_overhead_max_seconds")
    eval_overhead=measurements.get("evaluation_process_overhead_max_seconds")
    for value,name in ((train_overhead,"training job overhead"),(eval_overhead,"evaluation process overhead")):
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError(f"reported {name} must be finite and nonnegative")
    if (not math.isclose(train_candidate,train_max,rel_tol=1e-9,abs_tol=1e-12)
            or not math.isclose(eval_candidate,max(eval_p95,eval_loop),rel_tol=1e-9,abs_tol=1e-12)
            or not math.isclose(overhead_candidate,max(train_overhead,eval_overhead),
                                rel_tol=1e-9,abs_tol=1e-12)):
        raise ValueError("confirmation timing report budget candidates do not match its measurements")
    expected_identity={"model_id":cfg["model"]["id"],"model_revision":cfg["model"]["revision"],
        "tokenizer_id":cfg["tokenizer"]["id"],"tokenizer_revision":cfg["tokenizer"]["revision"],
        **{key:cfg.get(key) for key in ("dtype","attention_backend","layer","shape","alpha","copula_dim",
                                         "initial_support_fraction","chunk","recompute")}}
    if report.get("model_config_identity")!=expected_identity:
        raise ValueError("confirmation timing report model/config identity differs")
    evaluation = report.get("environments",{}).get("evaluation",{})
    b = cfg["confirmation_budget"]
    if b.get("evaluation_device","cuda") not in {"cpu","cuda"}:
        raise ValueError("unknown evaluation device")
    if evaluation.get("device")=="cpu" or b.get("evaluation_device")=="cpu":
        if (b.get("evaluation_device")!="cpu" or evaluation.get("device")!="cpu"
                or type(evaluation.get("torch_num_threads")) is not int or evaluation["torch_num_threads"] < 1
                or not re.fullmatch(r"[0-9a-f]{64}", evaluation.get("torch_parallel_info_sha256") or "")
                or b.get("evaluation_environment_sha256")!=digest(evaluation)):
            raise ValueError("CPU evaluation requires the exact measured host settings in the plan")
    from .confirmation_4b import is_4b, check_design
    if is_4b(cfg):
        training = report.get("environments",{}).get("training")
        if not training or digest(training) != check_design(cfg)["training_environment_sha256"]:
            raise ValueError("4B training timing does not match the declared GPU environment")
    ignored_identity_keys={"training":{"draws","eval_shards","eval_shards_per_process"},
                           "evaluation":{"draws","eval_shards"}}
    for kind in ("training","evaluation"):
        identity=report.get("timing_config_identities",{}).get(kind)
        expected = {**cfg, "evaluation_dtype": cfg["dtype"]} if kind=="evaluation" else cfg
        if (not isinstance(identity,dict)
                or any(expected.get(key)!=value for key,value in identity.items()
                       if key not in ignored_identity_keys[kind])):
            raise ValueError(f"confirmation timing report {kind} settings differ from confirmation config")
    return {"path":source["path"],"report_sha256":recorded,
            "budget_candidates_without_safety_margin":{"train_step_seconds":train_candidate,
                "eval_draw_seconds":eval_candidate,"job_overhead_seconds":float(overhead_candidate)}}


def confirmation_budget(cfg):
    if cfg["stage"] != "confirm":
        raise ValueError("confirmation budget requires confirm configuration")
    b = cfg.get("confirmation_budget")
    if not isinstance(b,dict):
        raise ValueError("confirmation requires reviewed timing source and budget; template is not runnable")
    timing=verified_timing_report(b.get("timing_source"),cfg)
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
    margin=positive(b.get("runtime_margin_fraction"),"runtime_margin_fraction")
    rationale=b.get("runtime_margin_rationale")
    if not isinstance(rationale,str) or not rationale.strip():
        raise ValueError("confirmation requires a documented runtime/storage margin rationale")
    candidates=timing["budget_candidates_without_safety_margin"]
    if (step<candidates["train_step_seconds"]*(1+margin)
            or draw<candidates["eval_draw_seconds"]*(1+margin)
            or overhead<candidates["job_overhead_seconds"]*(1+margin)):
        raise ValueError("confirmation timing values are below measured candidates plus the declared runtime margin")
    max_hours = positive(b.get("max_hours"), "max_hours")
    job_limit = positive(cfg.get("max_job_seconds"), "max_job_seconds")
    report = workload(cfg, arms=cfg["arms"], test_examples=b.get("test_examples"),
                      train_step_seconds=step, eval_draw_seconds=draw, max_hours=max_hours)
    totals = report["totals"]
    jobs = totals["training_runs"] + totals["eval_processes"]
    hours = report["estimated_serial_hours"] + jobs * overhead / 3600
    longest_train = cfg["steps"] * step + overhead if totals["training_runs"] else 0
    longest_eval = max(report["max_eval_requests_per_process"].values()) * draw + overhead
    from .confirmation_4b import check_design, is_4b
    gpu = check_design(cfg) if is_4b(cfg) else None
    if gpu:
        # The CPU evaluation is outside the Colab windows. Include the entire GPU
        # reservations in serial time, without counting their training time twice.
        hours += (gpu["max_gpu_seconds"] - totals["training_runs"]*longest_train) / 3600
    if hours > max_hours or max(longest_train, longest_eval) > job_limit:
        raise ValueError("estimated total or individual job exceeds approved time budget")
    hourly, max_usd = b.get("hourly_usd"), b.get("max_usd")
    if (hourly is None) != (max_usd is None):
        raise ValueError("provide both hourly_usd and max_usd or neither")
    cost = None
    if hourly is not None:
        cost = (gpu["max_gpu_seconds"]/3600 if gpu else hours) * positive(hourly, "hourly_usd")
        if cost > positive(max_usd, "max_usd"):
            raise ValueError("estimated total exceeds approved cost budget")
    return {"status": "PASS_ESTIMATE_ONLY", "timing_source": timing,
            **({"colab":gpu} if gpu else {}),
            "runtime_margin_fraction":margin,"runtime_margin_rationale":rationale,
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
    scope_deadline = getattr(args, "_scope_deadline_unix_seconds", None)
    if scope_deadline is not None and time.time() >= scope_deadline:
        raise TimeoutError("approved total runtime reached its shutdown reserve")
    deadline = getattr(args, "_deadline", None)
    if deadline is not None:
        deadline.check()
