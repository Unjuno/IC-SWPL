import pytest
from src.guardrails import confirmation_budget, Deadline
from src.planning import PRIMARY
from src.data import digest, write_json


def timing_source(tmp_path, config):
    common_keys=("alpha","copula_dim","initial_support_fraction","chunk","recompute",
                 "max_tokens","max_new_tokens","draws","compute_nll","eval_shards",
                 "eval_shards_per_process")
    report={"schema":3,"scope":"development timing only; reads run artifacts, not model/data/test files",
        "review":{"required":True,"add_runtime_and_storage_margin":True,
                  "not_an_approval_or_provider_quote":True},
        "sources":{"training":[{"run_dir":"train-fixture"}],"evaluation":[{"run_dir":"eval-fixture"}]},
        "minimum_evaluation_generation_requests_per_source":100,
        "measurements":{"training_update_samples_min_per_source":100,
            "training_update_sample_max_seconds":.9,"evaluation_request_p95_max_seconds":.08,
            "evaluation_loop_mean_max_seconds":.09,"training_job_overhead_max_seconds":1.8,
            "evaluation_process_overhead_max_seconds":1.7},
        "budget_candidates_without_safety_margin":{"train_step_seconds":.9,
            "eval_draw_seconds":.09,"job_overhead_seconds":1.8},
        "model_config_identity":{"model_id":config["model"]["id"],
            "model_revision":config["model"]["revision"],"tokenizer_id":config["tokenizer"]["id"],
            "tokenizer_revision":config["tokenizer"]["revision"],
            **{key:config.get(key) for key in ("dtype","attention_backend","layer","shape","alpha",
                "copula_dim","initial_support_fraction","chunk","recompute")}},
        "timing_config_identities":{
            "training":{key:config.get(key) for key in common_keys+(
                "grad_accum","optimizer_backend","lr","weight_decay","grad_clip")},
            "evaluation":{key:config.get(key) for key in common_keys}}}
    report["report_sha256_scope"]="canonical report JSON before adding report_sha256"
    report["report_sha256"]=digest(report)
    path=tmp_path/"timing_report.json"
    write_json(path,report)
    return {"path":str(path),"report_sha256":report["report_sha256"]}


def configuration(tmp_path):
    config={"stage":"confirm","model":{"id":"fixture-model","revision":"a"*40},
            "tokenizer":{"id":"fixture-tokenizer","revision":"b"*40},
            "dtype":"bfloat16","attention_backend":"sdpa","layer":14,"shape":[1024,3072],
            "alpha":.05,"copula_dim":4,"initial_support_fraction":.25,"chunk":65536,
            "recompute":True,"max_tokens":512,"max_new_tokens":32,"compute_nll":False,
            "optimizer_backend":"default","lr":.0001,"weight_decay":0,"grad_clip":1,
            "grad_accum":4,"arms":PRIMARY,"seeds":list(range(20)),"steps":10,"draws":2,
            "eval_shards":4,
            "eval_shards_per_process": 1, "max_job_seconds": 100,
            "confirmation_budget":{"timing_source":None,"runtime_margin_fraction":.1,
                "runtime_margin_rationale":"fixture-only margin",
                "test_examples": 100, "test_examples_by_task":{"gsm8k":60,"arc":40},
                "train_step_seconds": 1, "eval_draw_seconds": .1,
                "job_overhead_seconds": 2, "max_hours": 10, "hourly_usd": 1, "max_usd": 10}}
    config["confirmation_budget"]["timing_source"]=timing_source(tmp_path,config)
    return config


def test_confirmation_budget_accepts_only_estimate(tmp_path):
    c = configuration(tmp_path)
    report = confirmation_budget(c)
    assert report["status"] == "PASS_ESTIMATE_ONLY"
    assert report["job_count"] == 340
    assert report["longest_train_job_seconds_est"] == 12
    assert report["longest_eval_job_seconds_est"] == 7
    assert report["serial_hours_including_overhead"] == pytest.approx(2080 / 3600)
    assert report["estimated_compute_usd"] == report["serial_hours_including_overhead"]
    assert report["timing_source"]["report_sha256"]
    assert report["runtime_margin_fraction"]==.1


def test_confirmation_budget_blocks_unreviewed_or_oversized(tmp_path):
    c = configuration(tmp_path)
    c["confirmation_budget"] = None
    with pytest.raises(ValueError):
        confirmation_budget(c)
    for field, value in [("max_hours", .01), ("train_step_seconds", 100), ("max_usd", .01),
                         ("runtime_margin_fraction",0), ("runtime_margin_rationale",""),
                         ("timing_source", ""), ("timing_source", None), ("test_examples", 0), ("eval_draw_seconds", 0)]:
        c = configuration(tmp_path)
        c["confirmation_budget"][field] = value
        with pytest.raises(ValueError):
            confirmation_budget(c)
    for counts in (None, {"gsm8k": 99, "arc": 2}, {"gsm8k": 100, "arc": 0}):
        c=configuration(tmp_path)
        c["confirmation_budget"]["test_examples_by_task"]=counts
        with pytest.raises(ValueError,match="counts by task"):
            confirmation_budget(c)


def test_confirmation_budget_uses_batched_process_count_and_longest_batch(tmp_path):
    c=configuration(tmp_path)
    c["eval_shards_per_process"]=2
    c["confirmation_budget"]["timing_source"]=timing_source(tmp_path,c)
    report=confirmation_budget(c)
    assert report["job_count"]==180
    assert report["longest_eval_job_seconds_est"]==12
    assert report["serial_hours_including_overhead"]==pytest.approx(1760/3600)

    c["confirmation_budget"]["job_overhead_seconds"]=2
    c["confirmation_budget"]["max_hours"]=10
    c["max_job_seconds"]=11
    with pytest.raises(ValueError,match="individual job"):
        confirmation_budget(c)


def test_confirmation_budget_rejects_tampered_report_config_mismatch_and_missing_margin(tmp_path):
    c=configuration(tmp_path)
    report_path=tmp_path/"timing_report.json"
    import json
    report=json.loads(report_path.read_text(encoding="utf-8"))
    report["budget_candidates_without_safety_margin"]["train_step_seconds"]=.8
    write_json(report_path,report)
    with pytest.raises(ValueError,match="SHA-256 mismatch"):
        confirmation_budget(c)

    c=configuration(tmp_path)
    c["alpha"]=.1
    with pytest.raises(ValueError,match="identity differs"):
        confirmation_budget(c)

    c=configuration(tmp_path)
    report=json.loads(report_path.read_text(encoding="utf-8"))
    report["budget_candidates_without_safety_margin"]["train_step_seconds"]=1
    report["measurements"]["training_update_sample_max_seconds"]=1
    report.pop("report_sha256",None)
    report["report_sha256"]=digest(report)
    write_json(report_path,report)
    c["confirmation_budget"]["timing_source"]={"path":str(report_path),"report_sha256":report["report_sha256"]}
    c["confirmation_budget"]["train_step_seconds"]=1
    with pytest.raises(ValueError,match="runtime margin"):
        confirmation_budget(c)


def test_confirmation_budget_keeps_relative_timing_path_portable(tmp_path,monkeypatch):
    import src.guardrails as guardrails
    monkeypatch.setattr(guardrails,"QWEN_ROOT",tmp_path)
    c=configuration(tmp_path)
    source=c["confirmation_budget"]["timing_source"]
    c["confirmation_budget"]["timing_source"]={"path":"timing_report.json",
        "report_sha256":source["report_sha256"]}
    report=confirmation_budget(c)
    assert report["timing_source"]["path"]=="timing_report.json"


def test_confirmation_budget_accepts_per_draw_timing_from_lower_draw_dev_run(tmp_path):
    c=configuration(tmp_path)
    c["draws"]=16
    c["eval_shards"]=32
    report=confirmation_budget(c)
    assert report["status"]=="PASS_ESTIMATE_ONLY"


def test_deadline_is_cooperative():
    now = [100.]
    d = Deadline(5, clock=lambda: now[0])
    d.check()
    now[0] = 105.
    with pytest.raises(TimeoutError):
        d.check()
    Deadline(None, clock=lambda: now[0]).check()


def test_measured_eval_precision_and_cpu_environment_must_match_the_plan(tmp_path):
    from pathlib import Path
    from src.data import read_json

    c = configuration(tmp_path)
    b = c["confirmation_budget"]
    path = Path(b["timing_source"]["path"])
    old = read_json(path)
    cpu = {"device": "cpu", "torch_num_threads": 4, "torch_parallel_info_sha256": "f"*64}

    def assign(dtype, environment):
        report = {k: v for k, v in old.items() if k != "report_sha256"}
        report["environments"] = {"evaluation": environment}
        report["timing_config_identities"]["evaluation"]["evaluation_dtype"] = dtype
        sha = digest(report)
        write_json(path, {**report, "report_sha256": sha})
        b["timing_source"]["report_sha256"] = sha

    assign("bfloat16", cpu)
    with pytest.raises(ValueError, match="CPU"):
        confirmation_budget(c)
    b.update(evaluation_device="cpu", evaluation_environment_sha256=digest(cpu))
    assert confirmation_budget(c)["status"] == "PASS_ESTIMATE_ONLY"
    assign("float32", cpu)
    with pytest.raises(ValueError, match="evaluation settings"):
        confirmation_budget(c)
    for environment in ({**cpu, "torch_num_threads": 16}, {"device": "cuda:0"}):
        assign("bfloat16", environment)
        with pytest.raises(ValueError, match="CPU"):
            confirmation_budget(c)
