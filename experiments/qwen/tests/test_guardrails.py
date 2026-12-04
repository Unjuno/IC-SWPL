import pytest
from src.guardrails import confirmation_budget, Deadline
from src.planning import PRIMARY


def configuration():
    return {"stage": "confirm", "arms": PRIMARY, "seeds": list(range(20)), "steps": 10,
            "grad_accum": 4, "draws": 2, "max_new_tokens": 32, "shape": [1024, 3072],
            "chunk": 65536, "copula_dim": 4, "eval_shards": 4,
            "eval_shards_per_process": 1, "max_job_seconds": 100,
            "confirmation_budget": {"timing_source": "test-fixture (not real measurement)",
                "test_examples": 100, "test_examples_by_task":{"gsm8k":60,"arc":40},
                "train_step_seconds": 1, "eval_draw_seconds": .1,
                "job_overhead_seconds": 2, "max_hours": 10, "hourly_usd": 1, "max_usd": 10}}


def test_confirmation_budget_accepts_only_estimate():
    c = configuration()
    report = confirmation_budget(c)
    assert report["status"] == "PASS_ESTIMATE_ONLY"
    assert report["job_count"] == 340
    assert report["longest_train_job_seconds_est"] == 12
    assert report["longest_eval_job_seconds_est"] == 7
    assert report["serial_hours_including_overhead"] == pytest.approx(2080 / 3600)
    assert report["estimated_compute_usd"] == report["serial_hours_including_overhead"]


def test_confirmation_budget_blocks_unreviewed_or_oversized():
    c = configuration()
    c["confirmation_budget"] = None
    with pytest.raises(ValueError):
        confirmation_budget(c)
    for field, value in [("max_hours", .01), ("train_step_seconds", 100), ("max_usd", .01),
                         ("timing_source", ""), ("timing_source", None), ("test_examples", 0), ("eval_draw_seconds", 0)]:
        c = configuration()
        c["confirmation_budget"][field] = value
        with pytest.raises(ValueError):
            confirmation_budget(c)
    for counts in (None, {"gsm8k": 99, "arc": 2}, {"gsm8k": 100, "arc": 0}):
        c=configuration()
        c["confirmation_budget"]["test_examples_by_task"]=counts
        with pytest.raises(ValueError,match="counts by task"):
            confirmation_budget(c)


def test_confirmation_budget_uses_batched_process_count_and_longest_batch():
    c=configuration()
    c["eval_shards_per_process"]=2
    report=confirmation_budget(c)
    assert report["job_count"]==180
    assert report["longest_eval_job_seconds_est"]==12
    assert report["serial_hours_including_overhead"]==pytest.approx(1760/3600)

    c["confirmation_budget"]["job_overhead_seconds"]=2
    c["confirmation_budget"]["max_hours"]=10
    c["max_job_seconds"]=11
    with pytest.raises(ValueError,match="individual job"):
        confirmation_budget(c)


def test_deadline_is_cooperative():
    now = [100.]
    d = Deadline(5, clock=lambda: now[0])
    d.check()
    now[0] = 105.
    with pytest.raises(TimeoutError):
        d.check()
    Deadline(None, clock=lambda: now[0]).check()
