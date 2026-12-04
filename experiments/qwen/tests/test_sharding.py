import pytest
from src.sharding import select_shard, validate_shard, assemble_shards
from src.planning import workload, PRIMARY


def fixture():
    rows = [{"task": "task", "id": str(i)} for i in range(7)]
    return rows, {j: [{**r, "draw": d, "success": bool(d), "answer": "ignore"}
                     for r in select_shard(rows, 3, j) for d in range(2)] for j in range(3)}


def test_partitions_and_complete_merge():
    rows, shards = fixture()
    merged, missing = assemble_shards(rows, shards, 3, 2)
    assert missing == [] and len(merged) == 14
    assert len({(r["id"], r["draw"]) for r in merged}) == 14
    assert all("answer" not in r for r in merged)
    assert [len(select_shard(rows, 3, j)) for j in range(3)] == [3, 2, 2]


def test_missing_and_tampered_shard():
    rows, shards = fixture()
    assert assemble_shards(rows, {0: shards[0], 2: shards[2]}, 3, 2) == (None, [1])
    with pytest.raises(ValueError):
        validate_shard(rows, shards[0], 3, 1, 2)
    with pytest.raises(ValueError):
        validate_shard(rows, shards[0] + shards[0][:1], 3, 0, 2)
    with pytest.raises(ValueError):
        select_shard(rows, 8, 0)


def test_budget_shards_change_jobs_not_draws():
    c = {"stage": "confirm", "arms": PRIMARY, "seeds": list(range(20)), "steps": 1000,
         "grad_accum": 16, "draws": 16, "max_new_tokens": 32, "shape": [1024, 3072],
         "chunk": 65536, "copula_dim": 4, "eval_shards": 32}
    report = workload(c, test_examples=2491)
    assert report["totals"]["eval_requests"] == 1693880
    assert report["totals"]["eval_runs"] == 2560
    assert report["totals"]["eval_processes"] == 2560
    assert report["max_eval_requests_per_shard"]["swpl_corr"] == 1248


def test_budget_accounts_for_bounded_shard_process_batches():
    c = {"stage":"confirm","arms":PRIMARY,"seeds":list(range(20)),"steps":1000,
         "grad_accum":16,"draws":16,"max_new_tokens":32,"shape":[1024,3072],
         "chunk":65536,"copula_dim":4,"eval_shards":32,"eval_shards_per_process":4}
    report=workload(c,test_examples=2491)
    assert report["totals"]["eval_runs"]==2560
    assert report["totals"]["eval_processes"]==640
    assert report["totals"]["eval_requests"]==1693880
    assert report["max_eval_requests_per_process"]["swpl_corr"]==4992
