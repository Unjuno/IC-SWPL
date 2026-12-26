"""Independent accounting checks for the post-generation panel diagnostics."""
import json
import pytest

from src.data import digest_bytes
from tools import response_changes as diag


def draw(text, score=False, length=17):
    return {"text": text, "tokens": length, "scores": {r: score for r in diag.RULES},
            "controller_seconds": .1, "generation_seconds": 2., "evaluation_request_seconds": 2.5}


def test_cross_and_within_counts_are_not_request_counts():
    left = {"i": [draw("A", True), draw("A", True), draw("B"), draw("A ")]}
    right = {"i": [draw("A", True), draw("B"), draw("C"), draw("B")]}
    within = diag.changes(["i"], left)
    cross = diag.changes(["i"], left, right)
    assert within["pairs"] == 6
    assert within["different_text"] == diag.frequencies(5, 6)
    assert cross["pairs"] == 16
    assert cross["different_text"] == diag.frequencies(12, 16)
    for rule in diag.RULES:
        assert within["score"][rule] == {"discordance": diag.frequencies(4, 6)}
        assert cross["score"][rule] == {"left_only": 6, "right_only": 2,
            "both_correct": 2, "both_incorrect": 6, "gap": .25, "discordance": diag.frequencies(8, 16)}
    assert diag.changes(["i"], left, {"i": [draw("A", True)]})["score"]["protocol"]["gap"] == -.5


def test_length_failures_count_as_scores_and_are_not_strings():
    failed = {"i": [draw(None), draw(None)]}
    same = diag.changes(["i"], failed, {"i": [draw(None)]})
    assert same["pairs"] == 2 and same["different_text"] == diag.frequencies(0, 0)
    assert same["score"]["protocol"]["both_incorrect"] == 2
    with pytest.raises(ValueError, match="availability"):
        diag.changes(["i"], failed, {"i": [draw("")]})
    with pytest.raises(ValueError, match="length"):
        diag.changes(["i"], failed, {"i": [draw(None, length=18)]})


def test_log_linkage_draw_order_time_and_missing_score(tmp_path):
    item = dict(task="arc", id="key", draw=0, answer="B", length_failure=False,
                prompt_tokens=3, **{k: 1. for k in diag.TIMES})
    mark = dict(task="arc", id="key", draw=0, success=True)
    record = {"arm": "frozen", "scores": {r: [mark] for r in diag.RULES}}
    plan = {"ordered_ids": ["key"], "draws_per_example": {"frozen": 1}}

    def save():
        raw = (json.dumps(item)+"\n").encode()
        (tmp_path / "eval_items.jsonl").write_bytes(raw)
        record["log_sha256"] = digest_bytes(raw)

    save()
    parsed = diag.index_draws(record, tmp_path, plan)
    assert parsed[("arc", "key")][0]["text"] == "B"
    assert diag.timing(list(parsed), parsed)["controller_seconds"]["median"] == 1.
    mark["draw"] = 1
    with pytest.raises(ValueError, match="unmatched"):
        diag.index_draws(record, tmp_path, plan)
    mark["draw"] = 0
    item["generation_seconds"] = -1
    save()
    with pytest.raises(ValueError, match="timing"):
        diag.index_draws(record, tmp_path, plan)
    item.update(length_failure=True, generation_seconds=None)
    save()
    with pytest.raises(ValueError, match="score zero"):
        diag.index_draws(record, tmp_path, plan)


def test_total_gaps_equal_direct_per_request_rescore():
    inputs = [(task, "id" + str(i)) for i, task in enumerate(diag.TASKS)]
    index = {"frozen": {key: [draw("A", True)] for key in inputs},
             "swpl_corr": {key: [draw("A", True), draw("B")] for key in inputs}}
    def record(count):
        return {"macro_accuracy": {r: 1/count for r in diag.RULES},
                "tasks": {task: {"draws": count, **{r: {"correct": 1} for r in diag.RULES}} for task in diag.TASKS}}
    records = {"frozen": record(1), "swpl_corr": record(2)}
    result = diag.summarize(index, records)
    assert result["combined"]["swpl_corr"]["vs_frozen"]["score"]["protocol"]["gap"] == -.5
    assert "within" not in result["combined"]["frozen"]
    records["frozen"]["macro_accuracy"]["protocol"] = 0.
    with pytest.raises(ValueError, match="reproduce"):
        diag.summarize(index, records)
