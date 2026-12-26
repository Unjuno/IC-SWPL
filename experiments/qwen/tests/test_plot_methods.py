"""Synthetic counts for plotting. No measured trained scores enter these fixtures."""
from xml.etree import ElementTree as ET

import pytest

from tools import plot_methods as chart


def example():
    plan = chart.read_json(chart.PLAN)
    arms = []
    for i, (arm, draws) in enumerate(plan["draws_per_example"].items()):
        n = 16 * draws
        tasks = {}
        for task, correct in (("gsm8k", i), ("arc", 2*i)):
            tasks[task] = {"draws": n, "input_length_failures": 0, "at_token_limit": n-i,
                           **{name: {"parsed": n, "correct": correct} for name in chart.RULES}}
        arms.append({"arm": arm, "seed": 101, "request_count": n*2, "panel_sha256": chart.digest(plan),
                     "max_new_tokens": 128, "tasks": tasks,
                     "macro_accuracy": {k: 3*i/(2*n) for k in chart.RULES}})
    return {"arms": arms, "requests": 640, "examples": 32, "scope": chart.SCOPE, "paired": {"seeds": [101]}}


def test_counts_use_per_task_request_denominators_and_preserve_arm_labels():
    example_report = example()
    data = chart.table(example_report)
    assert data["det", "arc"] == (16, 16, 0, 0, 0, 16)
    assert data["swpl_static", "gsm8k"] == (64, 64, 7, 7, 7, 57)
    svg = ET.fromstring(chart.figure(example_report))
    text = [el.text for el in svg.findall("{*}text")]
    for label in chart.ARMS.values():
        assert text.count(label) == 2


@pytest.mark.parametrize("break_report", [
    lambda r: r["arms"].pop(),
    lambda r: r["arms"][1].update(seed=102),
    lambda r: r["arms"][1].update(arm="lora"),
    lambda r: r["arms"][0]["tasks"]["arc"].update(draws=64),
    lambda r: r["arms"][0]["tasks"]["arc"].update(at_token_limit=17),
    lambda r: r["arms"][1]["tasks"]["arc"]["protocol"].update(parsed=0),
    lambda r: r["arms"][1]["macro_accuracy"].update(recorded=1.0),
])
def test_reject_mixed_or_incoherent_evidence(break_report):
    obj = example()
    break_report(obj)
    with pytest.raises(ValueError):
        chart.figure(obj)
