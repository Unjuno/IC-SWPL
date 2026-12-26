from copy import deepcopy
from xml.etree import ElementTree as ET

import pytest

from src.data import digest, read_json
from tools.plot_format_pairs import MEASURES, REGISTERED, SCOPE, figure


def example():
    plan = read_json(REGISTERED)
    transitions = {}
    arms = [{"variant": mode, "tasks": {}} for mode in ("original", "reminder")]
    for task, n in plan["counts"].items():
        for key, _ in MEASURES:
            transitions.setdefault(key, {})[task] = dict(
                n=n, both=7, original_only=9, reminder_only=5, neither=n-21, reminder_minus_original=-4/n)
        for i, r in enumerate(arms):
            count = 16-4*i
            r["tasks"][task] = {**{key: {"correct": count} for key, _ in MEASURES}, "draws": n}
            r["tasks"][task]["protocol"]["parsed"] = count
    return {"scope": SCOPE, "plan_sha256": digest(plan), "conditions": arms, "transitions": transitions}


def test_both_directions_and_every_parser():
    obj = example()
    chart = ET.fromstring(figure(obj))
    values = [v.text for v in chart.findall("{*}text")]
    assert values.count("16 → 12") == 8
    assert all(values.count(str(n)) == 8 for n in (7, 9, 5))
    assert values.count("64") == values.count("63") == 4
    assert values.count("Bare answer") == values.count("Strict correct") == 2


def test_reject_mutated_sign_order_and_counts():
    obj = example()
    for change in (lambda r: r["conditions"].reverse(),
                   lambda r: r.update(plan_sha256="0"*64),
                   lambda r: r["transitions"]["format"]["arc"].update(original_only=7),
                   lambda r: r["transitions"]["recorded"]["gsm8k"].update(reminder_minus_original=4/84),
                   lambda r: r["conditions"][0]["tasks"]["arc"]["protocol"].update(parsed=15)):
        mutated = deepcopy(obj)
        change(mutated)
        with pytest.raises(ValueError):
            figure(mutated)
