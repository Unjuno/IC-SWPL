"""Use invented prompts only. The confirmation test never loads a dataset."""
import pytest

from src.data import prepare_scorer
from src import run
from tools.diagnose_dev_scoring import values


@pytest.mark.parametrize("task,ref,labels,text,accepted", [
    ("arc", "A", ["A", "B"], " A\n", True),
    ("arc", "A", ["A", "B"], "A. because", False),
    ("arc", "A", ["A", "B"], "a", False),
    ("arc", "A", ["A", "B"], "B", False),
    ("arc", "A", ["A", "B"], "A\nB", False),
    ("arc", "3", ["2", "3"], "3", True),
    ("gsm8k", "1200", [], "\t+1,200.00 ", True),
    ("gsm8k", "1200", [], "Final answer: 1200", False),
    ("gsm8k", "1200", [], "#### 1200", False),
    ("gsm8k", "1200", [], "1,20,0", False),
    ("gsm8k", "1200", [], "1200\n1200", False),
    ("gsm8k", "1200", [], "**Answer: 1200**", False),
    ("gsm8k", "1200", [], "", False),
    ("gsm8k", "-0.5", [], "-.5", True),
])
def test_confirm_endpoint_matches_prespecified_bare_parser(task, ref, labels, text, accepted):
    score = prepare_scorer(task, ref, labels, bare=True)
    assert score(text) is accepted
    parsed = values(task, text, labels)[1]
    assert (parsed is not None and parsed == values(task, ref, labels)[1]) == accepted


def test_historical_development_parser_remains_separate():
    assert prepare_scorer("arc", "D", ["A", "D"])("D. explanation")
    assert prepare_scorer("gsm8k", "15")("answer: 15")
    assert not prepare_scorer("arc", "D", ["A", "D"], bare=True)("D. explanation")
    assert not prepare_scorer("gsm8k", "15", bare=True)("answer: 15")


def test_confirmation_recomputes_every_success_and_length_failure():
    cfg = dict(max_tokens=16, max_new_tokens=8)
    data = [dict(id="q", task="arc", reference="D", labels=["A", "D"])]
    ok = dict(id="q", task="arc", draw=0, answer="D", success=True,
              length_failure=False, request_fits=True, prompt_tokens=8)
    fail = dict(ok, draw=1, answer="D. explanation", success=False)
    long = dict(ok, draw=2, prompt_tokens=9, length_failure=True, request_fits=False,
                answer="", success=False)
    run.check_confirmation_scores(cfg, data, [ok, fail, long])
    for bad in (dict(fail, success=True), dict(ok, success=False), dict(ok, answer=None),
                dict(ok, length_failure=True), dict(long, request_fits=True), dict(long, answer="D"),
                dict(long, success=True), dict(ok, prompt_tokens=True), dict(ok, success=1)):
        with pytest.raises(ValueError, match="confirmation score"):
            run.check_confirmation_scores(cfg, data, [bad])


def test_confirmation_device_gate_rechecks_cpu_runtime(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    from src.data import read_json, digest
    from src.timing_audit import _environment_identity_from_record

    args = SimpleNamespace(device="cpu")
    base = Path(__file__).resolve().parents[1] / "results/normal_t4_emulated_r15/panel32/baseline/panel/frozen_101"
    env = read_json(base/"environment.json")
    ref = _environment_identity_from_record(env, "dev", allow_cpu=True)
    monkeypatch.setattr(run, "environment", lambda device: env)
    cfg = {"confirmation_budget": {}}
    with pytest.raises(ValueError, match="CPU budget"):
        run.check_confirmation_device(cfg, args)
    cfg["confirmation_budget"].update(evaluation_device="cpu", evaluation_environment_sha256=digest(ref))
    run.check_confirmation_device(cfg, args)
    env["torch_num_threads"] = 8
    with pytest.raises(ValueError, match="differs"):
        run.check_confirmation_device(cfg, args)
    args.device = "cuda"
    with pytest.raises(ValueError, match="device"):
        run.check_confirmation_device(cfg, args)
