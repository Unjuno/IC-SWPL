"""Offline checks of Notebook 08, Colab rate checks and the independent audit."""
import pytest

from src.data import read_json
from tools import confirmation_stage as stage


def test_disabled_notebook_runs_cleanly_without_a_launch(monkeypatch, capsys):
    for name in ("ACTION", "REQUEST", "COMMAND_SHA"):
        monkeypatch.delenv("IC_SWPL_CONFIRM_" + name, raising=False)
    monkeypatch.setenv("IC_SWPL_ROOT", str(stage.Q.parents[1]))
    notebook = read_json(stage.Q.parents[1] / "notebooks/08_confirmation_training.ipynb")
    assert notebook["nbformat"] == 4
    assert len({c["id"] for c in notebook["cells"]}) == len(notebook["cells"])
    namespace = {}
    monkeypatch.setattr(stage.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected launch"))
    for c in notebook["cells"]:
        if c["cell_type"] == "code":
            assert not c["outputs"] and c["execution_count"] is None
            exec(compile("".join(c["source"]), c["id"], "exec"), namespace)
        else:
            assert "outputs" not in c and "execution_count" not in c
    assert namespace["terminal"] is False
    assert capsys.readouterr().out.splitlines() == [
        "Confirmation mode disabled", "No GPU job or data access requested.", "No shutdown authorization."]


def test_bounded_cu_rate_and_scope_headroom():
    limits = dict(max_cu_per_hour=1.32, scope_seconds_per_seed=16200)
    observation = dict(cu_per_hour=1.32, remaining_cu=7, observed_unix_seconds=12)
    stage.check_observation(limits, observation, 10, 20)
    for change in (dict(observed_unix_seconds=9), dict(observed_unix_seconds=21), dict(cu_per_hour=0),
                   dict(cu_per_hour=1.33), dict(remaining_cu=float("inf")), dict(remaining_cu=5)):
        with pytest.raises(ValueError, match="observation"):
            stage.check_observation(limits, {**observation, **change}, 10, 20)
    with pytest.raises(ValueError, match="insufficient time"):
        stage.check_observation(limits, observation, 10, 5411)


def test_audit_stops_at_incomplete_ledger_before_restore(tmp_path, monkeypatch):
    p = dict(ledger=tmp_path/"ledger.json", dest=tmp_path/"run", limits={}, start=3)
    monkeypatch.setattr(stage.budget, "audit", lambda *_: dict(
        scope_kind=stage.budget.CONFIRM_SCOPE, scope_started_unix_seconds=3, job_count=0))
    monkeypatch.setattr(stage.run, "audit_training_checkpoint", lambda *_: pytest.fail("unexpected restore"))
    with pytest.raises(ValueError, match="ledger"):
        stage.audit_and_pack(p)
    assert not list(tmp_path.iterdir())
