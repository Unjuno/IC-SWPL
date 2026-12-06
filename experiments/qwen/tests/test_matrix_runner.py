import json
import subprocess
import sys

from src import matrix_runner


def test_matrix_runner_preserves_argv_and_executes_sequentially(monkeypatch):
    planned = [[sys.executable, "-m", "src.run", "eval", "--out", "path with spaces"],
               [sys.executable, "-m", "src.run", "eval", "--out", "second"]]
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        if kwargs.get("capture_output"):
            return subprocess.CompletedProcess(command, 0, json.dumps(planned), "")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(matrix_runner.subprocess, "run", fake_run)
    emitted = []
    code = matrix_runner.execute_matrix(["--config", "cfg.json"], emit=lambda *a, **k: emitted.append(a[0]))

    assert code == 0
    assert calls[0][0] == [sys.executable, "-m", "src.matrix", "--config", "cfg.json",
                           "--format", "json"]
    assert calls[1][0] == planned[0]
    assert calls[2][0] == planned[1]
    assert all(call[1]["cwd"] == matrix_runner.ROOT for call in calls)
    assert json.loads(emitted[0]) == {"job": 1, "argv": planned[0]}
    assert json.loads(emitted[1]) == {"job": 2, "argv": planned[1]}


def test_matrix_runner_stops_after_first_failed_job(monkeypatch):
    planned = [[sys.executable, "first"], [sys.executable, "second"]]
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if kwargs.get("capture_output"):
            return subprocess.CompletedProcess(command, 0, json.dumps(planned), "")
        return subprocess.CompletedProcess(command, 7)

    monkeypatch.setattr(matrix_runner.subprocess, "run", fake_run)
    assert matrix_runner.execute_matrix(["--config", "cfg.json"]) == 7
    assert calls == [[sys.executable, "-m", "src.matrix", "--config", "cfg.json",
                      "--format", "json"], planned[0]]
