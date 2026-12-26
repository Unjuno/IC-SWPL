from argparse import Namespace
from collections import Counter
from statistics import median
from types import SimpleNamespace

import pytest
import torch

from tools import time_initial_controller as probe


def test_counterbalance_and_config():
    orders = [probe.order()[i:i+3] for i in (0, 3, 6)]
    assert all({m for _, m in row} == set(probe.MODES) for row in orders)
    assert all({m for _, m in col} == set(probe.MODES) for col in zip(*orders))
    assert Counter(i for i, _ in probe.order()) == {0: 3, 1: 3, 2: 3}
    cfg = probe.run.read_config(probe.CONFIG)
    assert probe.digest(cfg) == probe.read_json(probe.FIRST)["config_sha"]


def test_requires_explicit_cpu_execution(tmp_path, monkeypatch):
    args = Namespace(execute=True, out=tmp_path / "no", approval_reference="cpu")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError, match="offline"):
        probe.execute(args)
    assert not args.out.exists()


def test_measure_only_effective_weight_and_detect_overrun():
    base = torch.zeros((2, 2), dtype=torch.bfloat16)
    def effective(ids, rng, mode):
        assert mode == "ind"
        return torch.tensor([[0, .03125], [.0625, 0]], dtype=torch.bfloat16)
    h = SimpleNamespace(wrapper=SimpleNamespace(base=SimpleNamespace(weight=base)),
                        cap=.0625, device=torch.device("cpu"), effective=effective)
    row = probe.run_trial(h, torch.ones(1, 7), "ind", 1)
    assert row["fraction_unchanged"] == .5 and row["prompt_tokens"] == 7
    assert row["max_abs_delta"] == .0625 and row["controller_seconds"] >= 0
    h.cap = .01
    with pytest.raises(ArithmeticError):
        probe.run_trial(h, torch.ones(1, 7), "ind", 1)


def test_published_timing_references_verified_initialization():
    row = probe.read_json(probe.EVIDENCE / "panel32/initial_cpu_timing.json")
    initial = probe.read_json(probe.FIRST)["copies"][0]
    assert probe.digest(row) == "c5d643645032b27f21d38864c87fc12fcee5490f1c4ecbc036cdf8bddbc6fb26"
    assert row["state"] == "complete" and row["elapsed_seconds"] < row["deadline_seconds"]
    assert row["controller_sha256"] == initial["controller_sha256"]
    assert row["initial_generation_sha256"] == initial["generation_sha256"]
    assert row["base_sha"] == initial["base_sha"]
    assert row["library_sha256"] == probe.read_json(
        probe.EVIDENCE / "profile_results.json")["provenance"]["training_code_sha"]
    assert row["prompt_list_sha256"] == probe.digest(probe.PROMPTS)
    assert row["generated_answers"] == row["scored_answers"] == 0
    assert [(r["prompt_index"], r["mode"]) for r in row["trials"]] == probe.order()
    assert len({r["effective_sha256"] for r in row["trials"]}) == 9
    for mode in probe.MODES:
        trials = [r for r in row["trials"] if r["mode"] == mode]
        assert row["median_seconds"][mode] == median(r["controller_seconds"] for r in trials)
        assert all(0 < r["max_abs_delta"] <= row["cap"] for r in trials)
