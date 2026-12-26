"""Known ground truths for the synthetic panel sensitivity checks."""
import json
import numpy as np
import pytest

from tools import calibrate_panels as sim

CFG = sim.read_json(sim.PLAN)


def test_one_frozen_outcome_per_input_and_one_mean_per_seed():
    rng = np.random.default_rng(183)
    for design in CFG["scenarios"]:
        a, b, truth = sim.simulated_cells(rng, CFG, design, [.65,.3], .05)
        assert a.shape == (design["training_seeds"], 2, design["inputs_per_task"], 4)
        assert all(x.shape == a.shape for x in b.values())
        assert (b["H-F1"] == b["H-F1"][:1, :, :, :1]).all()
        assert (b["H-F3"] == b["H-F3"][:, :, :, :1]).all()
        assert abs(truth["H-F1"] - .05) <= .015001
        assert truth["H-F2"] == truth["H-F3"]
        assert not np.shares_memory(a, b["H-F2"])


def test_simulated_population_gaps_have_the_intended_sign_and_scale():
    rng = np.random.default_rng(721)
    design = dict(training_seeds=24, inputs_per_task=15000, draws=2)
    a, b, truth = sim.simulated_cells(rng, CFG, design, [.65,.30], .05)
    for hypothesis, x in b.items():
        assert abs(a.mean() - x.mean() - truth[hypothesis]) < .006


def test_collapsed_intervals_are_missing_and_keep_a_defined_denominator(monkeypatch):
    zeros = np.zeros((3,2,8,4), dtype=bool)
    controls = {h: zeros for h in CFG["confidence"]}
    truth = {h: 0. for h in controls}
    monkeypatch.setattr(sim, "simulated_cells", lambda *a: (zeros, controls, truth))
    result = sim.simulate({**CFG, "bootstrap_reps":100, "simulation_reps":5},
                          CFG["scenarios"][1], [.03,.02], 0., np.random.default_rng(1))
    for row in result["comparisons"].values():
        assert row["unavailable"] == sim.rate(5,5)
        assert row["raw_coverage"] == sim.rate(5,5)
        assert row["usable_and_covers_population"] == sim.rate(0,5)
        assert row["covers_population_given_usable"] == sim.rate(0,0)
        assert row["usable_excludes_zero"] == sim.rate(0,5)
    assert result["shared_secondary_family_null_exclusion"] == sim.rate(0,5)
    json.dumps(result, allow_nan=False)


def test_simulation_seed_repeatability_and_hypothesis_family():
    cfg = {**CFG, "bootstrap_reps":100, "simulation_reps":10}
    args = (cfg, cfg["scenarios"][0], [.65,.30], .05)
    x = sim.simulate(*args, np.random.default_rng(784))
    assert x == sim.simulate(*args, np.random.default_rng(784))
    assert x["shared_secondary_family_null_exclusion"] is None
    assert [r["confidence"] for r in x["comparisons"].values()] == [.95,.975,.975]
    with pytest.raises(ValueError):
        sim.simulated_cells(np.random.default_rng(0), cfg, args[1], [.65], .05)
