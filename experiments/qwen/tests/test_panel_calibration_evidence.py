"""No Qwen data or device is needed to audit the R15 design simulation."""
from hashlib import sha256
from itertools import product

import pytest

from tools import calibrate_panels as sim


@pytest.mark.parametrize("name,plan,release,expected", [
    ("simulation.json", sim.PLAN, "aaee5e4777eb7645ec7f6f19c5ccde2f8fa13457",
     "dff0e87c45a8e0e692a347e2f94a6f8f71aecb3a1189973284bca33676cc2b7e"),
    ("budget-grid.json", sim.GRID, "6011fb16ab7c330a2deb01d35c2e1fc86f0566dd",
     "ee293174b77d1a8fec64f30d6f9c748f76d8f09ef3da834e8e74d9f93ae3083c"),
])
def test_committed_panel_simulation_matches_plan_and_denominators(name, plan, release, expected):
    path = sim.Q / "results/normal_t4_emulated_r15/calibration" / name
    assert sha256(path.read_bytes()).hexdigest() == expected
    cfg = sim.read_json(plan)
    report = sim.read_json(path)
    assert report["commit"] == release
    assert report["plan_sha256"] == sim.digest(cfg)
    assert set(report["source"]) == {"src/analysis.py", "src/calibrate.py", "tools/calibrate_panels.py"}
    n = cfg["simulation_reps"]
    assert n == 1000
    grid = product(cfg["scenarios"], cfg["task_probabilities"].items(), cfg["target_effects"])
    for i, (row, (design, (label, probs), effect)) in enumerate(zip(report["scenarios"], grid, strict=True)):
        assert row["design"] == design and row["rng_spawn_key"] == [i]
        assert (row["regime"], row["task_probabilities"], row["population_gap"]) == (label, probs, effect)
        assert set(row["comparisons"]) == set(cfg["confidence"])
        secondary = []
        for h, detail in row["comparisons"].items():
            assert detail["confidence"] == cfg["confidence"][h]
            for metric, r in detail.items():
                if not isinstance(r, dict):
                    continue
                d = n - detail["unavailable"]["count"] if metric == "covers_population_given_usable" else n
                assert 0 <= r["count"] <= d and r["denominator"] == d
                assert r["fraction"] == r["count"] / d
                assert r["wilson_95"] == pytest.approx(sim._wilson(r["count"], d))
            assert detail["usable_and_covers_population"]["count"] == detail["covers_population_given_usable"]["count"]
            assert detail["usable_above_zero_and_reaches_threshold"]["count"] <= detail["usable_above_zero"]["count"]
            assert detail["usable_above_zero"]["count"] <= detail["usable_excludes_zero"]["count"]
            if not effect:
                assert sum(detail[k]["count"] for k in (
                    "unavailable", "usable_and_covers_population", "usable_excludes_zero")) == n
                if h in {"H-F2", "H-F3"}:
                    secondary.append(detail["usable_excludes_zero"]["count"])
        family = row["shared_secondary_family_null_exclusion"]
        if effect:
            assert family is None
        else:
            assert max(secondary) <= family["count"] <= sum(secondary)
            assert family["wilson_95"] == pytest.approx(sim._wilson(family["count"], n))
            assert family["fraction"] == family["count"] / n and family["denominator"] == n
