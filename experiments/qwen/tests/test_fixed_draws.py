"""Finite-sample bounds apply to weight draws only. No model outputs are needed."""
from math import comb, log
import numpy as np
import pytest

from tools import fixed_draws as fd


@pytest.mark.parametrize("n", [128, 192])
def test_outward_endpoints_and_heterogeneous_bernoulli_coverage(n):
    grid = fd.SCALE
    intervals = [fd.interval(k, n) for k in range(n + 1)]
    assert intervals[0][0] == 0 and intervals[-1][1] == grid
    assert 0 < intervals[0][1]/grid - (1 - 160**(-1/n)) < 1/grid
    for k, (a, b) in enumerate(intervals):
        assert a <= k*grid//n <= b and (grid-b, grid-a) == intervals[n-k]
        if k:
            assert a > intervals[k-1][0] and b > intervals[k-1][1]

        def deviance(m):
            q, p = k/n, m/grid
            return n*((q*log(q/p) if k else 0) + ((1-q)*log((1-q)/(1-p)) if k < n else 0))

        for edge, inward in ((a, 1), (b, -1)):
            if edge not in (0, grid):
                assert deviance(edge) >= log(160)-1e-12
                assert deviance(edge+inward) <= log(160)+1e-12

    # Convolve two independent binomials. Each half has a different success probability.
    def masses(p):
        return [comb(n//2, k) * p**k * (1-p)**(n//2-k) for k in range(n//2+1)]

    for p, q in [(0., .03), (.2, .45), (.85, .03), (1., .998)]:
        distribution = np.convolve(masses(p), masses(q))
        assert sum(distribution) == pytest.approx(1.)
        truth = (p+q)*grid/2
        missed = sum(value for value, (lo, hi) in zip(distribution, intervals, strict=True) if not lo <= truth <= hi)
        assert missed <= 2/fd.TAIL_DENOMINATOR


def panel():
    plan = fd.read_json(fd.PLAN)
    entries = []
    for arm, draws in plan["draws_per_example"].items():
        k = 4 if arm == fd.I else 0
        tasks = {key: {"draws": 16*draws, "protocol": {"correct": k}} for key in ("arc", "gsm8k")}
        entries.append(dict(arm=arm, seed=101, panel_sha256=fd.digest(plan), request_count=32*draws,
                            tasks=tasks, macro_accuracy={"protocol": k/(16*draws)}))
    return {"scope": fd.SCOPE, "arms": entries, "requests": 640, "paired": {"seeds": [101]}}


def test_zero_empirical_width_is_not_certain_and_controls_keep_their_denominators():
    obj = panel()
    evidence = fd.original(obj)
    assert evidence["rng"]["distinct_states"] == evidence["rng"]["distinct_low_32"] == 256
    assert evidence["source_sha256"] == fd.digest(obj)
    assert evidence["arms"][fd.F]["requests"] == 32
    assert evidence["arms"][fd.I]["requests"] == 128
    a = evidence["differences"]
    assert a["H-F1"]["interval"][0] == 0 < a["H-F1"]["interval"][1]
    assert a["H-F1"]["limits"] == a["H-F3"]["limits"]
    assert a["H-F2"]["effect"] == -8/128
    assert a["H-F2"]["limits"][0] == -fd.interval(8, 128)[1]
    assert a["H-F2"]["limits"][1] == fd.interval(0, 128)[1] - fd.interval(8, 128)[0]
    ids = fd.read_json(fd.PLAN)["ordered_ids"][:16]
    small = fd.summarize({fd.F: (1, 16), fd.C: (1, 192), fd.I: (1, 192), fd.M: (1, 48)},
                         ids, [101, 102, 103], "sample")
    assert small["rng"]["distinct_states"] == 384
    assert small["differences"]["H-F3"]["effect"] == pytest.approx(-3/192)


def test_reject_duplicates_unbalanced_panels_and_bad_numerators(monkeypatch):
    for k, n in [(0, 0), (True, 128), (129, 128), (-1, 192), (1, 32)]:
        with pytest.raises(ValueError):
            fd.interval(k, n)
    bad = panel()
    bad["arms"].append(bad["arms"][0])
    with pytest.raises(ValueError, match="complete"):
        fd.original(bad)
    broken = panel()
    next(r for r in broken["arms"] if r["arm"] == fd.C)["tasks"]["arc"]["draws"] -= 1
    with pytest.raises(ValueError, match="unbalanced"):
        fd.original(broken)
    rng = fd.rng_for("cpu", 1)
    monkeypatch.setattr(fd, "rng_for", lambda *a: rng)
    with pytest.raises(ValueError, match="reused"):
        fd.original(panel())
