"""Simultaneous bounds for draw uncertainty, conditional on these prompts and controllers."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from src.data import digest, read_json
from src.run import rng_for
from tools.report_panel import PLAN, SCOPE, report

SCALE = 38_400_000_000
TAIL_DENOMINATOR = 160
C, I, M, F = "swpl_corr", "swpl_corr_ind_eval", "swpl_corr_mean_eval", "frozen"
CONTROLS = {"H-F1": F, "H-F2": I, "H-F3": M}


def interval(k, n):
    """Return integer endpoints enclosing the inverted KL region. 0**0 is 1."""
    if type(n) is not int or type(k) is not int or n not in (128, 192) or not 0 <= k <= n:
        raise ValueError("require the registered request counts and an integer numerator")
    peak = k * SCALE // n
    rhs = (SCALE*k)**k * (SCALE*(n-k))**(n-k)

    def inside(m):
        return TAIL_DENOMINATOR * (n*m)**k * (n*(SCALE-m))**(n-k) >= rhs

    def outer(ok, edge):
        if inside(edge):
            return edge
        while abs(edge-ok) > 1:
            mid = (ok+edge)//2
            if inside(mid):
                ok = mid
            else:
                edge = mid
        return edge

    if k*SCALE != peak*n or not inside(peak):
        raise ArithmeticError("incompatible grid")
    return outer(peak, 0), outer(peak, SCALE)


def key_audit(ids, seeds):
    """Check fresh keys and RNG states without drawing any weights."""
    states, low_words = [], set()
    for seed in seeds:
        for arm in (C, I):
            for key in ids:
                for draw in range(4):
                    g = rng_for("cpu", seed, arm, key, draw, "eval")
                    low_words.add(g.initial_seed() % (2**32))
                    states.append(sha256(g.get_state().numpy().tobytes()).hexdigest())
    if len(states) != len(set(states)) or len(low_words) != len(states):
        raise ValueError("reused evaluation RNG state")
    return {"distinct_states": len(states), "distinct_low_32": len(low_words), "ordered_state_digest": digest(states)}


def summarize(counts, ids, seeds, source_digest):
    if (seeds, len(ids)) not in (([101], 32), ([101, 102, 103], 16)) or len(set(ids)) != len(ids):
        raise ValueError("require one of the two complete studies")
    if Counter(k.split(":")[0] for k in ids) != {"arc": len(ids)//2, "gsm8k": len(ids)//2}:
        raise ValueError("require equal task counts")
    n = len(ids)*len(seeds)
    expected = {C: 4*n, I: 4*n, M: n, F: len(ids)}
    if set(counts) != set(expected):
        raise ValueError("incomplete comparison")
    cells = {}
    for arm, den in expected.items():
        correct, size = counts[arm]
        if type(size) is not int or size != den or type(correct) is not int or not 0 <= correct <= size:
            raise ValueError("invalid counts")
        bounds = interval(correct, size) if arm in (C, I) else (correct*SCALE//size,)*2
        cells[arm] = {"correct": correct, "requests": size, "accuracy": correct/size, "limits": list(bounds)}
    a, b = cells[C]["limits"]
    diffs = {}
    for h, arm in CONTROLS.items():
        lo, hi = cells[arm]["limits"]
        diffs[h] = {"control": arm, "effect": cells[C]["accuracy"] - cells[arm]["accuracy"],
                    "limits": [a-hi, b-lo], "interval": [(a-hi)/SCALE, (b-lo)/SCALE]}
    return {"scope": "STRICT_FIXED_PANEL_DRAW_UNCERTAINTY", "scoring": "protocol", "seeds": seeds,
            "ids_sha256": digest(ids), "source_sha256": source_digest, "examples": len(ids),
            "rng": key_audit(ids, seeds), "scale": SCALE, "tail_error": 1/TAIL_DENOMINATOR,
            "simultaneous_error_bound": .05, "arms": cells, "differences": diffs,
            "assumptions": "Independent draws within arm. Fixed questions, learned controllers and greedy controls. No new-seed or new-input inference."}


def original(scores):
    plan = read_json(PLAN)
    rows = {r["arm"]: r for r in scores["arms"]}
    if (scores["scope"] != SCOPE or scores["requests"] != 640 or scores["paired"]["seeds"] != [101]
            or set(rows) != set(plan["draws_per_example"]) or len(scores["arms"]) != len(rows)):
        raise ValueError("require complete audited seed-101 scores")
    counts = {}
    for arm in (F, C, I, M):
        r = rows[arm]
        if r["panel_sha256"] != digest(plan) or r["seed"] != 101:
            raise ValueError("wrong seed or plan")
        tasks = r["tasks"]
        if set(tasks) != {"gsm8k", "arc"} or any(t["draws"] != 16*plan["draws_per_example"][arm] for t in tasks.values()):
            raise ValueError("unbalanced task counts")
        k = sum(t["protocol"]["correct"] for t in tasks.values())
        if (any(type(t["protocol"]["correct"]) is not int or not 0 <= t["protocol"]["correct"] <= t["draws"]
                for t in tasks.values()) or k != r["request_count"] * r["macro_accuracy"]["protocol"]):
            raise ValueError("strict task counts do not match aggregate")
        counts[arm] = k, r["request_count"]
    return summarize(counts, plan["ordered_ids"], [101], digest(scores))


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("baseline", "methods", "data", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    args = p.parse_args()
    source = report(args.baseline, [args.methods], args.data)
    result = original(source)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
