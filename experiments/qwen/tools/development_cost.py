"""Forecast development workloads using measured R7 CPU timings. No provider calls."""
from pathlib import Path
import argparse
import json
from src.planning import workload
from src.data import digest, read_json

ROOT = Path(__file__).resolve().parents[1]
R7 = ROOT / "results/qwen3-4b-r7-minimum-local-eval-2026-12-12/arms"


def estimate(c, count, measured):
    """Apply the fixed baseline once, matching the local execution ledger."""
    arms = [x for x in c["arms"] if x not in {"frozen", "sft"}]
    seeds = c["seeds"][:count]
    if count < 1 or len(seeds) != count:
        raise ValueError("invalid seed count")
    base = workload(c, ["frozen"], [c["seeds"][0]])
    methods = workload(c, arms, seeds)
    rows = {**base["arms"], **methods["arms"]}
    projections = {}
    for arm, jobs in rows.items():
        def project(timing):
            return (jobs["eval_requests"] * timing["loop_seconds_per_request"]
                    + jobs["eval_processes"] * timing["setup_seconds"])
        scenarios = [project(measured[arm])] if arm in measured else [project(t) for t in measured.values()]
        projections[arm] = {**jobs, "same_arm_timing": arm in measured,
                            "fast_seconds": min(scenarios), "slow_seconds": max(scenarios)}
    counts = {k: sum(item[k] for item in rows.values()) for k in next(iter(rows.values()))}
    return {"seeds": seeds, "counts": counts, "by_arm": projections,
            "cpu_hours": {k: sum(item[k + "_seconds"] for item in projections.values()) / 3600
                          for k in ("fast", "slow")},
            "four_arm_cpu_hours": sum(projections[a]["fast_seconds"] for a in measured) / 3600}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    config = read_json(ROOT / "configs/f3.4b.json")
    observed = {}
    for arm in ("frozen", "swpl_corr", "swpl_corr_ind_eval", "swpl_corr_mean_eval"):
        path = R7 / (arm + "_101")
        summary = read_json(path / "summary.json")
        run = read_json(path / "run.json")
        if (read_json(path / "status.json")["state"] != "complete" or run["arm"] != arm
                or run["split"] != "dev" or run["device"] != "cpu" or run["evaluation_dtype"] != "bfloat16"):
            raise ValueError("unexpected timing source")
        observed[arm] = {"loop_seconds_per_request": summary["evaluation_loop_mean_seconds_per_request"],
                         "setup_seconds": summary["evaluation_total_seconds"] - summary["evaluation_loop_seconds"],
                         "summary_sha256": digest(summary), "requests": summary["draws"]}
    report = {"config_sha256": digest(config), "r7_cpu_bf16_4_threads": observed,
              "projections": [estimate(config, count, observed) for count in (1, 3)],
              "assumptions": [
                  "Frozen Qwen once. Five training arms per seed plus two inference ablations. SFT excluded.",
                  "Serial CPU only. Match R7 mean request times and setup costs by arm when observed.",
                  "For unmeasured arms use fastest and slowest measured timing scenarios. These are not confidence limits.",
                  "Host load, generated length and controller differences can move actual time outside these scenarios.",
                  "No estimate of GPU cost or CU consumption is implied. This file grants no execution approval."]}
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, sort_keys=True, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
