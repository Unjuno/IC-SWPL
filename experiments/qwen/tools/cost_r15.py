"""Offline resource estimates for a 4B follow-up. No amendment, approval, model or dataset access."""
from argparse import ArgumentParser
import json
import math
from pathlib import Path

from src.data import digest, read_json
from src.planning import PRIMARY, STOCHASTIC, workload

Q = Path(__file__).resolve().parents[1]
EVIDENCE = Q / "results/normal_t4_emulated_r15"
CFG = Q / "configs/f3.optimized.t4-r15.json"
TEMPLATE = Q / "configs/f5.template.json"
# Counts used by the existing protocol calibration, independent of any test loader.
COUNTS = {"arc": 1172, "gsm8k": 1319}
CONDITIONS = ((20, 1000, 16), (20, 100, 16), (20, 100, 4), (5, 100, 4),
              (3, 100, 2), (2, 100, 2), (2, 100, 1))


def sft_floor():
    hardware = read_json(EVIDENCE / "environment.json")
    counts = read_json(EVIDENCE / "panel32/baseline/panel/frozen_101/parameter_counts.json")
    cfg = read_json(CFG)
    n = counts["base_parameters"]
    if (counts["base_tensor_bytes"] != n * 2 or counts["additional_parameters"] != 0
            or cfg["sft_dtype"] != "float32" or hardware["device"] != "cuda"):
        raise ValueError("unexpected parameter or precision assumptions")
    return {"model": cfg["model"], "gpu": hardware["gpu"], "available_device_bytes": hardware["vram_bytes"],
            "parameter_count": n, "fp32_weights_bytes": n * 4, "fp32_weights_fit": n * 4 <= hardware["vram_bytes"],
            "fp32_weights_gradients_and_two_adam_moments_bytes": n * 16,
            "assumptions": "One device. Dense FP32 trainable weights, gradients and AdamW moments. Activations, buffers, temporaries and allocator overhead excluded."}


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def rates(train, panel, responses, cfg):
    p = panel["paired"]["provenance"]
    if (train["scope"] != "R15_NORMAL_TRAINING_RESOURCES" or train["seed"] != 101
            or p["config_sha"] != digest(cfg) or train["config_sha"] != digest(cfg)
            or any(p[k] != train[k] for k in ("commit", "code_tree_sha", "base_sha"))
            or responses["score_report_sha256"] != digest(panel) or responses["provenance"] != p
            or responses["scope"] != panel["scope"] or panel["scope"] != "DEVELOPMENT_SUBSET_ONLY"
            or panel["examples"] != 32 or panel["requests"] != responses["requests"] or panel["requests"] != 640
            or panel["paired"]["seeds"] != [101] or responses["seed"] != 101):
        raise ValueError("expected matched R15 CPU and training evidence")
    trained = {a["arm"]: a for a in train["arms"]}
    scored = {a["arm"]: a for a in panel["arms"]}
    if (len(trained) != len(train["arms"]) or len(trained) != 5 or len(scored) != len(panel["arms"])
            or set(scored) != set(cfg["arms"])-{"sft"} or set(trained) != set(scored)-set(PRIMARY[2:])-{"frozen"}):
        raise ValueError("missing or duplicate conditions")
    cpu = {}
    for arm, row in scored.items():
        source = trained.get("swpl_corr" if arm in PRIMARY[2:] else arm)
        expected = source["controller_sha256"] if source else None
        draws = cfg["draws"] if arm in STOCHASTIC else 1
        if (row["controller_sha"] != expected or row["seed"] != 101 or row["dtype"] != cfg["dtype"]
                or row["log_sha256"] != responses["logs"][arm] or row["request_count"] != 32*draws):
            raise ValueError("mismatched evaluation artifact")
        times = {}
        for task in COUNTS:
            timing = responses["by_task"][task][arm]["timing"]["evaluation_request_seconds"]
            if timing["requests"] != 16*draws or not positive(timing["mean"]):
                raise ValueError("invalid task timings")
            times[task] = timing["mean"]
        overhead = row["total_seconds"] - sum(times.values()) * 16 * draws
        if not positive(overhead):
            raise ValueError("invalid setup and residual timing")
        cpu[arm] = {"request_seconds": times, "nonrequest_seconds": overhead}
    target = trained["swpl_corr"]
    update = target["update_with_save_seconds"]["mean"]
    overhead = target["process_seconds"] - update * target["updates"]
    if (target["updates"] != cfg["steps"] or not positive(update) or not positive(overhead)
            or target["micro_forwards"] != cfg["steps"]*cfg["grad_accum"]
            or not target["checkpoint_report"]["terminal_copy_verified"]):
        raise ValueError("incomplete correlated training timing")
    return {"gpu_update_seconds": update, "gpu_nonupdate_seconds": overhead, "cpu": cpu}


def estimate(costs, cfg, template, seeds, updates, draws, cu_per_hour):
    if (not positive(cu_per_hour) or seeds < 2 or seeds > len(template["seeds"])
            or min(updates, draws) < 1 or template["arms"] != PRIMARY):
        raise ValueError("invalid resource scenario")
    # This transient mapping exists only to apply the same counting formula.
    # It is never written as an executable confirmation configuration.
    scenario = {**cfg, "stage": "confirm", "steps": updates, "draws": draws, "arms": PRIMARY,
                "seeds": template["seeds"][:seeds], "eval_shards": template["eval_shards"],
                "eval_shards_per_process": template["eval_shards_per_process"]}
    plan = workload(scenario, test_examples=sum(COUNTS.values()))
    gpu_seconds = seeds * (updates * costs["gpu_update_seconds"] + costs["gpu_nonupdate_seconds"])
    parts = {}
    for arm, detail in plan["arms"].items():
        repetitions = seeds * (draws if arm in STOCHASTIC else 1)
        if repetitions * sum(COUNTS.values()) != detail["eval_requests"]:
            raise ArithmeticError("workload and direct counts disagree")
        cpu = costs["cpu"][arm]
        loop = repetitions * sum(n*cpu["request_seconds"][t] for t, n in COUNTS.items())
        overhead = detail["eval_processes"] * cpu["nonrequest_seconds"]
        parts[arm] = {"cpu_request_hours": loop / 3600, "cpu_nonrequest_hours": overhead / 3600,
                      "requests": detail["eval_requests"], "processes": detail["eval_processes"]}
    return {"seeds": seeds, "updates_per_seed": updates, "draws": draws,
            "can_estimate_draw_component": draws > 1, "planned_counts": plan["totals"],
            "training_gpu_hours": gpu_seconds / 3600, "training_cu_at_constant_rate": gpu_seconds * cu_per_hour / 3600,
            "local_request_hours": sum(x["cpu_request_hours"] for x in parts.values()),
            "local_serial_hours": sum(x["cpu_request_hours"]+x["cpu_nonrequest_hours"] for x in parts.values()),
            "local_by_arm": parts}


def resources(train, panel, responses, cu_per_hour):
    cfg, template = read_json(CFG), read_json(TEMPLATE)
    costs = rates(train, panel, responses, cfg)
    jobs = [estimate(costs, cfg, template, *grid, cu_per_hour) for grid in CONDITIONS]
    template_count = workload(template, test_examples=sum(COUNTS.values()))["totals"]
    return {"scope": "PLANNING_ONLY", "status": "NOT_APPROVED", "model": cfg["model"],
            "assumed_counts_per_task": COUNTS, "assumed_cu_per_gpu_hour": cu_per_hour,
            "training_sha256": digest(train), "score_report_sha256": digest(panel),
            "diagnostics_sha256": digest(responses), "template_sha256": digest(template),
            "reference_counts_only": {"model": template["model"], "counts": template_count},
            "calibration_rates": costs, "scenarios": jobs, "separate_full_sft": sft_floor(),
            "limits": [
                "Apply the 4B 100-update T4 rate, including checkpoint saves, to hypothetical controller-only training.",
                "One measured non-update term per seed. Provisioning, tuning, transfer, additional audits and interruptions are excluded.",
                "The CU rate is a stated assumption. There is no currency conversion or cap enforcement here.",
                "Use the 4B 128-token development CPU time per task and arm. Actual lengths and host conditions may differ.",
                "Each template seed has a frozen job and the original evaluation process count per arm. Request-only time excludes repeated startup.",
                "One draw cannot estimate the within-input draw component. No scenario asserts adequate precision, feasibility or approval.",
                "The original template concerns another model and generation cap. Only its request and job counts are references."]}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sft-only", action="store_true")
    p.add_argument("--training", type=Path)
    p.add_argument("--scores", type=Path)
    p.add_argument("--diagnostics", type=Path)
    p.add_argument("--cu-per-hour", type=float)
    args = p.parse_args()
    inputs = (args.training, args.scores, args.diagnostics, args.cu_per_hour)
    if args.sft_only and all(x is None for x in inputs):
        obj = sft_floor()
    elif not args.sft_only and all(x is not None for x in inputs):
        obj = resources(read_json(args.training), read_json(args.scores), read_json(args.diagnostics), args.cu_per_hour)
    else:
        p.error("specify either --sft-only or all four timing inputs")
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(obj, out, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")
