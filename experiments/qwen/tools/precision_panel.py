"""Matched arithmetic and dependence diagnostics, without generating or scoring answers."""
import argparse
from pathlib import Path
import json
import math
import os
import time
from zipfile import ZipFile

import torch

from src import run
from src.data import digest, read_json, write_json
from src.distribution import bounded_cast, copula_uniform, expected, quantile
from src.precision import stratified_coordinate_indices
from src.profiling import controller_sha
from tools.measure_conditioning import parameters, rms
from tools.normal_panel import PLAN, Q, panel
from tools.verify_training_copy import restored_state, verify

DESIGN = Q / "plans/r15-weight-diagnostics.json"


def mapped(weights, knots, cap, u):
    delta = quantile(knots[:, None, :].expand(-1, u.shape[1], -1), u)
    w = weights[:, None]
    f32 = bounded_cast(w.float(), delta, cap)
    bf = bounded_cast(w, delta, cap).float()
    if (not torch.isfinite(f32).all() or not torch.isfinite(bf).all()
            or (f32 - w.float()).abs().max() > cap or (bf - w.float()).abs().max() > cap):
        raise ArithmeticError("nonfinite or out-of-bound realization")
    return delta, f32, bf


def arithmetic(weights, knots, cap, grid):
    if (weights.dtype != torch.bfloat16 or weights.ndim != 1 or knots.shape != (weights.numel(), 9)
            or not torch.isfinite(knots).all() or not torch.isfinite(weights).all()
            or knots.dtype != torch.float32 or (knots[:, 1:] < knots[:, :-1]).any()
            or not 0 < cap or knots.abs().max() > cap or grid < 16):
        raise ValueError("invalid base, quantile knots or grid")
    w = weights.float()[:, None]
    u = (torch.arange(grid, dtype=torch.float32)+.5)/grid
    delta, fp, bf = mapped(weights, knots, cap, u.expand(len(weights), -1))
    change = fp != w
    lost = change & (bf == w)
    fallback = ((w+delta).bfloat16().float()-w).abs() > cap
    result = {"cells": fp.numel(), "fp32_changed": int(change.sum()),
              "bf16_changed": int((bf != w).sum()), "bf16_lost_when_fp32_changed": int(lost.sum()),
              "bf16_rounded_outside_cap": int(fallback.sum()), "fp32_delta_rms": rms(fp - w),
              "bf16_delta_rms": rms(bf - w), "rounded_path_difference_rms": rms(bf - fp),
              "fp32_max_abs_delta": float((fp-w).abs().max()), "bf16_max_abs_delta": float((bf-w).abs().max())}
    result["lost_fraction_given_fp32_change"] = (result["bf16_lost_when_fp32_changed"]/result["fp32_changed"]
                                                if result["fp32_changed"] else None)
    for key, base, values in (("fp32", weights.float(), fp), ("bf16", weights, bf)):
        direct = bounded_cast(base, expected(knots), cap)
        result[key+"_mean_path_gap_rms"] = rms(values.double().mean(-1)-direct.double())
    return result


def adjacent_correlation(x):
    if x.ndim != 2 or x.shape[0] % 2 or x.shape[1] < 2 or not torch.isfinite(x).all():
        raise ValueError("need complete coordinate pairs and finite observations")
    y = x.double()
    y = y - y.mean(-1, keepdim=True)
    norm = torch.linalg.vector_norm(y, dim=1)
    scale = norm[::2] * norm[1::2]
    valid = scale > 0
    rho = (y[::2]*y[1::2]).sum(-1)[valid] / scale[valid]
    return {"pairs": len(scale), "defined": int(valid.sum()),
            "correlation_rms": rms(rho) if len(rho) else None}


def dependence(weights, knots, loadings, cap, n, rng):
    if (len(weights) % 2 or n < 16 or not torch.isfinite(loadings).all()
            or loadings.ndim != 2 or loadings.shape[0] != len(weights)):
        raise ValueError("unexpected dependence probe dimensions")
    e = torch.randn(len(weights), n, generator=rng)
    g = torch.randn(n, loadings.shape[1], generator=rng)
    unit = loadings.double()/(1+loadings.double().square().sum(-1, keepdim=True)).sqrt()
    rho = (unit[::2]*unit[1::2]).sum(-1)
    result = {"analytic_latent_correlation_rms": rms(rho)}
    for mode, b in (("correlated", loadings), ("decorrelated", torch.zeros_like(loadings))):
        u = copula_uniform(e, b[:, None, :], g[None, :, :])
        _, fp, bf = mapped(weights, knots, cap, u)
        errors = torch.stack([(u <= k/8).double().mean(1) - k/8 for k in range(1, 8)])
        result[mode] = {"uniform_cdf_error_rms": rms(errors), "uniform_cdf_max_error": float(errors.abs().max()),
                        "uniform": adjacent_correlation(u), "fp32": adjacent_correlation(fp),
                        "bf16": adjacent_correlation(bf)}
    return result


def snapshot(path, receipt, cfg, commit):
    witness = verify(path, path.with_suffix(".manifest.json"), receipt["archive_sha256"], commit)
    if any(receipt[k] != v for k, v in witness.items()):
        raise ValueError("copy and verified training report disagree")
    with ZipFile(path) as bundle:
        if json.loads(bundle.read("config.json")) != cfg:
            raise ValueError("wrong training settings")
        state = restored_state(bundle.read(witness["generation"]), cfg, "swpl_corr")["controller"]
    if controller_sha(state) != receipt["controller_sha256"]:
        raise ValueError("controller hash mismatch")
    return state


def sources(a, study, cfg):
    report = read_json(a.training_report)
    previous = read_json(a.conditioning / "diagnostics.json")
    status = read_json(a.conditioning / "status.json")
    design = read_json(PLAN)
    commit = study["training_commit"]
    if (digest(report) != a.report_sha256 or report["scope"] != "R15_NORMAL_TRAINING_RESOURCES"
            or report["commit"] != commit or report["seed"] != study["seed"]
            or report["config_sha"] != digest(cfg) or report["base_sha"] != previous["base_sha"]
            or not report["notebook_audit_sha256"] or not report["archive_sha256"]
            or [r["arm"] for r in report["arms"]] != ["swpl_corr", "swpl_ind", "swpl_static", "det", "lora"]
            or status["state"] != "complete" or status["result_sha256"] != digest(previous)
            or previous["commit"] != commit or previous["seed"] != study["seed"]
            or previous["panel_sha256"] != digest(design) or study["panel_sha256"] != digest(design)
            or previous["generated_answers"] != 0 or previous["scored_answers"] != 0):
        raise ValueError("completed R15 training and matched weight diagnostic required")
    row = report["arms"][0]
    record = row["checkpoint_report"]
    first, last = record["copies"][0], record["copies"][-1]
    if (not record["terminal_copy_verified"] or record["commit"] != commit or record["seed"] != study["seed"]
            or first["step"] != 0 or last["step"] != cfg["steps"] or last["status"] != "complete"
            or first["generation_sha256"] != previous["initial_generation_sha256"]
            or row["controller_sha256"] != previous["final_controller_sha256"]):
        raise ValueError("initial and terminal receipts do not belong to the same experiment")
    return previous, {"initial": snapshot(a.initial, first, cfg, commit),
                      "terminal": snapshot(a.terminal, last, cfg, commit)}


@torch.no_grad()
def execute(a):
    if (not a.execute or not a.approval_reference.strip() or os.getenv("CUDA_VISIBLE_DEVICES") != ""
            or os.getenv("HF_HUB_OFFLINE") != "1"):
        raise ValueError("expected approved offline CPU diagnostics only")
    study = read_json(DESIGN)
    cfg = run.read_config(Q / "configs/f3.optimized.t4-r15.json")
    if run.training_code_sha() != study["training_code_sha256"]:
        raise ValueError("use the diagnostic release pinned to the original training library")
    commit = run.require_clean_checkout()
    a.out.mkdir(exist_ok=False, parents=True)
    start = time.monotonic()
    status = {"commit": commit, "scope": study["name"], "generated_answers": 0, "scored_answers": 0,
              "approval_reference_sha256": digest(a.approval_reference), "deadline_seconds": 1800,
              "training_report_sha256": a.report_sha256, "plan_sha256": digest(study)}
    write_json(a.out / "status.json", {**status, "state": "running"})

    def check_time():
        if time.monotonic() - start >= status["deadline_seconds"]:
            raise TimeoutError("CPU diagnostic deadline exceeded")

    try:
        previous, states = sources(a, study, cfg)
        design, rows = panel(a.data, cfg)
        if digest(design) != study["panel_sha256"]:
            raise ValueError("unexpected dev split")
        model, tok, device = run.load_model(cfg, "cpu", "frozen", allow_cpu_bf16_staging=True,
            required_host_dtype="bfloat16", local_files_only=True, artifact_dir=a.out)
        if run.model_hash(model) != previous["base_sha"]:
            raise ValueError("model mismatch")
        model.eval()
        base = model.model.layers[cfg["layer"]].mlp.down_proj.weight.detach()
        cap = cfg["alpha"] * base.float().square().mean().sqrt().item()
        ix = stratified_coordinate_indices(base.shape, study["coordinates"])
        weights = base.flatten()[ix]
        controller, _ = run.checkpoint_validation_components(cfg, "swpl_corr")
        controller.eval()
        result = {**status, "torch": str(torch.__version__), "threads": torch.get_num_threads(),
                  "conditioning_sha256": digest(previous), "base_sha": previous["base_sha"],
                  "cap": cap, "coordinate_indices": ix.tolist(), "results": {}}
        for stage in study["stages"]:
            prior = previous[stage]
            if (prior["grid"] != study["grid"] or prior["flat_indices"] != ix.tolist()
                    or not math.isclose(prior["cap"], cap, rel_tol=1e-9)):
                raise ValueError("unmatched numerical reference")
            reference = {item["id"]: item for task in prior["tasks"].values() for item in task["inputs"]}
            controller.load_state_dict(states[stage], strict=True)
            findings = []
            for row in rows:
                check_time()
                prompt = run.ids_for(tok, {"prompt": row["prompt"]}, device)
                h = run.prompt_condition(model, prompt)
                knots, b = parameters(controller, base, h, cap, ix)
                arith = arithmetic(weights, knots, cap, study["grid"])
                match = reference[row["id"]]
                if (abs(arith["bf16_mean_path_gap_rms"] - match["mean_path_gap_rms"]) > 1e-12
                        or arith["bf16_changed"]/arith["cells"] != match["change_fraction_vs_base"]):
                    raise ArithmeticError("rounded control does not reproduce the paired diagnostic")
                rng = run.rng_for(device, study["rng"], "numerical_dependence", row["id"])
                audit = dependence(weights, knots, b, cap, study["noise_draws"], rng)
                findings.append({"id": row["id"], "task": row["task"], "arithmetic": arith, "noise": audit})
            result["results"][stage] = findings
            print(stage, len(findings), "prompts checked", flush=True)
        check_time()
        write_json(a.out / "precision.json", result)
        write_json(a.out / "status.json", {**status, "state": "complete", "result_sha256": digest(result),
                   "elapsed_seconds": time.monotonic()-start})
    except BaseException as exc:
        write_json(a.out / "status.json", {**status, "state": "failed", "error": type(exc).__name__})
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("training-report", "conditioning", "initial", "terminal", "data", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--report-sha256", required=True)
    p.add_argument("--approval-reference", required=True)
    p.add_argument("--execute", action="store_true")
    execute(p.parse_args())
