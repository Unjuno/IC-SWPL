"""Measure input dependence of one controller before and after training, without generation."""
import argparse
import json
import os
from pathlib import Path
import time
from zipfile import ZipFile

import torch
from safetensors.torch import load_file

from src import run
from src.data import digest, read_json, write_json
from src.distribution import bounded_cast, expected, quantile
from src.precision import stratified_coordinate_indices
from tools.normal_panel import PLAN, TASKS, approved_sources, panel
from tools.verify_training_copy import restored_state, verify


def rms(x):
    return x.double().square().mean().sqrt().item()


def latent_correlations(loadings):
    """Off-diagonal correlations before the Gaussian CDF, for distinct coordinates."""
    unit = loadings / (1 + loadings.square().sum(-1, keepdim=True)).sqrt()
    n = unit.shape[0]
    edges = torch.triu_indices(n, n, 1)
    return (unit @ unit.T)[edges[0], edges[1]]


def parameters(controller, base, condition, cap, ix):
    flat, norm = controller._base_flat_and_norm(base)
    h = controller.prompt(condition.float())
    return controller._parameters_for(h, ix, flat[ix] / norm, cap)


def rounded_grid(weights, knots, cap, size):
    u = (torch.arange(size, dtype=torch.float32) + .5) / size
    delta = quantile(knots[:, None, :].expand(-1, size, -1), u.expand(len(knots), -1))
    return bounded_cast(weights[:, None], delta, cap).float()


@torch.no_grad()
def measure(controller, base, conditions, cap, coordinates=128, grid=8192):
    if (base.device.type != "cpu" or base.dtype != torch.bfloat16 or grid < 16 or grid % 2
            or not 1 < coordinates <= base.numel() or not cap > 0 or set(conditions) != set(TASKS)):
        raise ValueError("expected a CPU BF16 matrix and a fixed positive grid for both tasks")
    ix = stratified_coordinate_indices(base.shape, coordinates)
    weights = base.flatten()[ix]
    result = {"grid": grid, "flat_indices": ix.tolist(), "cap": cap, "tasks": {}}
    for task in TASKS:
        entries = conditions[task]
        if not entries or len(entries) % 2:
            raise ValueError("conditions must make complete pairs per task")
        pairs, single = [], []
        for index, (key, condition) in enumerate(entries):
            knots, b = parameters(controller, base, condition, cap, ix)
            if not torch.isfinite(knots).all() or not torch.isfinite(b).all():
                raise ValueError("nonfinite conditional parameters")
            rho = latent_correlations(b)
            values = rounded_grid(weights, knots, cap, grid)
            half = rounded_grid(weights, knots, cap, grid // 2)
            actual = values.double().mean(-1)
            rounded_mean = bounded_cast(weights, expected(knots), cap).double()
            ideal = weights.double() + expected(knots).double()
            diff = values - weights.float()[:, None]
            if diff.abs().max().item() > cap:
                raise ValueError("post-rounding perturbation cap violated")
            single.append({"id": key, "change_fraction_vs_base": diff.ne(0).double().mean().item(),
                           "perturbation_rms": rms(diff), "latent_correlation_rms": rms(rho),
                           "mean_path_gap_rms": rms(actual - rounded_mean),
                           "ideal_mean_gap_rms": rms(actual - ideal),
                           "mean_grid_refinement_rms": rms(actual - half.double().mean(-1))})
            if index % 2 == 0:
                previous = key, knots, values, rho
            else:
                prev_id, prev_knots, prev_values, prev_rho = previous
                pairs.append({"ids": [prev_id, key], "knot_rms_difference": rms(knots - prev_knots),
                              "matched_quantile_changed_fraction": values.ne(prev_values).double().mean().item(),
                              "matched_quantile_rms_difference": rms(values - prev_values),
                              "latent_correlation_rms_difference": rms(rho - prev_rho)})
        means = {k: sum(r[k] for r in rows) / len(rows)
                 for rows in (single, pairs) for k in rows[0] if k not in {"id", "ids"}}
        result["tasks"][task] = {"inputs": single, "within_task_pairs": pairs, "means": means}
    return result


def execute(a):
    if (not a.execute or not a.approval_reference.strip() or os.getenv("CUDA_VISIBLE_DEVICES") != ""
            or os.getenv("HF_HUB_OFFLINE") != "1"):
        raise ValueError("an approved offline CPU diagnostic is required")
    commit = run.require_clean_checkout()
    a.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    record = {"scope": "development_weight_diagnostics_only", "commit": commit,
              "approval_reference_sha256": digest(a.approval_reference), "deadline_seconds": 1800,
              "generated_answers": 0, "scored_answers": 0, "started_unix_seconds": time.time()}
    write_json(a.out / "status.json", {**record, "state": "running"})

    def check():
        if time.monotonic() - start >= record["deadline_seconds"]:
            raise TimeoutError("local diagnostic time exhausted")

    try:
        cfg = run.read_config(a.training / "train" / f"swpl_corr_{a.seed}" / "config.json")
        plan, rows = panel(a.data, cfg)
        if plan != read_json(PLAN):
            raise ValueError("unexpected prompt selection")
        paths = approved_sources(a.training, cfg, a.data, a.seed, commit)
        terminal = Path(paths["swpl_corr"])
        end_meta = read_json(terminal / "run.json")
        witness = verify(a.initial, a.initial.with_suffix(".manifest.json"), a.watcher_sha256, commit)
        if witness["arm"] != "swpl_corr" or witness["step"] != 0 or witness["seed"] != a.seed:
            raise ValueError("an observed initial correlated controller is required")
        with ZipFile(a.initial) as z:
            initial_meta = json.loads(z.read("run.json"))
            if (initial_meta != end_meta or json.loads(z.read("config.json")) != cfg
                    or json.loads(z.read("data_manifest.json")) != read_json(a.data / "manifest.json")):
                raise ValueError("initial and final states do not belong to the same training run")
            initial = restored_state(z.read(witness["generation"]), cfg, "swpl_corr")["controller"]
        final = load_file(terminal / "controller.safetensors", device="cpu")
        check()
        model, tokenizer, device = run.load_model(cfg, "cpu", "frozen", allow_cpu_bf16_staging=True,
            required_host_dtype="bfloat16", local_files_only=True, artifact_dir=a.out)
        base_sha = run.model_hash(model)
        if base_sha != witness["base_sha"] or base_sha != end_meta["base_sha"]:
            raise ValueError("base model mismatch")
        base = model.model.layers[cfg["layer"]].mlp.down_proj.weight.detach()
        cap = cfg["alpha"] * base.float().square().mean().sqrt().item()
        conditions = {task: [] for task in TASKS}
        for row in rows:
            prompt = run.ids_for(tokenizer, {"prompt": row["prompt"]}, device, training=False)
            conditions[row["task"]].append((row["id"], run.prompt_condition(model, prompt)))
        controller, _ = run.checkpoint_validation_components(cfg, "swpl_corr")
        results = {**record, "seed": a.seed, "base_sha": base_sha, "panel_sha256": digest(plan),
                   "initial_generation_sha256": witness["generation_sha256"],
                   "final_controller_sha256": run.file_sha(terminal / "controller.safetensors"),
                   "environment": run.environment(device),
                   "pairing": "Adjacent IDs within each task in the locked panel. No cross-task pairs.",
                   "limits": "Matched quantiles are a coupling diagnostic on selected coordinates. Latent correlations are measured before the CDF. No task-quality inference."}
        for name, state in (("initial", initial), ("terminal", final)):
            check()
            controller.load_state_dict(state, strict=True)
            results[name] = measure(controller.eval(), base, conditions, cap)
        check()
        write_json(a.out / "diagnostics.json", results)
        write_json(a.out / "status.json", {**record, "state": "complete",
                   "elapsed_seconds": time.monotonic()-start, "result_sha256": digest(results)})
    except BaseException as exc:
        write_json(a.out / "status.json", {**record, "state": "failed", "reason": str(exc),
                   "elapsed_seconds": time.monotonic()-start})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "training", "initial", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--watcher-sha256", required=True)
    parser.add_argument("--seed", type=int, choices=(101, 102, 103), required=True)
    parser.add_argument("--approval-reference", required=True)
    parser.add_argument("--execute", action="store_true")
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
