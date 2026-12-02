"""Train-only, auditable follow-up driver.  This file never scores test data.

advance() accepts the current parameter/Adam/global-step/RNG state.  It never
restarts Adam or the sampling streams at a budget boundary.  Validation is
scheduled by the global step, so splitting an advance call preserves behavior.
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import concurrent.futures
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
LEGACY_ROOT = ROOT.parent / "icswpl_pilot_v1"
if str(LEGACY_ROOT) not in sys.path:
    sys.path.insert(0, str(LEGACY_ROOT))
import run_pilot as legacy
from core import BaseSpec, base_init
from structured_core import StructuredPerturbationModel

SPEC = BaseSpec(2, 16)
TASKS = ("quartic", "sine")
DEV_SEEDS = (100, 101, 102)
CONFIRM_SEEDS = tuple(range(200, 220))
BATCH = 64
TRAIN_DRAWS = 4
VAL_DRAWS = 16
VAL_EVERY = 100


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def source_hashes():
    return {name: file_hash(path) for name, path in {
        "structured_core.py": ROOT / "structured_core.py",
        "run_extension.py": ROOT / "run_extension.py",
        "core.py": LEGACY_ROOT / "core.py",
        "run_pilot.py": LEGACY_ROOT / "run_pilot.py",
        "PROTOCOL.md": ROOT / "PROTOCOL.md",
    }.items()}


def data_hash(data):
    hashes = {key: array_hash(value) for key, value in data.items()}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def _generator(state):
    generator = np.random.default_rng()
    generator.bit_generator.state = copy.deepcopy(state)
    return generator


def _scalar(value):
    return np.asarray(value).item()


def _validation_epsilon(state, model, data):
    if model.mode not in model.stochastic_modes:
        return None
    seed_state = state.get("validation_rng")
    generator = _generator(seed_state) if seed_state is not None else np.random.default_rng(0)
    return generator.normal(size=(len(data["x_val"]),
                                  state.get("val_draws", VAL_DRAWS), model.spec.P))


def validation(model, phi, data, epsilon):
    total = 0.
    count = 0
    for lo in range(0, len(data["x_val"]), 128):
        hi = lo + 128
        pred = model.forward(phi, data["x_val"][lo:hi],
                             None if epsilon is None else epsilon[lo:hi])
        if not np.isfinite(pred).all():
            raise FloatingPointError("Nonfinite validation predictions")
        squared = (pred - data["y_val"][lo:hi, None]) ** 2
        total += float(np.sum(squared))
        count += squared.size
    return total / count


def initial_state(model, phi, data, task="quartic", seed=100, is_base=False,
                  batch_size=BATCH, train_draws=TRAIN_DRAWS,
                  val_draws=VAL_DRAWS, validation_every=VAL_EVERY):
    """Create a complete optimizer state; canonical phi is the CURRENT vector."""
    phi = np.array(phi, dtype=np.float64, copy=True)
    if phi.shape != (model.n_params,):
        raise ValueError("Initial phi shape mismatch")
    state = {
        "phi": phi, "adam_m": np.zeros_like(phi), "adam_v": np.zeros_like(phi),
        "step": 0,
        "rng": {"minibatch": legacy.rng(task, seed, 40 if is_base else 41).bit_generator.state,
                "noise": legacy.rng(task, seed, 42).bit_generator.state},
        "validation_rng": legacy.rng(task, seed, 43).bit_generator.state,
        "batch_size": int(batch_size), "train_draws": int(train_draws),
        "val_draws": int(val_draws), "validation_every": int(validation_every),
        "initial_phi": phi.copy(), "training_seconds": 0.,
    }
    value = validation(model, phi, data, _validation_epsilon(state, model, data))
    state.update(best_phi=phi.copy(), best_val=float(value), best_step=0,
                 best_adam_m=np.zeros_like(phi), best_adam_v=np.zeros_like(phi),
                 best_rng=copy.deepcopy(state["rng"]),
                 history=np.array([[0., np.nan, value]], dtype=np.float64))
    return state


def learning_rate(step, lr_rule):
    if callable(lr_rule):
        result = float(lr_rule(int(step)))
    elif isinstance(lr_rule, (int, float)):
        result = float(lr_rule)
    elif lr_rule == "constant":
        result = .0003
    elif lr_rule == "cosine_then_constant":
        result = (.0003 + .5 * (.003 - .0003) *
                  (1. + math.cos(math.pi * (step - 1) / 3999.))) if step <= 4000 else .0003
    else:
        raise ValueError("Unsupported lr_rule")
    if not np.isfinite(result) or result < 0.:
        raise ValueError("Learning rate must be finite and nonnegative")
    return result


def advance(state, model, data, n_updates, lr_rule="constant"):
    """Advance CURRENT state in place and return it, using global Adam steps.

    Required canonical fields are phi, adam_m, adam_v, step, and
    rng={minibatch:<bit-generator-state>, noise:<bit-generator-state>}.
    Complete production states are made with initial_state/restore_state.
    Validation occurs only at multiples of validation_every, not merely because
    a call returns.  A split call is therefore numerically equivalent.
    """
    n_updates = int(n_updates)
    if n_updates < 0:
        raise ValueError("n_updates cannot be negative")
    phi, moment, variance = state["phi"], state["adam_m"], state["adam_v"]
    if any(np.shape(value) != (model.n_params,) for value in (phi, moment, variance)):
        raise ValueError("State parameter/optimizer shape mismatch")
    if not all(np.isfinite(value).all() for value in (phi, moment, variance)):
        raise FloatingPointError("Nonfinite initial optimizer state")
    if int(state["step"]) < 0:
        raise ValueError("Negative Adam step")
    minibatches = _generator(state["rng"]["minibatch"])
    noise = _generator(state["rng"]["noise"])
    epsilon_val = _validation_epsilon(state, model, data)
    if "best_phi" not in state:
        value = validation(model, phi, data, epsilon_val)
        state.update(best_phi=phi.copy(), best_val=value, best_step=int(state["step"]),
                     best_adam_m=moment.copy(), best_adam_v=variance.copy(),
                     best_rng=copy.deepcopy(state["rng"]),
                     history=np.array([[float(state["step"]), np.nan, value]]))
    history = np.asarray(state["history"], dtype=np.float64).tolist()
    batch = int(state.get("batch_size", BATCH))
    draws = int(state.get("train_draws", TRAIN_DRAWS))
    interval = int(state.get("validation_every", VAL_EVERY))
    if not 1 <= batch <= len(data["x_train"]) or draws < 1 or interval < 1:
        raise ValueError("Invalid batch, draw, or validation interval")
    frozen_before = array_hash(model.theta0)
    started = time.perf_counter()
    last = int(state["step"]) + n_updates
    for step in range(int(state["step"]) + 1, last + 1):
        indices = minibatches.choice(len(data["x_train"]), batch, replace=False)
        epsilon = noise.normal(size=(batch, draws, model.spec.P)) if model.mode in model.stochastic_modes else None
        loss, gradient = model.loss_grad(phi, data["x_train"][indices],
                                         data["y_train"][indices], epsilon)
        if not np.isfinite(loss) or not np.isfinite(gradient).all():
            raise FloatingPointError("Nonfinite loss/gradient")
        norm = np.linalg.norm(gradient)
        if norm > 5.:
            gradient *= 5. / norm
        moment *= .9
        moment += .1 * gradient
        variance *= .999
        variance += .001 * gradient * gradient
        lr = learning_rate(step, lr_rule)
        phi -= lr * (moment / (1. - .9 ** step)) / (np.sqrt(variance / (1. - .999 ** step)) + 1e-8)
        if not np.isfinite(phi).all():
            raise FloatingPointError("Nonfinite updated parameters")
        state["step"] = step
        if step % interval == 0:
            value = validation(model, phi, data, epsilon_val)
            history.append([float(step), float(loss), float(value)])
            if value < state["best_val"]:
                state.update(best_phi=phi.copy(), best_val=float(value), best_step=step,
                             best_adam_m=moment.copy(), best_adam_v=variance.copy(),
                             best_rng={"minibatch": copy.deepcopy(minibatches.bit_generator.state),
                                       "noise": copy.deepcopy(noise.bit_generator.state)})
    state["rng"] = {"minibatch": copy.deepcopy(minibatches.bit_generator.state),
                    "noise": copy.deepcopy(noise.bit_generator.state)}
    state["history"] = np.asarray(history, dtype=np.float64)
    state["training_seconds"] = float(state.get("training_seconds", 0.)) + time.perf_counter() - started
    if array_hash(model.theta0) != frozen_before:
        raise AssertionError("Frozen anchor mutated")
    return state


def restore_state(checkpoint, task=None, seed=None):
    """Restore v1 or extension checkpoint into canonical CURRENT state."""
    if isinstance(checkpoint, (str, Path)):
        with np.load(checkpoint, allow_pickle=False) as source:
            checkpoint = {key: source[key].copy() for key in source.files}
    task = str(_scalar(checkpoint["task"])) if task is None and "task" in checkpoint else task
    seed = int(_scalar(checkpoint["seed"])) if seed is None and "seed" in checkpoint else seed
    if task is None or seed is None:
        raise ValueError("Legacy checkpoints require explicit task and seed")
    step = int(_scalar(checkpoint["step"])) if "step" in checkpoint else int(np.max(checkpoint["history"][:, 0]))
    validation_rng = (json.loads(str(_scalar(checkpoint["validation_rng"]))) if "validation_rng" in checkpoint
                      else legacy.rng(task, seed, 43).bit_generator.state)
    state = {
        "phi": checkpoint["final_phi"].copy(),
        "adam_m": checkpoint["adam_m"].copy(), "adam_v": checkpoint["adam_v"].copy(),
        "step": step, "rng": json.loads(str(_scalar(checkpoint["final_rng"]))),
        "validation_rng": validation_rng,
        "initial_phi": checkpoint["initial_phi"].copy(),
        "best_phi": checkpoint["phi"].copy(),
        "best_val": float(_scalar(checkpoint["best_val"])),
        "best_step": int(_scalar(checkpoint["best_step"])),
        "best_adam_m": checkpoint["best_adam_m"].copy(),
        "best_adam_v": checkpoint["best_adam_v"].copy(),
        "best_rng": json.loads(str(_scalar(checkpoint["best_rng"]))),
        "history": checkpoint["history"].copy(),
        "training_seconds": float(_scalar(checkpoint.get("training_seconds", 0.))),
    }
    for name, default in (("batch_size", BATCH), ("train_draws", TRAIN_DRAWS),
                          ("val_draws", VAL_DRAWS), ("validation_every", VAL_EVERY)):
        state[name] = int(_scalar(checkpoint.get(name, default)))
    return state


def _model_from_payload(checkpoint):
    metadata = json.loads(str(_scalar(checkpoint["model_metadata"])))
    spec = BaseSpec(int(metadata["d"]), int(metadata["m"]))
    basis = checkpoint.get("basis_Q", checkpoint.get("Q"))
    if basis is not None and basis.size == 0:
        basis = None
    return StructuredPerturbationModel(
        spec, checkpoint["theta0"], mode=metadata["mode"],
        structure=metadata.get("structure", "full"), rank=metadata.get("rank", 0),
        basis_seed=metadata.get("basis_seed"), basis_Q=basis,
        caps_override=checkpoint.get("caps"), kappa=metadata["kappa"],
        init_scale=metadata["init_scale"], hgen=metadata["hgen"], hdet=metadata["hdet"])


def load_checkpoint(path):
    """Return (model, canonical CURRENT state, raw checkpoint dictionary)."""
    with np.load(path, allow_pickle=False) as source:
        checkpoint = {key: source[key].copy() for key in source.files}
    model = _model_from_payload(checkpoint)
    task = str(_scalar(checkpoint["task"]))
    seed = int(_scalar(checkpoint["seed"]))
    return model, restore_state(checkpoint, task, seed), checkpoint


def load_model(path):
    """Return (model, SELECTED phi, raw checkpoint dictionary) for evaluation."""
    model, state, checkpoint = load_checkpoint(path)
    return model, state["best_phi"].copy(), checkpoint


def save_checkpoint(path, model, state, data=None, metadata=None, **extra):
    """Save current + selected state. Required provenance is supplied by driver."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    info = dict(metadata or {})
    info.update(extra)
    payload = {
        "phi": state["best_phi"], "final_phi": state["phi"],
        "initial_phi": state["initial_phi"], "theta0": model.theta0,
        "caps": model.caps, "basis_Q": model.basis_Q, "Q": model.basis_Q,
        "adam_m": state["adam_m"], "adam_v": state["adam_v"],
        "best_adam_m": state["best_adam_m"], "best_adam_v": state["best_adam_v"],
        "history": state["history"], "step": np.array(state["step"]),
        "best_step": np.array(state["best_step"]), "best_val": np.array(state["best_val"]),
        "final_rng": np.array(json.dumps(state["rng"], sort_keys=True)),
        "best_rng": np.array(json.dumps(state["best_rng"], sort_keys=True)),
        "validation_rng": np.array(json.dumps(state["validation_rng"], sort_keys=True)),
        "model_metadata": np.array(json.dumps(model.metadata(), sort_keys=True)),
        "source_hashes": np.array(json.dumps(source_hashes(), sort_keys=True)),
        "training_seconds": np.array(state["training_seconds"]),
        "frozen_hash": np.array(array_hash(model.theta0)),
        "final_frozen_hash": np.array(array_hash(model.theta0)),
        "mode": np.array(info.get("mode", model.mode)),
        "schema_version": np.array(1),
    }
    for key in ("batch_size", "train_draws", "val_draws", "validation_every"):
        payload[key] = np.array(state[key])
    if data is not None:
        payload["data_fingerprint_sha256"] = np.array(data_hash(data))
    for key, value in info.items():
        payload[key] = np.asarray(value) if not isinstance(value, dict) else np.array(json.dumps(value, sort_keys=True))
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as output:
        np.savez_compressed(output, **payload)
    temporary.replace(path)
    return payload


def _legacy_payload(task, seed, label):
    folder = LEGACY_ROOT / "results" / f"{task}_{seed}"
    filename = "B.npz" if label == "B" else legacy.ident(label, .1 if label == "C" else .5, .2) + ".npz"
    path = folder / filename
    with np.load(path, allow_pickle=False) as source:
        checkpoint = {key: source[key].copy() for key in source.files}
    for key, source in (("core_sha256", LEGACY_ROOT / "core.py"),
                        ("driver_sha256", LEGACY_ROOT / "run_pilot.py"),
                        ("protocol_sha256", LEGACY_ROOT / "EXECUTION_PROTOCOL.md")):
        if str(_scalar(checkpoint[key])) != file_hash(source):
            raise RuntimeError("Legacy source hash mismatch")
    return path, checkpoint


def _load_data(stage, task, seed):
    folder = ROOT / "results" / stage / f"{task}_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if stage == "confirmation":
        data = legacy.dataset(task, seed)
    else:
        with np.load(LEGACY_ROOT / "results" / f"{task}_{seed}" / "data.npz", allow_pickle=False) as saved:
            data = {key: saved[key].copy() for key in saved.files}
    path = folder / "data.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            prior = {key: saved[key] for key in saved.files}
        if data_hash(prior) != data_hash(data):
            raise RuntimeError("Existing data file differs")
    else:
        np.savez_compressed(path, **data)
    return folder, data


def _check_existing(path, model, data, info):
    with np.load(path, allow_pickle=False) as source:
        checkpoint = {key: source[key].copy() for key in source.files}
    if json.loads(str(_scalar(checkpoint["source_hashes"]))) != source_hashes():
        raise RuntimeError(f"Stale sources: {path}")
    if str(_scalar(checkpoint["data_fingerprint_sha256"])) != data_hash(data):
        raise RuntimeError(f"Stale data: {path}")
    if json.loads(str(_scalar(checkpoint["model_metadata"]))) != model.metadata():
        raise RuntimeError(f"Model metadata differs: {path}")
    for name, expected in (("theta0", model.theta0), ("caps", model.caps),
                           ("basis_Q", model.basis_Q)):
        if not np.array_equal(checkpoint[name], expected):
            raise RuntimeError(f"Frozen model data differs: {path}: {name}")
    for name in ("phi", "final_phi", "initial_phi", "adam_m", "adam_v", "best_adam_m", "best_adam_v"):
        if checkpoint[name].shape != (model.n_params,) or not np.isfinite(checkpoint[name]).all():
            raise RuntimeError(f"Invalid saved shape/value: {path}: {name}")
    for name, expected in info.items():
        if name not in checkpoint or not np.array_equal(checkpoint[name], np.asarray(expected)):
            raise RuntimeError(f"Checkpoint provenance mismatch: {path}: {name}")
    return checkpoint


def _row(path, model, state, info, folder):
    return {"path": str(path.relative_to(ROOT)), "data_path": str((folder / "data.npz").relative_to(ROOT)),
            "stage": info["stage"], "task": info["task"], "seed": info["seed"],
            "label": info["label"], "mode": info["mode"],
            "structure": model.structure, "rank": model.rank,
            "step": int(state["step"]), "best_step": int(state["best_step"]),
            "best_val": float(state["best_val"]),
            "trainable_params": model.n_params,
            "fixed_params": int(model.basis_Q.size),
            "stored_params": model.metadata()["stored_parameters"],
            "sha256": file_hash(path), "training_seconds": float(state["training_seconds"])}


def _fit_budgets(folder, model, state, data, info, budgets, lr_rule):
    rows = []
    for budget in budgets:
        path = folder / f"{info['label']}_budget{budget:05d}.npz"
        current_info = dict(info, target_budget=int(budget))
        if path.exists():
            checkpoint = _check_existing(path, model, data, current_info)
            state = restore_state(checkpoint)
            if state["step"] != budget:
                raise RuntimeError("Saved global step does not equal target budget")
        else:
            if state["step"] > budget:
                raise RuntimeError("Cannot reverse optimizer state to earlier budget")
            advance(state, model, data, budget - state["step"], lr_rule)
            save_checkpoint(path, model, state, data, current_info)
        rows.append(_row(path, model, state, current_info, folder))
        print(json.dumps({"kind": "checkpoint_complete", **{k: rows[-1][k] for k in
                         ("stage", "task", "seed", "label", "step", "best_step", "best_val")}}), flush=True)
    return rows, state


def _weak(task, seed):
    path, checkpoint = _legacy_payload(task, seed, "B")
    return checkpoint["phi"].copy(), file_hash(path)


def _new_model(theta0, mode, structure="full", rank=0, task="quartic", seed=100, caps=None):
    basis_seed = [20261202, legacy.TASKS.index(task), int(seed), 91, int(rank)] if rank else None
    return StructuredPerturbationModel(SPEC, theta0, mode, structure=structure,
                                      rank=rank, basis_seed=basis_seed,
                                      caps_override=caps, kappa=.5, init_scale=.2)


def run_group(stage, task, seed):
    with threadpool_limits(limits=1):
        folder, data = _load_data(stage, task, seed)
        rows = []
        info_base = {"stage": stage, "task": task, "seed": int(seed)}
        if stage == "continuation":
            weak, _ = _weak(task, seed)
            for mode in ("B", "S0", "S", "D", "C"):
                source_path, checkpoint = _legacy_payload(task, seed, mode)
                if str(_scalar(checkpoint["data_fingerprint_sha256"])) != data_hash(data):
                    raise RuntimeError("Legacy checkpoint data mismatch")
                model = _model_from_payload(checkpoint)
                state = restore_state(checkpoint, task, seed)
                label = "B" if mode == "B" else f"{mode}_full"
                info = dict(info_base, mode=mode, label=label, weak_theta0=weak,
                            source_checkpoint_sha256=file_hash(source_path),
                            source_checkpoint_path=str(source_path.relative_to(ROOT.parent)),
                            original_training_seconds=float(state["training_seconds"]))
                result, _ = _fit_budgets(folder, model, state, data, info, (8000, 16000), "constant")
                rows.extend(result)
        elif stage == "strong":
            weak, weak_sha = _weak(task, seed)
            source = ROOT / "results" / "continuation" / f"{task}_{seed}" / "B_budget16000.npz"
            _, _, anchor_payload = load_checkpoint(source)
            if json.loads(str(_scalar(anchor_payload["source_hashes"]))) != source_hashes():
                raise RuntimeError("Strong anchor generated by different sources")
            if str(_scalar(anchor_payload["data_fingerprint_sha256"])) != data_hash(data):
                raise RuntimeError("Strong anchor data differs")
            strong = anchor_payload["phi"].copy()
            caps = _new_model(weak, "S0").caps
            for mode in ("S0", "S", "D", "C"):
                model = _new_model(strong, mode, caps=caps)
                initial = model.init(legacy.rng(task, seed, 21))
                state = initial_state(model, initial, data, task, seed)
                info = dict(info_base, mode=mode, label=f"{mode}_full", weak_theta0=weak,
                            source_checkpoint_sha256=file_hash(source), weak_checkpoint_sha256=weak_sha,
                            source_checkpoint_path=str(source.relative_to(ROOT.parent)),
                            original_training_seconds=0.)
                result, _ = _fit_budgets(folder, model, state, data, info, (4000,), "cosine_then_constant")
                rows.extend(result)
        elif stage == "structure":
            weak, weak_sha = _weak(task, seed)
            for mode in ("S0", "S"):
                for structure, rank, suffix in (("independent", 0, "independent"),
                                                 ("rank_update", 4, "rank4"),
                                                 ("rank_update", 8, "rank8")):
                    model = _new_model(weak, mode, structure, rank, task, seed)
                    initial = model.init(legacy.rng(task, seed, 21))
                    state = initial_state(model, initial, data, task, seed)
                    info = dict(info_base, mode=mode, label=f"{mode}_{suffix}", weak_theta0=weak,
                                source_checkpoint_sha256=weak_sha,
                                source_checkpoint_path=f"icswpl_pilot_v1/results/{task}_{seed}/B.npz",
                                original_training_seconds=0.)
                    result, _ = _fit_budgets(folder, model, state, data, info, (4000, 8000), "cosine_then_constant")
                    rows.extend(result)
        elif stage == "confirmation":
            initial = base_init(SPEC, legacy.rng(task, seed, 20))
            base_model = _new_model(initial, "C")
            state = initial_state(base_model, initial, data, task, seed, is_base=True)
            info = dict(info_base, mode="B", label="B", weak_theta0=initial,
                        source_checkpoint_sha256="new_independent_base", source_checkpoint_path="",
                        original_training_seconds=0.)
            result, base_state = _fit_budgets(folder, base_model, state, data, info, (4000,), "cosine_then_constant")
            rows.extend(result)
            weak = base_state["best_phi"].copy()
            weak_path = folder / "B_budget04000.npz"
            for mode in ("S0", "S", "D", "C"):
                model = _new_model(weak, mode)
                initial = model.init(legacy.rng(task, seed, 21))
                state = initial_state(model, initial, data, task, seed)
                info = dict(info_base, mode=mode, label=f"{mode}_full", weak_theta0=weak,
                            source_checkpoint_sha256=file_hash(weak_path),
                            source_checkpoint_path=str(weak_path.relative_to(ROOT.parent)),
                            original_training_seconds=0.)
                result, _ = _fit_budgets(folder, model, state, data, info, (4000,), "cosine_then_constant")
                rows.extend(result)
        else:
            raise ValueError(stage)
        return rows


def write_manifest(stage, rows, errors, elapsed, workers):
    expected_trajectories = {"continuation": 30, "strong": 24, "structure": 36, "confirmation": 200}[stage]
    expected_checkpoints = {"continuation": 60, "strong": 24, "structure": 72, "confirmation": 200}[stage]
    rows = sorted(rows, key=lambda row: (row["task"], row["seed"], row["label"], row["step"]))
    trajectories = {(row["task"], row["seed"], row["label"]) for row in rows}
    complete = len(rows) == expected_checkpoints and len(trajectories) == expected_trajectories and not errors
    manifest = {"stage": stage, "trajectory_count": len(trajectories),
                "expected_trajectories": expected_trajectories,
                "checkpoint_count": len(rows), "expected_checkpoints": expected_checkpoints,
                "complete": complete, "errors": errors, "rows": rows,
                "wall_seconds": elapsed, "workers": workers,
                "source_hashes": source_hashes(),
                "scope": "train and validation only; no test scoring in this driver"}
    destination = ROOT / "manifests"
    destination.mkdir(exist_ok=True)
    temporary = destination / f"{stage}.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(destination / f"{stage}.json")
    if rows:
        temporary = destination / f"{stage}.csv.tmp"
        with temporary.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(destination / f"{stage}.csv")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("continuation", "strong", "structure", "confirmation"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    gate = ROOT / "checks" / "implementation_acceptance.json"
    verdict = json.loads(gate.read_text())
    if not verdict.get("passed") or verdict.get("sources") != source_hashes():
        raise RuntimeError("Independent acceptance gate missing, failed, or stale")
    seeds = CONFIRM_SEEDS if args.stage == "confirmation" else DEV_SEEDS
    rows, errors = [], []
    started = time.perf_counter()
    write_manifest(args.stage, rows, errors, 0., args.workers)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_group, args.stage, task, seed): (task, seed)
                   for task in TASKS for seed in seeds}
        for future in concurrent.futures.as_completed(futures):
            task, seed = futures[future]
            try:
                rows.extend(future.result())
            except Exception as error:
                errors.append({"task": task, "seed": seed, "error": repr(error)})
            write_manifest(args.stage, rows, errors, time.perf_counter() - started, args.workers)
    manifest = write_manifest(args.stage, rows, errors, time.perf_counter() - started, args.workers)
    print(json.dumps({key: value for key, value in manifest.items() if key != "rows"}), flush=True)
    if not manifest["complete"]:
        raise RuntimeError("Stage did not complete all prespecified trajectories")


if __name__ == "__main__":
    main()
