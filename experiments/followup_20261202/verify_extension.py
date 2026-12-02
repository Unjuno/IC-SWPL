"""Independent acceptance checks for the IC-SWPL follow-up experiment.

This verifier owns only this module and files under checks/.  The old core and
driver are never edited.  Optimizer reconstruction below deliberately does not
call the training driver's update routine: gradients are supplied by the model,
while minibatch/noise draws, clipping, moments and bias correction are rebuilt.
This checks continuation semantics; it is not a second derivation of gradients.
Gradient and independent prediction checks are added for each new model family.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
from typing import Callable, Any

import numpy as np


ROOT = Path(__file__).resolve().parent
OLD_ROOT = ROOT.parent / "icswpl_pilot_v1"


def digest_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_old_final_state(path: Path) -> dict[str, Any]:
    """Normalize the FINAL old state, not its validation-selected parameters.

    Canonical fields for adapter-based production checks:
    phi, adam_m, adam_v: separate float64 arrays;
    step: total update count (used in Adam bias correction);
    rng: dictionary with NumPy minibatch and noise bit-generator states.
    """
    with np.load(path, allow_pickle=False) as saved:
        history = np.asarray(saved["history"], dtype=float)
        step = int(history[-1, 0])
        if step != history[-1, 0]:
            raise ValueError("Nonintegral final step")
        return {
            "phi": saved["final_phi"].copy(),
            "adam_m": saved["adam_m"].copy(),
            "adam_v": saved["adam_v"].copy(),
            "step": step,
            "rng": json.loads(str(saved["final_rng"])),
        }


def clone_state(state: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(state)


def state_roundtrip(state: dict[str, Any], path: Path) -> dict[str, Any]:
    """Serialize all fields needed to continue optimization, then reload them."""
    arrays = {"array__" + key: value for key, value in state.items()
              if isinstance(value, np.ndarray)}
    other = {key: value for key, value in state.items() if not isinstance(value, np.ndarray)}
    def encode(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(type(value).__name__)
    arrays["_state_json"] = np.array(json.dumps(other, sort_keys=True, default=encode))
    np.savez_compressed(path, **arrays)
    with np.load(path, allow_pickle=False) as saved:
        restored = json.loads(str(saved["_state_json"]))
        restored.update({key.removeprefix("array__"): saved[key].copy()
                         for key in saved.files if key.startswith("array__")})
        return restored


def reference_adam_steps(
    model: Any,
    state: dict[str, Any],
    data: dict[str, np.ndarray],
    updates: int,
    learning_rate: Callable[[int], float],
    batch: int = 64,
    train_draws: int = 4,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Independent Adam/RNG reconstruction for old and API-compatible models.

    `learning_rate` takes the *global* update number after incrementing step.
    A production continuation adapter must normalize its output to the same
    canonical state representation before compare_states is called.
    """
    if updates < 0 or batch > len(data["x_train"]):
        raise ValueError("Invalid update count or batch")
    result = clone_state(state)
    p = result["phi"]
    first_moment = result["adam_m"]
    second_moment = result["adam_v"]
    minibatch_rng = np.random.default_rng()
    minibatch_rng.bit_generator.state = copy.deepcopy(result["rng"]["minibatch"])
    noise_rng = np.random.default_rng()
    noise_rng.bit_generator.state = copy.deepcopy(result["rng"]["noise"])
    stochastic = model.mode in model.stochastic_modes
    noise_width = getattr(model, "noise_dim", model.spec.P)
    events = []
    for _ in range(updates):
        step = result["step"] + 1
        indices = minibatch_rng.choice(len(data["x_train"]), batch, replace=False)
        noise = (noise_rng.normal(size=(batch, train_draws, noise_width))
                 if stochastic else None)
        loss, gradient = model.loss_grad(
            p, data["x_train"][indices], data["y_train"][indices], noise
        )
        gradient = np.asarray(gradient, dtype=np.float64).copy()
        if not np.isfinite(loss) or not np.isfinite(gradient).all():
            raise FloatingPointError("Nonfinite independent optimizer step")
        norm = float(np.sqrt(np.sum(gradient * gradient)))
        if norm > 5.0:
            gradient *= 5.0 / norm
        first_moment *= 0.9
        first_moment += 0.1 * gradient
        second_moment *= 0.999
        second_moment += 0.001 * gradient * gradient
        corrected_first = first_moment / (1.0 - 0.9 ** step)
        corrected_second = second_moment / (1.0 - 0.999 ** step)
        lr = float(learning_rate(step))
        if not np.isfinite(lr) or lr < 0:
            raise ValueError("Invalid learning rate")
        p -= lr * corrected_first / (np.sqrt(corrected_second) + 1e-8)
        result["step"] = step
        events.append({
            "step": step,
            "loss": float(loss),
            "learning_rate": lr,
            "minibatch_sha256": digest_array(indices),
            "noise_sha256": None if noise is None else digest_array(noise),
        })
    result["rng"] = {
        "minibatch": copy.deepcopy(minibatch_rng.bit_generator.state),
        "noise": copy.deepcopy(noise_rng.bit_generator.state),
    }
    return result, events


def compare_states(a: dict[str, Any], b: dict[str, Any], atol: float = 1e-11) -> dict[str, Any]:
    errors = {key: float(np.max(np.abs(np.asarray(a[key]) - np.asarray(b[key])), initial=0.0))
              for key in ("phi", "adam_m", "adam_v")}
    finite = all(np.isfinite(a[key]).all() and np.isfinite(b[key]).all()
                 for key in ("phi", "adam_m", "adam_v"))
    step_equal = int(a["step"]) == int(b["step"])
    rng_equal = json.dumps(a["rng"], sort_keys=True) == json.dumps(b["rng"], sort_keys=True)
    return {
        "passed": bool(finite and step_equal and rng_equal and max(errors.values()) <= atol),
        "array_max_abs_errors": errors,
        "step_equal": step_equal,
        "rng_equal": rng_equal,
        "all_finite": bool(finite),
        "atol": atol,
    }


def verify_restart_equivalence(
    production_advance: Callable[[dict[str, Any], int], dict[str, Any]],
    initial: dict[str, Any],
    split: tuple[int, int],
    roundtrip_file: Path,
) -> dict[str, Any]:
    """Check true production updates with a disk serialization boundary.

    This function must receive the actual production update adapter. Calling it
    with reference_adam_steps alone would only test the reference and cannot be
    reported as verifying the training driver's continuation implementation.
    """
    first, second = split
    uninterrupted = production_advance(clone_state(initial), first + second)
    before_save = production_advance(clone_state(initial), first)
    restored = state_roundtrip(before_save, roundtrip_file)
    resumed = production_advance(restored, second)
    result = compare_states(uninterrupted, resumed)
    selection_equal = {}
    for key in ("best_phi", "best_val", "best_step", "history"):
        if key in uninterrupted or key in resumed:
            selection_equal[key] = (key in uninterrupted and key in resumed and
                                    np.array_equal(np.asarray(uninterrupted[key]),
                                                   np.asarray(resumed[key]), equal_nan=True))
    if "validation_rng" in uninterrupted or "validation_rng" in resumed:
        selection_equal["validation_rng"] = (
            uninterrupted.get("validation_rng") == resumed.get("validation_rng"))
    result["selection_metadata_equal"] = selection_equal
    result["passed"] = result["passed"] and all(selection_equal.values())
    result.update({"updates_before_save": first, "updates_after_save": second,
                   "starting_global_step": int(initial["step"])})
    return result


def paired_difference_summary(loss_a: np.ndarray, loss_b: np.ndarray) -> dict[str, Any]:
    """Loss arrays are [inputs, repeats]; uncertainty is conditional on inputs.

    Differences are formed BEFORE reduction. The repetition mean difference
    standard error is not confused with an input-sampling standard error.
    """
    loss_a = np.asarray(loss_a, dtype=np.float64)
    loss_b = np.asarray(loss_b, dtype=np.float64)
    if loss_a.shape != loss_b.shape or loss_a.ndim != 2:
        raise ValueError("Paired loss arrays must share [inputs,repeats] shape")
    if not np.isfinite(loss_a).all() or not np.isfinite(loss_b).all():
        raise FloatingPointError("Nonfinite paired losses")
    difference = loss_a - loss_b
    repeat_means = difference.mean(axis=0)
    repeats = len(repeat_means)
    se = float(repeat_means.std(ddof=1) / np.sqrt(repeats)) if repeats > 1 else None
    return {
        "mean_difference": float(repeat_means.mean()),
        "conditional_mc_se": se,
        "repeats": repeats,
        "inputs": len(loss_a),
        "direction": "loss_a minus loss_b; negative favors a",
    }


def independent_structured_unpack(meta: dict[str, Any], phi: np.ndarray) -> dict[str, np.ndarray]:
    """Reconstruct the documented order without reading the model's layout."""
    d, m = int(meta["d"]), int(meta["m"])
    p = m * (d + 2) + 1
    mode = meta["mode"]
    structure = meta.get("structure", "full")
    heads = 2 if mode == "S0" else 4
    h = int(meta["hgen"])
    pos = 0
    values = {}

    def take(name, shape):
        nonlocal pos
        size = math.prod(shape)
        values[name] = np.asarray(phi[pos:pos + size], dtype=np.float64).reshape(shape)
        pos += size

    take("w1", (d, h))
    take("b1", (h,))
    take("w2", (h, p * heads))
    take("b2", (p * heads,))
    if structure == "full":
        take("L", (d + 1, p * (p - 1) // 2))
    elif structure == "rank_update":
        take("F", (d + 1, p, int(meta["rank"])))
    elif structure != "independent":
        raise ValueError(f"Unknown structure {structure}")
    if pos != len(phi):
        raise ValueError(f"Expected {pos} structured coefficients, got {len(phi)}")
    return values


def independent_structured_caps(meta: dict[str, Any], theta0: np.ndarray) -> np.ndarray:
    d, m = int(meta["d"]), int(meta["m"])
    cut = m * (d + 1)
    hidden_rms = math.sqrt(sum(float(v) ** 2 for v in theta0[:cut]) / cut)
    output_rms = math.sqrt(sum(float(v) ** 2 for v in theta0[cut:]) / (m + 1))
    return np.array([float(meta["kappa"]) * max(hidden_rms, 0.001)] * cut +
                    [float(meta["kappa"]) * max(output_rms, 0.001)] * (m + 1))


def independent_structured_forward(
    meta: dict[str, Any], theta0: np.ndarray, phi: np.ndarray, x: np.ndarray,
    eps: np.ndarray, basis_Q: np.ndarray | None = None,
    context: np.ndarray | None = None, caps_override: np.ndarray | None = None,
    mean_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Reference all-layer prediction; does not call core functions.

    Q is a published fixed input to the family, not a learned coefficient.
    rank_update uses diag(a) + F(x) Q.T, including its covariance cross terms.
    """
    d, m = int(meta["d"]), int(meta["m"])
    p = m * (d + 2) + 1
    mode = meta["mode"]
    structure = meta.get("structure", "full")
    values = independent_structured_unpack(meta, phi)
    caps = (independent_structured_caps(meta, theta0) if caps_override is None
            else np.asarray(caps_override, dtype=np.float64))
    context = np.asarray(x if context is None else context, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    batch = len(x)
    heads = 2 if mode == "S0" else 4
    mu = np.zeros((batch, p))
    amplitude = np.zeros((batch, p))
    matrices = np.zeros((batch, p, p))
    for b in range(batch):
        hidden = np.tanh(context[b] @ values["w1"] + values["b1"])
        raw = (hidden @ values["w2"] + values["b2"]).reshape(p, heads)
        if mode == "S0":
            amplitude[b] = caps * np.exp(-np.logaddexp(0.0, -raw[:, 0]))
            diagonal = np.logaddexp(0.0, raw[:, 1])
        elif mode == "S":
            probs = np.exp(raw[:, :3] - np.max(raw[:, :3], axis=1, keepdims=True))
            probs /= np.sum(probs, axis=1, keepdims=True)
            mu[b] = caps * (probs[:, 0] - probs[:, 1])
            amplitude[b] = caps * probs[:, 2]
            diagonal = np.logaddexp(0.0, raw[:, 3])
        else:
            raise ValueError("Structured reference supports S0/S")
        matrices[b, np.arange(p), np.arange(p)] = diagonal
        if structure == "full":
            cursor = 0
            for row in range(1, p):
                for col in range(row):
                    coefficient = float(values["L"][0, cursor])
                    for coordinate in range(d):
                        coefficient += context[b, coordinate] * values["L"][coordinate + 1, cursor]
                    matrices[b, row, col] = coefficient
                    cursor += 1
        elif structure == "rank_update":
            rank = int(meta["rank"])
            if basis_Q is None or np.asarray(basis_Q).shape != (p, rank):
                raise ValueError("Missing or incorrectly shaped fixed basis")
            for row in range(p):
                factor = values["F"][0, row].copy()
                for coordinate in range(d):
                    factor += context[b, coordinate] * values["F"][coordinate + 1, row]
                for col in range(p):
                    matrices[b, row, col] += float(np.dot(factor, basis_Q[col]))
    if mean_only:
        delta = mu[:, None, :]
    else:
        eps = np.asarray(eps, dtype=np.float64)
        if eps.shape[0] != batch or eps.shape[2] != p:
            raise ValueError("Expected explicit noise [batch,repeats,P]")
        latent = np.zeros_like(eps)
        for row in range(p):
            latent[:, :, row] = np.sum(eps * matrices[:, None, row, :], axis=2)
        delta = mu[:, None, :] + amplitude[:, None, :] * np.tanh(latent)
    effective = theta0[None, None, :] + delta
    pred = effective[:, :, -1].copy()
    for unit in range(m):
        activation = effective[:, :, m * d + unit].copy()
        for coordinate in range(d):
            activation += effective[:, :, unit * d + coordinate] * x[:, None, coordinate]
        pred += np.tanh(activation) * effective[:, :, m * (d + 1) + unit]
    return pred, delta, {"mu": mu, "s": amplitude, "A": matrices, "caps": caps}


def independent_base_hessian(theta: np.ndarray, x: np.ndarray, y: np.ndarray, d=2, m=16):
    """Analytic squared-loss Hessian, independent of core gradient and FD code."""
    n = len(x)
    p = m * (d + 2) + 1
    hidden = np.empty((n, m))
    pred = np.full(n, float(theta[-1]))
    jacobian = np.zeros((n, p))
    jacobian[:, -1] = 1.0
    augmented = np.column_stack((x, np.ones(n)))
    activation_indices = []
    for unit in range(m):
        indices = list(range(unit * d, (unit + 1) * d)) + [m * d + unit]
        activation_indices.append(indices)
        activation = augmented @ theta[indices]
        hidden[:, unit] = np.tanh(activation)
        readout = m * (d + 1) + unit
        pred += theta[readout] * hidden[:, unit]
        jacobian[:, indices] = theta[readout] * (1.0 - hidden[:, unit] ** 2)[:, None] * augmented
        jacobian[:, readout] = hidden[:, unit]
    error = pred - y
    hessian = 2.0 * (jacobian.T @ jacobian) / n
    for unit, indices in enumerate(activation_indices):
        readout = m * (d + 1) + unit
        sech2 = 1.0 - hidden[:, unit] ** 2
        second_activation = -4.0 * error * theta[readout] * hidden[:, unit] * sech2
        hessian[np.ix_(indices, indices)] += augmented.T @ (second_activation[:, None] * augmented) / n
        cross = np.sum((2.0 * error * sech2)[:, None] * augmented, axis=0) / n
        hessian[indices, readout] += cross
        hessian[readout, indices] += cross
    gradient = 2.0 * jacobian.T @ error / n
    return hessian, gradient, pred


def audit_mechanism(out: Path = ROOT / "checks") -> dict[str, Any]:
    """Recheck the shrinkage observation and Hessians by independent formulas."""
    import pandas as pd
    spec = importlib.util.spec_from_file_location("prior_independent_verifier", OLD_ROOT / "verify.py")
    old_verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old_verifier)
    started = time.perf_counter()
    rows = []
    direct_items = 0
    max_prediction_stat_error = 0.0
    # The most consequential observation: learned S0 at cap .5, shrunk to .1.
    for seed in (100, 101, 102):
        folder = OLD_ROOT / "results" / f"quartic_{seed}"
        with np.load(folder / "S0_cap0.50_init0.20.npz", allow_pickle=False) as old:
            meta = json.loads(str(old["model_metadata"]))
            theta0, phi = old["theta0"].copy(), old["phi"].copy()
        with np.load(folder / "data.npz", allow_pickle=False) as data:
            x, y = data["x_val"].copy(), data["y_val"].copy()
        draws = 128
        rng = np.random.default_rng(np.random.SeedSequence([20261202, 0, seed, 1, 7200]))
        predictions = np.empty((len(x), draws))
        for lo in range(0, len(x), 32):
            hi = min(lo + 32, len(x))
            noise = rng.normal(size=(hi - lo, draws, 65))
            _, original_delta, _ = old_verifier.independent_forward_batched(meta, theta0, phi, x[lo:hi], noise)
            effective = theta0[None, None, :] + 0.1 * original_delta
            pred = effective[:, :, -1].copy()
            for unit in range(16):
                activation = effective[:, :, 32 + unit].copy()
                for coordinate in range(2):
                    activation += effective[:, :, unit * 2 + coordinate] * x[lo:hi, None, coordinate]
                pred += np.tanh(activation) * effective[:, :, 48 + unit]
            predictions[lo:hi] = pred
        loss = (predictions - y[:, None]) ** 2
        with np.load(ROOT / "mechanism/arrays" / f"quartic_{seed}_S0_cap0.50_selected_val.npz", allow_pickle=False) as saved:
            index = int(np.flatnonzero(saved["alphas"] == 0.1)[0])
            computed = {
                "per_input_losses": loss.mean(1),
                "per_draw_losses": loss.mean(0),
                "per_input_mean_predictions": predictions.mean(1),
                "per_input_prediction_var0": predictions.var(1),
            }
            errors = {key: float(np.max(np.abs(value - saved[key][index]))) for key, value in computed.items()}
            direct_items += sum(value.size for value in computed.values())
            max_prediction_stat_error = max(max_prediction_stat_error, max(errors.values()))
            base_mse = float(np.mean((saved["base_predictions"] - y) ** 2))
        rows.append({"task": "quartic", "seed": seed, "split": "val", "alpha": 0.1,
                     "mse": float(loss.mean()), "ratio_to_base": float(loss.mean() / base_mse),
                     "errors": errors, "passed": max(errors.values()) < 1e-11})
    hessian_rows = []
    reported = pd.read_csv(ROOT / "mechanism/hessian.csv")
    for task in ("quartic", "sine"):
        for seed in (100, 101, 102):
            folder = OLD_ROOT / "results" / f"{task}_{seed}"
            with np.load(folder / "B.npz", allow_pickle=False) as old:
                theta = old["phi"].copy()
            with np.load(folder / "data.npz", allow_pickle=False) as data:
                for split in ("train", "val"):
                    exact_hessian, exact_gradient, exact_prediction = independent_base_hessian(theta, data["x_" + split], data["y_" + split])
                    with np.load(ROOT / "mechanism/arrays" / f"{task}_{seed}_curvature_cap0.50.npz", allow_pickle=False) as saved:
                        error = float(np.max(np.abs(exact_hessian - saved[split + "_hessian"])))
                    observed = reported[(reported.task == task) & (reported.seed == seed) & (reported.split == split)]
                    gradient_error = float(np.max(np.abs(observed.gradient_l2.to_numpy() - np.linalg.norm(exact_gradient))))
                    eigenvalues = np.linalg.eigvalsh(exact_hessian)
                    hessian_rows.append({"task": task, "seed": seed, "split": split,
                                         "hessian_max_abs_error_vs_fd": error,
                                         "gradient_norm_abs_error": gradient_error,
                                         "analytic_min_eigenvalue": float(eigenvalues[0]),
                                         "analytic_gradient_norm": float(np.linalg.norm(exact_gradient)),
                                         "passed": error < 1e-6 and gradient_error < 1e-10})
    result = {
        "passed": all(row["passed"] for row in rows + hessian_rows),
        "shrinkage_cases": rows,
        "hessian_cases": hessian_rows,
        "directly_compared_shrinkage_array_values": direct_items,
        "max_shrinkage_array_abs_error": max_prediction_stat_error,
        "wall_seconds": time.perf_counter() - started,
        "scope": "three quartic cap .5 S0 validation distributions at alpha .1; all 12 train/val baseline Hessians by analytic second derivatives",
        "verifier_sha256": file_digest(Path(__file__)),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "mechanism_independent_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def check_structured_implementation(out: Path = ROOT / "checks") -> dict[str, Any]:
    """Check the actual structured core after its author declares it ready."""
    if str(OLD_ROOT) not in sys.path:
        sys.path.insert(0, str(OLD_ROOT))
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from core import BaseSpec, base_init, PerturbationModel
    from structured_core import StructuredPerturbationModel

    started = time.perf_counter()
    generator = np.random.default_rng(2026120207)
    spec = BaseSpec(2, 2)
    theta0 = base_init(spec, generator)
    x = generator.normal(size=(4, 2))
    y = generator.normal(size=4)
    eps = generator.normal(size=(4, 3, spec.P))
    all_results = []
    for mode in ("S0", "S"):
        for structure in ("full", "independent", "rank_update"):
            model = StructuredPerturbationModel(
                spec, theta0, mode=mode, structure=structure,
                rank=2 if structure == "rank_update" else 0, basis_seed=31,
                kappa=0.5, init_scale=0.2, hgen=3,
            )
            initial = model.init(55)
            phi = initial + generator.normal(0.0, 0.15, len(initial))
            meta = model.metadata()
            basis = getattr(model, "basis_Q", None)
            before_base = digest_array(model.theta0)
            before_basis = None if basis is None else digest_array(basis)
            reference, delta, dist = independent_structured_forward(meta, theta0, phi, x, eps, basis)
            actual = model.forward(phi, x, eps)
            actual_loss, actual_gradient = model.loss_grad(phi, x, y, eps)
            reference_loss = float(np.mean((reference - y[:, None]) ** 2))
            numerical = np.empty_like(phi)
            for index in range(len(phi)):
                h = 1e-6 * max(1.0, abs(float(phi[index])))
                plus = phi.copy(); minus = phi.copy()
                plus[index] += h; minus[index] -= h
                pred_plus = independent_structured_forward(meta, theta0, plus, x, eps, basis)[0]
                pred_minus = independent_structured_forward(meta, theta0, minus, x, eps, basis)[0]
                numerical[index] = (np.mean((pred_plus - y[:, None]) ** 2) -
                                    np.mean((pred_minus - y[:, None]) ** 2)) / (2 * h)
            grad_error = float(np.max(np.abs(numerical - actual_gradient)))
            forward_error = float(np.max(np.abs(reference - actual)))
            antithetic = independent_structured_forward(meta, theta0, phi, x, -eps, basis)[1]
            symmetry_error = float(np.max(np.abs(delta + antithetic - 2 * dist["mu"][:, None, :])))
            caps_error = float(np.max(np.abs(model.caps - dist["caps"])))
            bound_violation = float(max(0.0, np.max(np.abs(delta) - dist["caps"][None, None, :])))
            chunked = np.concatenate([model.forward(phi, x[:2], eps[:2]), model.forward(phi, x[2:], eps[2:])])
            order = np.array([2, 0, 3, 1])
            reordered = model.forward(phi, x[order], eps[order])[np.argsort(order)]
            mean_ref = independent_structured_forward(meta, theta0, phi, x, eps, basis, mean_only=True)[0]
            mean_actual = model.forward(phi, x, eps, mean_only=True)
            context = x[::-1].copy()
            context_ref = independent_structured_forward(meta, theta0, phi, x, eps, basis, context=context)[0]
            context_actual = model.forward(phi, x, eps, context=context)
            fixed_basis_error = (0.0 if basis is None or basis.size == 0 else
                                 float(np.max(np.abs(basis.T @ basis - np.eye(basis.shape[1])))))
            # A zero update must exactly recover the old initialized diagonal law.
            old_model = PerturbationModel(spec, theta0, mode=mode, kappa=0.5, init_scale=0.2, hgen=3)
            old_initial = old_model.init(55)
            initial_error = float(np.max(np.abs(model.forward(initial, x, eps) - old_model.forward(old_initial, x, eps))))
            # Override uses an explicit absolute cap, independent of theta0 RMS.
            override = np.linspace(0.03, 0.07, spec.P)
            override_model = StructuredPerturbationModel(
                spec, theta0, mode=mode, structure=structure,
                rank=2 if structure == "rank_update" else 0, basis_seed=31,
                caps_override=override, kappa=0.5, init_scale=0.2, hgen=3,
            )
            override_prediction = independent_structured_forward(
                override_model.metadata(), theta0, phi, x, eps,
                getattr(override_model, "basis_Q", None), caps_override=override)[0]
            override_error = float(np.max(np.abs(override_model.forward(phi, x, eps) - override_prediction)))
            row = {
                "mode": mode, "structure": structure,
                "coefficients_checked": len(phi),
                "forward_max_abs_error": forward_error,
                "loss_abs_error": abs(actual_loss - reference_loss),
                "gradient_max_abs_error": grad_error,
                "mean_symmetry_max_abs_error": symmetry_error,
                "bound_violation": bound_violation,
                "caps_max_abs_error": caps_error,
                "chunking_max_abs_error": float(np.max(np.abs(chunked - actual))),
                "permutation_max_abs_error": float(np.max(np.abs(reordered - actual))),
                "mean_only_max_abs_error": float(np.max(np.abs(mean_ref - mean_actual))),
                "separate_context_max_abs_error": float(np.max(np.abs(context_ref - context_actual))),
                "fixed_basis_orthonormal_max_abs_error": fixed_basis_error,
                "initial_law_max_abs_error": initial_error,
                "caps_override_forward_max_abs_error": override_error,
                "base_unchanged": before_base == digest_array(model.theta0),
                "basis_unchanged": before_basis == (None if basis is None else digest_array(basis)),
            }
            row["passed"] = bool(
                grad_error < 2e-7 and row["base_unchanged"] and row["basis_unchanged"] and
                all(value < 2e-12 for key, value in row.items()
                    if key.endswith("abs_error") and key != "gradient_max_abs_error") and
                bound_violation < 2e-14
            )
            all_results.append(row)
    result = {
        "passed": all(row["passed"] for row in all_results),
        "cases": all_results,
        "coefficients_checked": sum(row["coefficients_checked"] for row in all_results),
        "wall_seconds": time.perf_counter() - started,
        "structured_core_sha256": file_digest(ROOT / "structured_core.py"),
        "verifier_sha256": file_digest(Path(__file__)),
        "scope": "Independent forward and finite-difference gradient for every small-model coefficient; fixed-basis A update, not covariance rank",
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "structured_implementation_acceptance.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def check_optimizer_implementation(out: Path = ROOT / "checks") -> dict[str, Any]:
    """Check actual advance + actual checkpoint persistence, against a reference."""
    if str(OLD_ROOT) not in sys.path:
        sys.path.insert(0, str(OLD_ROOT))
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import run_extension as production
    from core import BaseSpec, base_init
    from structured_core import StructuredPerturbationModel
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    cases = []
    folder = OLD_ROOT / "results/quartic_100"
    with np.load(folder / "data.npz", allow_pickle=False) as raw:
        data = {key: raw[key].copy() for key in raw.files}
    for label, filename in (("S0_full", "S0_cap0.50_init0.20.npz"),
                            ("C_full", "C_cap0.10_init0.20.npz")):
        old_path = folder / filename
        with np.load(old_path, allow_pickle=False) as raw:
            checkpoint = {key: raw[key].copy() for key in raw.files}
        model = production._model_from_payload(checkpoint)
        initial = production.restore_state(checkpoint, "quartic", 100)
        normalized = load_old_final_state(old_path)
        restored_comparison = compare_states(initial, normalized)
        reference, trace = reference_adam_steps(model, initial, data, 103, lambda _: 0.0003)
        actual = production.advance(clone_state(initial), model, data, 103, "constant")
        reference_comparison = compare_states(actual, reference)
        adapter = lambda state, steps: production.advance(state, model, data, steps, "constant")
        split_comparison = verify_restart_equivalence(
            adapter, initial, (37, 66), out / ("normalized_restart_" + label + ".npz"))
        before_save = production.advance(clone_state(initial), model, data, 37, "constant")
        save_path = out / ("production_restart_" + label + ".npz")
        production.save_checkpoint(save_path, model, before_save, data,
                                   {"task": "quartic", "seed": 100, "mode": model.mode,
                                    "stage": "acceptance", "label": label})
        loaded_model, loaded_state, _ = production.load_checkpoint(save_path)
        production.advance(loaded_state, loaded_model, data, 66, "constant")
        production_roundtrip = compare_states(actual, loaded_state)
        best_checks = {}
        for key in ("best_phi", "best_val", "best_step", "best_adam_m", "best_adam_v", "history"):
            best_checks[key] = bool(np.array_equal(np.asarray(actual[key]), np.asarray(loaded_state[key]), equal_nan=True))
        best_checks["best_rng"] = actual["best_rng"] == loaded_state["best_rng"]
        best_checks["validation_rng"] = actual["validation_rng"] == loaded_state["validation_rng"]
        production_roundtrip["selected_state_equal"] = best_checks
        production_roundtrip["passed"] = production_roundtrip["passed"] and all(best_checks.values())
        # The saved old validation history and original best remain candidates.
        history_preserved = np.array_equal(actual["history"][:len(initial["history"])], initial["history"], equal_nan=True)
        first_min = int(np.argmin(actual["history"][:, 2]))
        selected_matches_history = (int(actual["best_step"]) == int(actual["history"][first_min, 0]) and
                                    float(actual["best_val"]) == float(actual["history"][first_min, 2]))
        cases.append({
            "label": label, "starting_step": initial["step"], "ending_step": actual["step"],
            "old_final_restoration": restored_comparison,
            "independent_adam_comparison": reference_comparison,
            "generic_disk_restart": split_comparison,
            "production_checkpoint_restart": production_roundtrip,
            "old_history_preserved": bool(history_preserved),
            "selected_matches_history": bool(selected_matches_history),
            "first_update": trace[0], "last_update": trace[-1],
            "passed": all(item["passed"] for item in (restored_comparison, reference_comparison,
                                                        split_comparison, production_roundtrip)) and
                      bool(history_preserved and selected_matches_history),
        })
    small_data = {key: data[key][:31 if key.endswith("val") else 64].copy()
                  for key in ("x_train", "y_train", "x_val", "y_val")}
    for mode in ("S0", "S"):
        spec = BaseSpec(2, 2)
        model = StructuredPerturbationModel(spec, base_init(spec, 81), mode=mode,
                                            structure="rank_update", rank=2,
                                            basis_seed=41, hgen=3, kappa=0.5)
        initial = production.initial_state(model, model.init(55), small_data,
                                           batch_size=8, train_draws=3,
                                           val_draws=4, validation_every=5)
        schedule = lambda t: 0.0003 + 0.5 * (0.003 - 0.0003) * (1.0 + math.cos(math.pi * (t - 1) / 3999.0))
        reference, _ = reference_adam_steps(model, initial, small_data, 23, schedule, batch=8, train_draws=3)
        actual = production.advance(clone_state(initial), model, small_data, 23, "cosine_then_constant")
        reference_comparison = compare_states(reference, actual)
        adapter = lambda state, steps: production.advance(state, model, small_data, steps, "cosine_then_constant")
        split_comparison = verify_restart_equivalence(adapter, initial, (7, 16), out / ("normalized_restart_" + mode + "_rank2.npz"))
        cases.append({"label": mode + "_rank2", "starting_step": 0, "ending_step": 23,
                      "independent_adam_comparison": reference_comparison,
                      "generic_disk_restart": split_comparison,
                      "passed": reference_comparison["passed"] and split_comparison["passed"]})
    learning_rates = {step: production.learning_rate(step, "cosine_then_constant")
                      for step in (1, 3999, 4000, 4001, 8000, 16000)}
    schedule_checks = (abs(learning_rates[1] - 0.003) < 1e-15 and
                       all(abs(learning_rates[step] - 0.0003) < 1e-15 for step in (4000, 4001, 8000, 16000)))
    # A manual arithmetic example catches reducing unpaired losses by mistake.
    a = np.array([[1., 2., 3.], [4., 5., 6.]])
    b = np.array([[0.5, 1., 1.5], [3., 3., 3.]])
    paired = paired_difference_summary(a, b)
    pair_expected = np.array([0.75, 1.5, 2.25])
    pair_check = bool(abs(paired["mean_difference"] - pair_expected.mean()) < 1e-15 and abs(paired["conditional_mc_se"] - pair_expected.std(ddof=1) / math.sqrt(3)) < 1e-15)
    result = {"passed": all(row["passed"] for row in cases) and schedule_checks and pair_check,
              "cases": cases, "learning_rates": learning_rates, "schedule_check_passed": schedule_checks,
              "paired_arithmetic_check_passed": pair_check,
              "wall_seconds": time.perf_counter() - started,
              "sources": production.source_hashes(),
              "scope": "real old-state continuation and fresh structured updates, actual optimizer and save/load, original validation history retained"}
    (out / "optimizer_implementation_acceptance.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def implementation_gate(out: Path = ROOT / "checks") -> dict[str, Any]:
    started = time.perf_counter()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import run_extension as production
    starting_sources = production.source_hashes()
    structured = check_structured_implementation(out)
    optimizer = check_optimizer_implementation(out)
    restored = audit_old_checkpoints()
    (out / "restored_checkpoint_state_audit.json").write_text(json.dumps(restored, indent=2) + "\n")
    result = {"passed": structured["passed"] and optimizer["passed"] and restored["passed"],
              "sources": optimizer["sources"],
              "checks": {"structured": structured["passed"], "optimizer": optimizer["passed"],
                         "restored_checkpoints": restored["passed"]},
              "structured_coefficients_checked": structured["coefficients_checked"],
              "max_gradient_abs_error": max(row["gradient_max_abs_error"] for row in structured["cases"]),
              "wall_seconds": time.perf_counter() - started,
              "verifier_sha256": file_digest(Path(__file__)),
              "scope": "Implementation acceptance only; not a performance or statistical confirmation claim"}
    # Never write a successful gate if source files changed during the checks.
    if result["sources"] != production.source_hashes() or result["sources"] != starting_sources:
        result["passed"] = False
        result["source_change_during_checks"] = True
    (out / "implementation_acceptance.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def audit_old_checkpoints(old_root: Path = OLD_ROOT) -> dict[str, Any]:
    """Structural/provenance audit of the restored selected/final old states.

    Numerical predictions were verified in the previous experiment. This audit
    checks that selected states, final states and RNG/Adam restoration fields
    used by the new continuation experiment are internally consistent.
    """
    actual_hashes = {key: file_digest(old_root / name) for key, name in (
        ("core_sha256", "core.py"), ("protocol_sha256", "EXECUTION_PROTOCOL.md"),
        ("driver_sha256", "run_pilot.py"))}
    paths = sorted(p for p in (old_root / "results").glob("*/*.npz")
                   if p.name != "data.npz" and not p.name.endswith("_evaluation.npz"))
    failures = []
    selected_is_final = 0
    data_cache = {}
    for path in paths:
        try:
            if path.parent not in data_cache:
                with np.load(path.parent / "data.npz", allow_pickle=False) as raw:
                    dat = {k: raw[k] for k in raw.files}
                hashes = {k: digest_array(v) for k, v in dat.items()}
                data_cache[path.parent] = hashlib.sha256(
                    json.dumps(hashes, sort_keys=True).encode()).hexdigest()
            with np.load(path, allow_pickle=False) as saved:
                for key, value in actual_hashes.items():
                    assert str(saved[key]) == value, f"Source mismatch: {key}"
                assert str(saved["data_fingerprint_sha256"]) == data_cache[path.parent], "Data mismatch"
                history = saved["history"]
                assert history.shape == (41, 3), "Unexpected old history dimensions"
                assert np.array_equal(history[:, 0], np.arange(0, 4001, 100)), "Old update sequence"
                assert np.isfinite(history[:, 2]).all(), "Nonfinite validation"
                assert np.isfinite(history[1:, 1]).all(), "Nonfinite training loss"
                best_index = int(np.argmin(history[:, 2]))
                assert int(saved["best_step"]) == int(history[best_index, 0]), "Best step mismatch"
                assert float(saved["best_val"]) == float(history[best_index, 2]), "Best loss mismatch"
                for key in ("phi", "final_phi", "adam_m", "adam_v", "best_adam_m", "best_adam_v", "initial_phi"):
                    assert saved[key].shape == saved["phi"].shape, f"State dimension: {key}"
                    assert np.isfinite(saved[key]).all(), f"Nonfinite state: {key}"
                assert np.all(saved["adam_v"] >= 0) and np.all(saved["best_adam_v"] >= 0), "Negative second moment"
                for key in ("final_rng", "best_rng"):
                    states = json.loads(str(saved[key]))
                    assert set(states) == {"minibatch", "noise"}, "RNG keys"
                    for state in states.values():
                        generator = np.random.default_rng()
                        generator.bit_generator.state = state
                if int(saved["best_step"]) == 4000:
                    selected_is_final += 1
                    for first, final in (("phi", "final_phi"), ("best_adam_m", "adam_m"), ("best_adam_v", "adam_v")):
                        assert np.array_equal(saved[first], saved[final]), f"Selected/final mismatch: {first}"
                    assert json.loads(str(saved["best_rng"])) == json.loads(str(saved["final_rng"])), "Selected/final RNG mismatch"
                if "frozen_hash" in saved:
                    expected = digest_array(saved["theta0"])
                    assert str(saved["frozen_hash"]) == expected, "Frozen starting hash"
                    assert str(saved["final_frozen_hash"]) == expected, "Frozen ending hash"
        except Exception as error:
            failures.append({"path": str(path.relative_to(old_root)), "error": str(error)})
    return {
        "passed": len(paths) == 156 and not failures,
        "checkpoints": len(paths),
        "expected_checkpoints": 156,
        "data_groups": len(data_cache),
        "selected_at_final_step": selected_is_final,
        "failures": failures,
        "source_hashes": actual_hashes,
        "scope": "restored state/provenance consistency, not optimizer trajectory replay",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-old", action="store_true")
    parser.add_argument("--structured", action="store_true")
    parser.add_argument("--mechanism", action="store_true")
    parser.add_argument("--acceptance", action="store_true")
    parser.add_argument("--old-root", type=Path, default=OLD_ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "checks")
    args = parser.parse_args()
    if args.acceptance:
        result = implementation_gate(args.out)
    elif args.mechanism:
        result = audit_mechanism(args.out)
    elif args.structured:
        result = check_structured_implementation(args.out)
    elif args.audit_old:
        result = audit_old_checkpoints(args.old_root)
    else:
        parser.error("Select --audit-old or --structured")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.audit_old and not args.structured:
        (args.out / "restored_checkpoint_state_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
