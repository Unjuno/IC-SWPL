"""Independent verification of follow-up checkpoints and evaluation outputs.

No production forward, distribution, parameter unpacker or optimizer is called
here.  Published coefficient layouts and fixed Q arrays are used to reconstruct
predictions, including the cross terms in diag(a)+F(x)Q.T.
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from verify_extension import independent_structured_unpack, independent_structured_caps

ROOT = Path(__file__).resolve().parent
OLD_ROOT = ROOT.parent / "icswpl_pilot_v1"
TASK_INDEX = {"quartic": 2, "sine": 3}
EXPECTED = {"continuation": 60, "strong": 24, "structure": 72, "confirmation": 200}
EVAL_GROUPS = {"continuation": 12, "strong": 6, "structure": 12, "confirmation": 40}
DATA_AUDITS = {}


def arrhash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def filehash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    return {name: filehash(path) for name, path in {
        "structured_core.py": ROOT / "structured_core.py",
        "run_extension.py": ROOT / "run_extension.py",
        "core.py": OLD_ROOT / "core.py",
        "run_pilot.py": OLD_ROOT / "run_pilot.py",
        "PROTOCOL.md": ROOT / "PROTOCOL.md",
    }.items()}


def checkpoint_payload(path):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def scalar(value):
    return np.asarray(value).item()


def stream(task, seed, code):
    return np.random.default_rng(np.random.SeedSequence([20261129, TASK_INDEX[task], seed, code, 0]))


def audit_data(data, task, seed):
    """Recreate raw draws/targets; recompute scaling solely from train data."""
    def target(u):
        if task == "quartic":
            return u[:, 0] ** 4 + .5 * u[:, 1] ** 4 + .3 * u[:, 0] * u[:, 1]
        return np.sin(np.pi * u[:, 0]) * np.cos(np.pi * u[:, 1])
    raw = {}
    for split, size, code in (("train", 1024, 10), ("val", 1024, 11),
                              ("iid", 8192, 12), ("ood", 4096, 13)):
        rng = stream(task, seed, code)
        u = rng.uniform(-1., 1., (size, 2))
        if split == "ood":
            u[:, 0] = rng.choice([-1., 1.], size) * rng.uniform(1., 1.5, size)
        assert np.array_equal(u, data["raw_" + split]), "Raw data RNG reconstruction"
        raw[split] = u
    xm, xs = raw["train"].mean(0), raw["train"].std(0)
    ym, ys = target(raw["train"]).mean(), target(raw["train"]).std()
    for key, expected in (("x_mean", xm), ("x_sd", xs), ("y_mean", ym), ("y_sd", ys)):
        assert np.array_equal(data[key], expected), "Train-only standardization " + key
    for split, u in raw.items():
        assert np.array_equal(data["x_" + split], (u - xm) / xs), "Scaled input " + split
        assert np.array_equal(data["y_" + split], (target(u) - ym) / ys), "Scaled target " + split
    joined = np.concatenate(list(raw.values()))
    assert len(np.unique(joined, axis=0)) == len(joined), "Duplicate input across splits"
    return {"task": task, "seed": seed, "inputs": len(joined),
            "passed": True, "train_only_scaling": True, "splits_disjoint": True}


def base_initial(task, seed, d=2, m=16):
    rng = stream(task, seed, 20)
    theta = np.zeros(m * (d + 2) + 1)
    theta[:m*d] = rng.normal(0., np.sqrt(2. / (d + m)), (m, d)).ravel()
    theta[m*(d+1):m*(d+2)] = rng.normal(0., np.sqrt(2. / (m + 1)), m)
    return theta


def reference_predict(meta, theta0, phi, x, epsilon=None, *, caps=None,
                      basis_Q=None, context=None, mean_only=False,
                      independent=False, return_aux=False):
    """Independent fast predictor: triangular row sums / explicit factor noise."""
    x = np.asarray(x, dtype=np.float64)
    context = x if context is None else np.asarray(context, dtype=np.float64)
    d, m = int(meta["d"]), int(meta["m"])
    p = m * (d + 2) + 1
    mode = meta["mode"]
    structure = meta.get("structure", "full")
    caps = independent_structured_caps(meta, theta0) if caps is None else np.asarray(caps)
    batch = len(x)
    mu = np.zeros((batch, p))
    amplitude = np.zeros_like(mu)
    row_variance = np.zeros_like(mu)
    diagonal = np.zeros_like(mu)
    if mode == "B":
        pass
    elif mode == "C":
        if len(phi) != p:
            raise ValueError("C parameter dimension")
        mu[:] = phi - theta0
    else:
        if mode in ("S0", "S"):
            values = independent_structured_unpack(meta, phi)
            heads = 2 if mode == "S0" else 4
        elif mode == "D":
            h = int(meta["hdet"])
            sizes = [d * h, h, h * p, p]
            edges = np.cumsum([0] + sizes)
            if edges[-1] != len(phi):
                raise ValueError("D parameter dimension")
            values = {"w1": phi[edges[0]:edges[1]].reshape(d, h),
                      "b1": phi[edges[1]:edges[2]],
                      "w2": phi[edges[2]:edges[3]].reshape(h, p),
                      "b2": phi[edges[3]:edges[4]]}
            heads = 1
        else:
            raise ValueError(f"Unsupported mode {mode}")
        hidden = np.tanh(context @ values["w1"] + values["b1"])
        raw = (hidden @ values["w2"] + values["b2"]).reshape(batch, p, heads)
        if mode == "D":
            mu = caps * np.tanh(raw[:, :, 0])
        elif mode == "S0":
            amplitude = caps * np.exp(-np.logaddexp(0.0, -raw[:, :, 0]))
            diagonal = np.logaddexp(0.0, raw[:, :, 1])
        else:
            probs = np.exp(raw[:, :, :3] - np.max(raw[:, :, :3], axis=2, keepdims=True))
            probs /= probs.sum(axis=2, keepdims=True)
            mu = caps * (probs[:, :, 0] - probs[:, :, 1])
            amplitude = caps * probs[:, :, 2]
            diagonal = np.logaddexp(0.0, raw[:, :, 3])
    stochastic = mode in ("S0", "S") and not mean_only
    if stochastic:
        if epsilon is None or epsilon.shape[0] != batch or epsilon.shape[2] != p:
            raise ValueError("Stochastic predictor requires explicit [B,R,P] noise")
        latent = diagonal[:, None, :] * epsilon
        row_variance[:] = diagonal ** 2
        if structure == "full":
            for row in range(1, p):
                lo, hi = row * (row - 1) // 2, row * (row + 1) // 2
                coeff = np.broadcast_to(values["L"][0, lo:hi], (batch, row)).copy()
                for coordinate in range(d):
                    coeff += context[:, coordinate, None] * values["L"][coordinate + 1, lo:hi]
                row_variance[:, row] += np.sum(coeff ** 2, axis=1)
                latent[:, :, row] += np.sum(epsilon[:, :, :row] * coeff[:, None, :], axis=2)
        elif structure == "rank_update":
            rank = int(meta["rank"])
            if basis_Q is None or basis_Q.shape != (p, rank):
                raise ValueError("rank update requires fixed Q")
            factors = np.broadcast_to(values["F"][0], (batch, p, rank)).copy()
            for coordinate in range(d):
                factors += context[:, coordinate, None, None] * values["F"][coordinate + 1]
            projected_noise = epsilon @ basis_Q
            for factor in range(rank):
                latent += factors[:, None, :, factor] * projected_noise[:, :, None, factor]
            # Q has orthonormal columns.  Diagonal and factor share epsilon.
            row_variance += np.sum(factors ** 2, axis=2) + 2 * diagonal * np.sum(factors * basis_Q[None, :, :], axis=2)
        elif structure != "independent":
            raise ValueError(structure)
        if independent:
            if np.min(row_variance) < -1e-10:
                raise ArithmeticError("Invalid row variance")
            latent = np.sqrt(np.maximum(row_variance, 0.0))[:, None, :] * epsilon
        delta = mu[:, None, :] + amplitude[:, None, :] * np.tanh(latent)
    else:
        delta = mu[:, None, :]
    effective = theta0[None, None, :] + delta
    pred = effective[:, :, -1].copy()
    for unit in range(m):
        pre = effective[:, :, m * d + unit].copy()
        for coordinate in range(d):
            pre += x[:, None, coordinate] * effective[:, :, unit * d + coordinate]
        pred += np.tanh(pre) * effective[:, :, m * (d + 1) + unit]
    if return_aux:
        return pred, {"delta": delta, "mu": mu, "s": amplitude, "row_variance": row_variance}
    return pred


def expected_initial(meta, theta0, task, seed):
    mode = meta["mode"]
    d, m = int(meta["d"]), int(meta["m"])
    p = m * (d + 2) + 1
    if mode == "C":
        return theta0.copy()
    heads = 2 if mode == "S0" else (1 if mode == "D" else 4)
    h = int(meta["hdet"] if mode == "D" else meta["hgen"])
    out = np.zeros(int(meta["n_params"]))
    w1_end = d * h
    b1_end = w1_end + h
    w2_end = b1_end + h * p * heads
    b2_end = w2_end + p * heads
    out[:w1_end] = stream(task, seed, 21).normal(0.0, np.sqrt(2.0 / (d + h)), (d, h)).ravel()
    raw = out[w2_end:b2_end].reshape(p, heads)
    amplitude = float(meta["init_scale"])
    if mode == "S0":
        raw[:, 0] = np.log(amplitude) - np.log1p(-amplitude)
        raw[:, 1] = np.log(np.expm1(1.0))
    elif mode == "S":
        raw[:, 0] = raw[:, 1] = np.log((1.0 - amplitude) / 2.0)
        raw[:, 2] = np.log(amplitude)
        raw[:, 3] = np.log(np.expm1(1.0))
    return out


def audit_one_checkpoint(path_string):
    path = Path(path_string)
    row = {"path": str(path.relative_to(ROOT)), "passed": False}
    try:
        saved = checkpoint_payload(path)
        meta = json.loads(str(saved["model_metadata"]))
        stage, task = str(saved["stage"]), str(saved["task"])
        seed = int(saved["seed"])
        label = str(saved["label"])
        row.update(stage=stage, task=task, seed=seed, label=label, step=int(saved["step"]))
        assert json.loads(str(saved["source_hashes"])) == sources(), "Source hash mismatch"
        assert int(saved["step"]) == int(saved["target_budget"]), "Step/budget mismatch"
        data = checkpoint_payload(path.parent / "data.npz")
        hash_dict = {key: arrhash(value) for key, value in data.items()}
        actual_data_hash = hashlib.sha256(json.dumps(hash_dict, sort_keys=True).encode()).hexdigest()
        assert str(saved["data_fingerprint_sha256"]) == actual_data_hash, "Data hash mismatch"
        cache_key = (task, seed, actual_data_hash)
        if cache_key not in DATA_AUDITS:
            DATA_AUDITS[cache_key] = audit_data(data, task, seed)
        history = saved["history"]
        assert np.array_equal(history[:, 0], np.arange(0, int(saved["step"]) + 1, 100)), "Validation schedule mismatch"
        assert np.isfinite(history[:, 2]).all() and np.isfinite(history[1:, 1]).all(), "Nonfinite history"
        best_index = int(np.argmin(history[:, 2]))
        assert int(saved["best_step"]) == int(history[best_index, 0]), "Best step mismatch"
        assert float(saved["best_val"]) == float(history[best_index, 2]), "Best loss mismatch"
        for name in ("phi", "final_phi", "initial_phi", "adam_m", "adam_v", "best_adam_m", "best_adam_v"):
            assert saved[name].shape == (int(meta["n_params"]),), f"Shape {name}"
            assert np.isfinite(saved[name]).all(), f"Nonfinite {name}"
        assert (saved["adam_v"] >= 0).all() and (saved["best_adam_v"] >= 0).all(), "Negative second moments"
        for key in ("final_rng", "best_rng"):
            states = json.loads(str(saved[key]))
            assert set(states) == {"minibatch", "noise"}, "RNG key mismatch"
            for state in states.values():
                generator = np.random.default_rng(); generator.bit_generator.state = state
        assert str(saved["frozen_hash"]) == arrhash(saved["theta0"]) == str(saved["final_frozen_hash"]), "Frozen base hash"
        if int(saved["best_step"]) == int(saved["step"]):
            for selected, final in (("phi", "final_phi"), ("best_adam_m", "adam_m"), ("best_adam_v", "adam_v")):
                assert np.array_equal(saved[selected], saved[final]), "Selected/final mismatch"
        if stage == "continuation":
            origin_path = (ROOT.parent / str(saved["source_checkpoint_path"])).resolve()
            assert origin_path.is_relative_to(OLD_ROOT.resolve()), "Invalid legacy origin path"
            origin = checkpoint_payload(origin_path)
            assert filehash(origin_path) == str(saved["source_checkpoint_sha256"]), "Origin hash"
            assert np.array_equal(origin["initial_phi"], saved["initial_phi"]), "Continuation init"
            assert np.array_equal(history[:len(origin["history"])], origin["history"], equal_nan=True), "Old history not retained"
            assert np.array_equal(origin["theta0"], saved["theta0"]), "Continuation anchor changed"
            expected_caps = origin.get("caps", independent_structured_caps(meta, saved["theta0"]))
        else:
            expected = expected_initial(meta, saved["theta0"], task, seed)
            assert np.array_equal(expected, saved["initial_phi"]), "Independent initialization reconstruction"
            if stage == "confirmation" and label == "B":
                assert np.array_equal(saved["theta0"], base_initial(task, seed)), "Base initialization RNG"
                assert str(saved["source_checkpoint_sha256"]) == "new_independent_base", "Base source marker"
            if stage == "strong":
                origin_path = (ROOT.parent / str(saved["source_checkpoint_path"])).resolve()
                assert origin_path.is_relative_to((ROOT / "results/continuation").resolve()), "Strong base origin"
                origin = checkpoint_payload(origin_path)
                assert str(saved["source_checkpoint_sha256"]) == filehash(origin_path), "Strong base hash"
                assert np.array_equal(saved["theta0"], origin["phi"]), "Strong base not selected B"
                expected_caps = independent_structured_caps(meta, saved["weak_theta0"])
            else:
                expected_caps = independent_structured_caps(meta, saved["theta0"])
                if stage == "structure" or (stage == "confirmation" and label != "B"):
                    origin_path = (ROOT.parent / str(saved["source_checkpoint_path"])).resolve()
                    origin = checkpoint_payload(origin_path)
                    assert filehash(origin_path) == str(saved["source_checkpoint_sha256"]), "Anchor source hash"
                    assert str(origin["mode"]) == "B", "Anchor is not baseline"
                    assert np.array_equal(saved["theta0"], origin["phi"]), "Posttraining selected baseline"
                    assert np.array_equal(saved["weak_theta0"], origin["phi"]), "Weak baseline identity"
        assert np.max(np.abs(saved["caps"] - expected_caps)) < 1e-14, "Absolute cap mismatch"
        q = saved["basis_Q"]
        assert np.array_equal(q, saved["Q"]), "Duplicated basis differs"
        if int(meta.get("rank", 0)):
            rank = int(meta["rank"])
            assert q.shape == (int(meta["P"]), rank), "Fixed basis shape"
            assert np.max(np.abs(q.T @ q - np.eye(rank))) < 1e-12, "Fixed basis not orthonormal"
            basis_seed = [20261202, TASK_INDEX[task], seed, 91, rank]
            assert meta["basis_seed"] == basis_seed, "Basis RNG key"
            candidate, triangular = np.linalg.qr(np.random.default_rng(basis_seed).normal(size=q.shape), mode="reduced")
            candidate *= np.where(np.diag(triangular) >= 0., 1., -1.)
            assert np.array_equal(candidate, q), "Fixed basis RNG reconstruction"
        else:
            assert q.shape == (int(meta["P"]), 0), "Unexpected fixed basis"
        generator = np.random.default_rng()
        generator.bit_generator.state = json.loads(str(saved["validation_rng"]))
        stochastic = meta["mode"] in ("S0", "S")
        noise = generator.normal(size=(len(data["x_val"]), int(saved["val_draws"]), int(meta["P"]))) if stochastic else None
        total, count, max_bound = 0.0, 0, 0.0
        for lo in range(0, len(data["x_val"]), 128):
            hi = lo + 128
            pred, aux = reference_predict(meta, saved["theta0"], saved["phi"], data["x_val"][lo:hi],
                                          None if noise is None else noise[lo:hi], caps=saved["caps"], basis_Q=q,
                                          return_aux=True)
            loss = (pred - data["y_val"][lo:hi, None]) ** 2
            total += float(loss.sum()); count += loss.size
            if meta["mode"] in ("S0", "S", "D"):
                max_bound = max(max_bound, float(np.max(np.maximum(np.abs(aux["delta"]) - saved["caps"], 0.0))))
        error = abs(total / count - float(saved["best_val"]))
        assert error < 1e-10, f"Selected validation differs: {error}"
        assert max_bound < 1e-12, "Observed weight bound violation"
        row.update(passed=True, validation_abs_error=error,
                   validation_predictions_recomputed=count, max_bound_violation=max_bound,
                   dataset_reconstruction_passed=True)
    except Exception as error:
        row["error"] = repr(error)
    return row


def audit_checkpoints(stage="all", workers=4):
    stages = tuple(EXPECTED) if stage == "all" else (stage,)
    paths = sorted(path for name in stages for path in (ROOT / "results" / name).glob("*/*_budget*.npz"))
    started = time.perf_counter()
    for name in stages:
        manifest = json.loads((ROOT / "manifests" / (name + ".json")).read_text())
        assert manifest["complete"] and manifest["checkpoint_count"] == EXPECTED[name], "Manifest completeness"
        assert manifest["source_hashes"] == sources(), "Manifest source identity"
        listed = {str(ROOT / row["path"]): row for row in manifest["rows"]}
        actual = {str(path) for path in paths if path.parent.parent.name == name}
        assert set(listed) == actual and len(listed) == EXPECTED[name], "Manifest/path set equality"
        seeds = set(range(200, 220)) if name == "confirmation" else {100, 101, 102}
        assert {(r["task"], r["seed"]) for r in listed.values()} == {(t, s) for t in TASK_INDEX for s in seeds}, "Task/seed set"
        for path, row in listed.items():
            assert filehash(path) == row["sha256"], "Manifest checkpoint digest"
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(audit_one_checkpoint, map(str, paths)))
    failures = [row for row in rows if not row["passed"]]
    expected = sum(EXPECTED[name] for name in stages)
    result = {"passed": len(rows) == expected and not failures,
              "stage": stage, "checkpoint_count": len(rows), "expected_checkpoints": expected,
              "failures": failures,
              "selected_validation_aggregates_compared": len(rows) - len(failures),
              "validation_predictions_recomputed": sum(row.get("validation_predictions_recomputed", 0) for row in rows),
              "max_selected_validation_abs_error": max((row.get("validation_abs_error", 0.0) for row in rows), default=0.0),
              "sources": sources(), "verifier_sha256": filehash(__file__),
              "wall_seconds": time.perf_counter() - started,
              "scope": "Independent selected validation and checkpoint provenance; no test scoring, no optimizer trajectory replay"}
    out = ROOT / "checks"; out.mkdir(exist_ok=True)
    (out / f"checkpoint_verification_{stage}.json").write_text(json.dumps(result, indent=2) + "\n")
    import csv
    if rows:
        columns = sorted({key for row in rows for key in row})
        with (out / f"checkpoint_verification_{stage}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns); writer.writeheader(); writer.writerows(rows)
    return result


def evaluation_rng(task, seed, split, draw, probe=False):
    code = 830 if probe else {"iid": 810, "ood": 811}[split]
    return np.random.default_rng(np.random.SeedSequence(
        [20261202, {"quartic": 0, "sine": 1}[task], int(seed), code, int(draw)]))


def expected_pairs(stage, labels):
    pairs = {}
    base = "B" if stage == "confirmation" else "B_frozen"
    def add(arm, ref, required=False, mean=False):
        if arm not in labels or (not mean and ref not in labels) or arm == ref:
            return
        primary = stage == "confirmation" and (arm, ref) in {
            ("S0_full", "B"), ("S_full", "B"), ("S_full", "D_full"), ("S_full", "C_full")}
        pairs[arm, ref] = {"mean": mean, "required": bool(required or mean or primary), "primary": primary}
    for label in labels:
        stochastic = label.startswith("S0_") or label.startswith("S_")
        if label != base:
            add(label, base, stochastic)
        if stochastic:
            add(label, label + "__mean_weights", mean=True)
    for arm in ("S0_full", "S_full"):
        for ref in ("D_full", "C_full"):
            add(arm, ref, arm == "S_full")
    if stage == "strong":
        add("B_frozen", "B_original")
    if stage == "structure":
        for mode in ("S0", "S"):
            for suffix in ("independent", "rank4", "rank8"):
                arm = mode + "_" + suffix
                add(arm, mode + "_full", True)
                add(arm, mode + "_independent", True)
                for ref in ("D_full", "C_full"):
                    add(arm, ref, mode == "S")
    return pairs


class Comparisons:
    def __init__(self):
        self.count = 0
        self.max_error = 0.
        self.keys = {}

    def equal(self, actual, expected, name, atol=2e-10, rtol=1e-10):
        a, b = np.asarray(actual), np.asarray(expected)
        assert a.shape == b.shape, "Array shape " + name
        assert np.isfinite(a).all() and np.isfinite(b).all(), "Nonfinite " + name
        error = float(np.max(np.abs(a.astype(float) - b.astype(float)))) if a.size else 0.
        assert np.allclose(a, b, rtol=rtol, atol=atol), f"Saved value mismatch {name}: {error}"
        self.count += a.size
        self.max_error = max(self.max_error, error)
        self.keys[name] = max(self.keys.get(name, 0.), error)


def independent_probe(arm, data, task, seed, state):
    saved, meta = arm["checkpoint"], arm["meta"]
    key = {"initial": "initial_phi", "selected": "phi", "final": "final_phi"}[state]
    x = data["x_val"][:128]
    stochastic = meta["mode"] in ("S0", "S")
    eps = np.stack([evaluation_rng(task, seed, "iid", j, True).normal(size=(128, int(meta["P"])))
                    for j in range(16)], axis=1) if stochastic else None
    p, aux = reference_predict(meta, saved["theta0"], saved[key], x, eps,
                             caps=arm["caps"], basis_Q=arm["Q"], return_aux=True)
    bounded = meta["mode"] not in ("B", "C")
    delta, mu = aux["delta"], aux["mu"]
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)))
    rownorm = np.sqrt(np.maximum(aux["row_variance"], 0.))
    return {"mu_rms": rms(mu), "amplitude_rms": rms(aux["s"]),
            "noise_rms": rms(delta - mu[:, None, :]), "delta_rms": rms(delta),
            "latent_row_norm_rms": rms(rownorm), "latent_row_norm_median": float(np.median(rownorm)),
            "near_boundary_fraction": float(np.mean(np.abs(delta) >= .95 * arm["caps"])) if bounded else 0.,
            "max_bound_violation": float(np.maximum(np.abs(delta) - arm["caps"], 0.).max()) if bounded else 0.,
            "prediction_variance_mean": float(p.var(axis=1).mean()),
            "base_rms": rms(saved["theta0"]), "cap_rms": rms(arm["caps"]),
            "n_inputs": len(x), "draws": 16 if stochastic else 1}


def audit_evaluation_group(path_string):
    summary_path = Path(path_string)
    folder = summary_path.parent
    answer = {"path": str(summary_path.relative_to(ROOT)), "passed": False}
    checks = Comparisons()
    try:
        summary = json.loads(summary_path.read_text())
        stage, task, seed, budget = (summary[k] for k in ("stage", "task", "seed", "budget"))
        answer.update(stage=stage, task=task, seed=seed, budget=budget)
        assert summary["complete"], "Incomplete evaluation summary"
        assert summary["evaluation_source_sha256"] == filehash(ROOT / "evaluate_extension.py"), "Evaluator hash"
        assert summary["protocol_sha256"] == sources()["PROTOCOL.md"], "Evaluation protocol hash"
        manifest_path = ROOT / "manifests" / (stage + ".json")
        manifest = json.loads(manifest_path.read_text())
        assert manifest["complete"] and len(manifest["rows"]) == EXPECTED[stage], "Incomplete training manifest"
        assert summary["training_manifest_sha256"] == filehash(manifest_path), "Manifest hash"
        assert manifest["source_hashes"] == sources(), "Manifest sources"
        data = checkpoint_payload(ROOT / "results" / stage / f"{task}_{seed}" / "data.npz")
        audit_data(data, task, seed)
        records = {r["label"]: r for r in summary["records"]}
        assert len(records) == len(summary["records"]), "Duplicate model label"
        definitions = expected_pairs(stage, records)
        arms = {}
        for label, record in records.items():
            cp_path = ROOT.parent / record["checkpoint_path"]
            assert record["checkpoint_sha256"] == filehash(cp_path), "Evaluation checkpoint hash"
            cp = checkpoint_payload(cp_path)
            meta = json.loads(str(cp["model_metadata"]))
            caps = cp.get("caps", independent_structured_caps(meta, cp["theta0"]))
            basis = cp.get("basis_Q", np.empty((int(meta["P"]), 0)))
            arms[label] = {"checkpoint": cp, "meta": meta, "caps": caps, "Q": basis,
                           "stochastic": meta["mode"] in ("S0", "S")}
            for name, actual in (("best_step", int(cp["best_step"])), ("best_val", float(cp["best_val"])),
                                 ("trainable_params", len(cp["phi"])), ("fixed_params", basis.size)):
                checks.equal(record[name], actual, "record_" + name)
        n_pred, n_model_arrays, n_pairs, n_probe = 0, 0, 0, 0
        max_identity = 0.
        for split in ("iid", "ood"):
            x, y = data["x_" + split], data["y_" + split]
            paired = checkpoint_payload(folder / ("paired_" + split + ".npz"))
            R = int(paired["group_draws"])
            assert R in (32, 64, 128, 256), "Unexpected MC budget"
            paired_keys = list(zip(paired["arms"].tolist(), paired["references"].tolist()))
            assert set(paired_keys) == set(definitions) and len(set(paired_keys)) == len(paired_keys), "Comparison set"
            accum = {}
            for label, arm in arms.items():
                n_draws = R if arm["stochastic"] else 1
                accum[label] = {"sumloss": np.zeros(len(x)), "sumpred": np.zeros(len(x)),
                                "sum2": np.zeros(len(x)), "rep": np.zeros(n_draws),
                                "first": np.empty(len(x)), "mean": np.empty(len(x)), "draws": n_draws}
            # Draw blocks of 32, but input chunks differ from production's 128.
            # Sequential per-draw RNG explicitly proves chunk independence.
            for first in range(0, R, 32):
                last = min(first + 32, R)
                rngs = [evaluation_rng(task, seed, split, j) for j in range(first, last)]
                for lo in range(0, len(x), 96):
                    hi = min(lo + 96, len(x))
                    eps = np.stack([g.normal(size=(hi-lo, 65)) for g in rngs], axis=1)
                    for label, arm in arms.items():
                        if first and not arm["stochastic"]:
                            continue
                        cp, meta, a = arm["checkpoint"], arm["meta"], accum[label]
                        p = reference_predict(meta, cp["theta0"], cp["phi"], x[lo:hi],
                                              eps if arm["stochastic"] else None, caps=arm["caps"], basis_Q=arm["Q"])
                        loss = (p - y[lo:hi, None]) ** 2
                        a["sumloss"][lo:hi] += loss.sum(axis=1)
                        a["sumpred"][lo:hi] += p.sum(axis=1)
                        a["sum2"][lo:hi] += (p*p).sum(axis=1)
                        a["rep"][first:last] += loss.sum(axis=0) if arm["stochastic"] else loss.sum()
                        if first == 0:
                            a["first"][lo:hi] = loss[:, 0]
                            a["mean"][lo:hi] = reference_predict(
                                meta, cp["theta0"], cp["phi"], x[lo:hi], caps=arm["caps"],
                                basis_Q=arm["Q"], mean_only=True)[:, 0]
                        n_pred += p.size
            for label, a in accum.items():
                count = a["draws"]
                a["rep"] /= len(x)
                a["loss"] = a["sumloss"] / count
                a["pred"] = a["sumpred"] / count
                a["var"] = np.maximum(a["sum2"] / count - a["pred"] ** 2, 0.)
                a["mloss"] = (a["mean"] - y) ** 2
                saved = checkpoint_payload(folder / f"{label}_{split}.npz")
                metadata = json.loads(str(saved["metadata"]))
                assert metadata["checkpoint_sha256"] == records[label]["checkpoint_sha256"], "Array checkpoint hash"
                assert metadata["source_sha256"] == summary["evaluation_source_sha256"], "Array evaluator hash"
                for name, expected in (("per_input_loss", a["loss"]), ("predmean", a["pred"]),
                                       ("predvar", a["var"]), ("repmeans", a["rep"]),
                                       ("first_draw_losses", a["first"]), ("mean_weight_predictions", a["mean"]),
                                       ("mean_weight_losses", a["mloss"]), ("y", y),
                                       ("draws", count), ("group_draws", R)):
                    checks.equal(saved[name], expected, name)
                    n_model_arrays += 1
                mse, mmse = float(a["loss"].mean()), float(a["mloss"].mean())
                identity = float(np.max(np.abs(a["loss"] - (a["pred"]-y)**2 - a["var"])))
                assert identity < 1e-10, "Independent finite-sample MSE decomposition"
                max_identity = max(max_identity, identity)
                metrics = {"mse": mse, "mc_se": float(a["rep"].std(ddof=1) / np.sqrt(count)) if count > 1 else 0.,
                           "draws": count, "mean_weight_mse": mmse, "mean_weight_gain": mse-mmse,
                           "per_input_median_loss": float(np.median(a["loss"])),
                           "per_input_p95_loss": float(np.quantile(a["loss"], .95)),
                           "first_draw_median_loss": float(np.median(a["first"])),
                           "first_draw_p95_loss": float(np.quantile(a["first"], .95)),
                           "first_draw_p99_loss": float(np.quantile(a["first"], .99)),
                           "prediction_variance_mean": float(a["var"].mean()),
                           "n_inputs": len(x), "group_draws": R,
                           "ensemble_diagnostic_mse": float(np.mean((a["pred"]-y)**2))}
                for name, expected in metrics.items():
                    checks.equal(records[label][split + "_" + name], expected, "model_metric_" + name)
            split_rows = [p for p in summary["comparisons"] if p["split"] == split]
            pair_rows = {(p["arm"], p["reference"]): p for p in split_rows}
            assert len(pair_rows) == len(split_rows) and set(pair_rows) == set(definitions), "Comparison records"
            recomputed_diffs = {}
            for j, key in enumerate(paired_keys):
                arm, ref = key
                definition, row, a = definitions[key], pair_rows[key], accum[arm]
                ar = a["rep"] if len(a["rep"]) > 1 else np.full(R, a["rep"][0])
                if definition["mean"]:
                    rr = np.full(R, a["mloss"].mean())
                else:
                    b = accum[ref]
                    rr = b["rep"] if len(b["rep"]) > 1 else np.full(R, b["rep"][0])
                gain = rr - ar
                recomputed_diffs[key] = (gain, rr)
                checks.equal(paired["replicate_gains"][j], gain, "paired_replicate_gains")
                tau = max(.05 * float(rr.mean()), 1e-4)
                se = float(np.std(gain, ddof=1) / np.sqrt(R))
                metrics = {"gain": float(gain.mean()), "tau": tau, "adjusted_gain": float(gain.mean())-tau,
                           "mc_se": se, "arm_mse": float(ar.mean()), "reference_mse": float(rr.mean()),
                           "ratio": float(ar.mean()/rr.mean()), "group_draws": R, "n_inputs": len(x)}
                for name, expected in metrics.items():
                    checks.equal(row[name], expected, "pair_metric_" + name)
                assert bool(row["precision_ok"]) == bool(se <= .1*tau), "Paired precision flag"
                assert bool(row["precision_required"]) == definition["required"], "Required precision scope"
                assert bool(paired["precision_required"][j]) == definition["required"], "Saved precision scope"
                assert bool(row["is_primary"]) == bool(definition["primary"] and split == "iid"), "Primary scope"
                assert bool(row["is_mean_weight_diagnostic"]) == definition["mean"], "Mean-weight scope"
                if definition["mean"]:
                    checks.equal(records[arm][split + "_mean_weight_paired_mc_se"], se, "mean_weight_paired_se")
                    assert bool(records[arm][split + "_mean_weight_precision_ok"]) == bool(se <= .1*tau), "Mean precision flag"
                n_pairs += 1
            expected_history = []
            for count in (32, 64, 128, 256):
                if count > R:
                    break
                unmet = []
                for key in paired_keys:
                    gain, rr = recomputed_diffs[key]
                    tau = max(.05 * float(rr[:count].mean()), 1e-4)
                    if definitions[key]["required"] and gain[:count].std(ddof=1)/np.sqrt(count) > .1*tau:
                        unmet.append(key[0] + " vs " + key[1])
                expected_history.append({"draws": count, "required_comparisons": sum(p["required"] for p in definitions.values()), "unmet": unmet})
                if not unmet:
                    assert count == R, "Evaluator drew beyond precision stopping rule"
                    break
            assert expected_history == summary["precision_history"][split], "Adaptive MC precision history"
        assert len(summary["probes"]) == 3 * len(records), "Probe state count"
        for probe in summary["probes"]:
            computed = independent_probe(arms[probe["label"]], data, task, seed, probe["state"])
            for name, value in computed.items():
                checks.equal(probe[name], value, "state_probe_" + name)
            n_probe += 1
        answer.update(passed=True, models=len(records), model_arrays_compared=n_model_arrays,
                      paired_rows_compared=n_pairs, state_probes_compared=n_probe,
                      numeric_values_compared=checks.count, predictions_recomputed=n_pred,
                      max_abs_error=checks.max_error, max_mse_identity_error=max_identity,
                      max_errors_by_quantity=checks.keys)
    except Exception as error:
        answer["error"] = repr(error)
    return answer


def audit_evaluations(stage="all", workers=2):
    stages = tuple(EXPECTED) if stage == "all" else (stage,)
    # Every requested complete training manifest is gated before real test access.
    for name in stages:
        manifest = json.loads((ROOT / "manifests" / (name + ".json")).read_text())
        assert manifest["complete"] and manifest["checkpoint_count"] == EXPECTED[name], "Training incomplete"
    paths = sorted(p for name in stages for p in (ROOT / "evaluations" / name).glob("*/budget*/SUMMARY.json"))
    started = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(audit_evaluation_group, map(str, paths)))
    failures = [row for row in rows if not row["passed"]]
    expected = sum(EVAL_GROUPS[name] for name in stages)
    totals = {key: sum(r.get(key, 0) for r in rows) for key in
              ("models", "model_arrays_compared", "paired_rows_compared", "state_probes_compared",
               "numeric_values_compared", "predictions_recomputed")}
    result = {"passed": len(rows) == expected and not failures, "stage": stage,
              "groups": len(rows), "expected_groups": expected, "failures": failures, **totals,
              "max_abs_error": max((r.get("max_abs_error", 0.) for r in rows), default=0.),
              "max_mse_identity_error": max((r.get("max_mse_identity_error", 0.) for r in rows), default=0.),
              "sources": sources(), "evaluation_sha256": filehash(ROOT / "evaluate_extension.py"),
              "verifier_sha256": filehash(__file__), "wall_seconds": time.perf_counter()-started,
              "scope": "Independent forward replay of all saved single-draw losses, moments, paired MC and state probes",
              "groups_detail": rows}
    destination = ROOT / "checks" / f"evaluation_verification_{stage}.json"
    destination.write_text(json.dumps(result, indent=2) + "\n")
    return result


def audit_exports_and_primary():
    """Compare exported CSV cells to the independently verified JSON records."""
    import pandas as pd
    import analyze_extension as analysis
    checks = Comparisons()
    summaries = [json.loads(path.read_text()) for path in sorted((ROOT / "evaluations").glob("*/*/budget*/SUMMARY.json"))]
    assert len(summaries) == 70, "Final evaluation group count"
    input_hashes = {}
    tables = {}
    for key, file, indexes, expected_count in (
        ("records", "all_models.csv", ["stage", "task", "seed", "budget", "label"], 440),
        ("comparisons", "paired_comparisons.csv", ["stage", "task", "seed", "budget", "split", "arm", "reference"], 2264),
        ("probes", "state_probes.csv", ["stage", "task", "seed", "budget", "label", "state"], 1320)):
        relative = "evaluations/" + file
        path = ROOT / relative
        input_hashes[relative] = filehash(path)
        actual = pd.read_csv(path)
        expected = pd.DataFrame([row for s in summaries for row in s[key]])
        assert len(actual) == len(expected) == expected_count, "CSV row count " + file
        assert not actual.duplicated(indexes).any(), "Duplicate CSV identity " + file
        actual = actual.sort_values(indexes).reset_index(drop=True)
        expected = expected.sort_values(indexes).reset_index(drop=True)
        assert set(actual.columns) == set(expected.columns), "CSV column set " + file
        for column in expected.columns:
            if expected[column].dtype.kind in "iufb":
                checks.equal(actual[column], expected[column], file + ":" + column)
            else:
                assert actual[column].fillna("").astype(str).equals(expected[column].fillna("").astype(str)), "CSV field " + column
        tables[key] = actual
    # Count-based independent equivalent of strict order-4 / order-17 decisions.
    cases = 0
    for negatives in range(21):
        for positives in range(21-negatives):
            values = [-1.] * negatives + [0.] * (20-negatives-positives) + [1.] * positives
            expected = "PASS" if positives >= 17 else "FAIL" if negatives >= 17 else "UNCERTAIN"
            assert analysis.primary_gate(values, verified=True)[0] == expected, "Order-statistic gate edge case"
            cases += 1
    for kwargs in ({"complete": False, "verified": True}, {"precision": False, "verified": True}, {"verified": False}):
        assert analysis.primary_gate([1.]*20, **kwargs)[0] == "UNCERTAIN", "Gate prerequisites"
    assert analysis.primary_gate([1.]*19, verified=True)[0] == "UNCERTAIN", "Gate trial count"
    pairs = tables["comparisons"]
    primary = pairs[(pairs.stage == "confirmation") & (pairs.split == "iid") & pairs.is_primary]
    assert len(primary) == 160, "Primary pair row count"
    decisions = []
    for task in TASK_INDEX:
        for arm, ref in (("S0_full", "B"), ("S_full", "B"), ("S_full", "D_full"), ("S_full", "C_full")):
            group = primary[(primary.task == task) & (primary.arm == arm) & (primary.reference == ref)].sort_values("seed")
            assert group.seed.tolist() == list(range(200, 220)), "Primary independent seeds"
            values = group.reference_mse.to_numpy() - group.arm_mse.to_numpy() - np.maximum(.05*group.reference_mse.to_numpy(), 1e-4)
            checks.equal(group.adjusted_gain, values, "primary_adjusted_gain")
            precision = bool(group.precision_ok.all())
            expected = "UNCERTAIN" if not precision else "PASS" if np.count_nonzero(values > 0.) >= 17 else "FAIL" if np.count_nonzero(values < 0.) >= 17 else "UNCERTAIN"
            actual, reason = analysis.primary_gate(values, verified=True, precision=precision)
            assert actual == expected, "Primary decision reconstruction"
            ordered = np.sort(values)
            decisions.append({"task": task, "arm": arm, "reference": ref, "decision": expected,
                              "n_seeds": 20, "precision": precision,
                              "adjusted_order4": float(ordered[3]), "adjusted_order17": float(ordered[16])})
    # Construct the Binomial count distribution by 20 convolutions of [1,1].
    counts = [1]
    for _ in range(20):
        counts = [counts[0]] + [counts[j-1]+counts[j] for j in range(1, len(counts))] + [counts[-1]]
    alpha = (sum(counts[:4]) + sum(counts[17:])) / sum(counts)
    assert alpha == .0025768280029296875, "Order-statistic coverage calculation"
    return {"passed": True, "input_hashes": input_hashes, "export_numeric_cells_compared": checks.count,
            "export_max_abs_error": checks.max_error, "primary_gate_cases": cases,
            "primary_decisions": decisions, "interval_miscoverage": alpha,
            "simultaneous_coverage_lower_bound": 1-8*alpha}


def assemble_final_gate():
    cp_path = ROOT / "checks/checkpoint_verification_all.json"
    ev_path = ROOT / "checks/evaluation_verification_all.json"
    checkpoint = json.loads(cp_path.read_text())
    evaluation = json.loads(ev_path.read_text())
    current = filehash(__file__)
    for evidence in (checkpoint, evaluation):
        assert evidence["passed"] and evidence["sources"] == sources(), "Output audit failed or stale"
        assert evidence["verifier_sha256"] == current, "Verifier changed since output audit"
    assert checkpoint["checkpoint_count"] == 356 and evaluation["models"] == 440, "Research artifact counts"
    assert evaluation["groups"] == 70 and evaluation["paired_rows_compared"] == 2264, "Evaluation cardinality"
    exported = audit_exports_and_primary()
    extra_sources = {name: filehash(ROOT / name) for name in ("evaluate_extension.py", "analyze_extension.py", "ANALYSIS_PLAN.md")}
    result = {"passed": True, "checkpoint_count": 356, "evaluated_model_count": 440,
              "evaluation_split_files": 880, "paired_rows": 2264, "state_probe_rows": 1320,
              "input_hashes": exported["input_hashes"], "sources": {**sources(), **extra_sources},
              "verifier_sha256": current,
              "evidence_hashes": {str(p.relative_to(ROOT)): filehash(p) for p in (cp_path, ev_path)},
              "selected_validation_max_abs_error": checkpoint["max_selected_validation_abs_error"],
              "evaluation_numeric_values_compared": evaluation["numeric_values_compared"],
              "evaluation_max_abs_error": evaluation["max_abs_error"],
              "export_and_primary": exported,
              "scope": "Independent numerical/provenance consistency; this does not establish broad scientific generalization."}
    (ROOT / "checks/output_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("all",) + tuple(EXPECTED), default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--evaluations", action="store_true")
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    result = assemble_final_gate() if args.final else audit_evaluations(args.stage, args.workers) if args.evaluations else audit_checkpoints(args.stage, args.workers)
    print(json.dumps({key: value for key, value in result.items() if key != "groups_detail"}, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
