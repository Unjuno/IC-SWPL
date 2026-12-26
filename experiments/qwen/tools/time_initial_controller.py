"""Time only the R15 controller on CPU. No model generation, data split or task scores."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import time
from zipfile import ZipFile

import torch

from src import run
from src.data import digest, read_json, write_json
from src.distribution import stats
from src.profiling import controller_sha
from tools.normal_panel import EVIDENCE
from tools.verify_training_copy import restored_state, verify

MODES = ("corr", "ind", "mean")
PROMPTS = (
    "Describe the changing light over a mountain lake.",
    "How can a town share a park with migrating birds?",
    "Explain how to keep track of a long set of observations in a notebook.",
)
CONFIG = EVIDENCE.parents[1] / "configs/f3.optimized.t4-r15.json"
FIRST = EVIDENCE / "seed_101/first_update_restore.json"


def order():
    return [(i, MODES[(i+j) % len(MODES)]) for i in range(len(PROMPTS)) for j in range(len(MODES))]


def initial_state(archive, cfg):
    receipt = read_json(FIRST)
    previous = receipt["copies"][0]
    witness = verify(archive, archive.with_suffix(".manifest.json"), previous["archive_sha256"], receipt["commit"])
    if (witness["arm"], witness["seed"], witness["step"]) != ("swpl_corr", 101, 0):
        raise ValueError("expected the verified initial seed-101 correlated controller")
    with ZipFile(archive) as z:
        if json.loads(z.read("config.json")) != cfg or receipt["config_sha"] != digest(cfg):
            raise ValueError("controller configuration mismatch")
        state = restored_state(z.read(witness["generation"]), cfg, witness["arm"])["controller"]
    if controller_sha(state) != previous["controller_sha256"]:
        raise ValueError("initial controller digest mismatch")
    return state, previous


def run_trial(h, ids, mode, index):
    base = h.wrapper.base.weight
    t0 = time.perf_counter()
    rng = run.rng_for(h.device, 101, "initial_cpu_timing", mode, index)
    effective = h.effective(ids, rng, mode=mode)
    seconds = time.perf_counter() - t0
    if effective.dtype != torch.bfloat16 or effective.shape != base.shape:
        raise ValueError("unexpected effective weight")
    delta = effective.float() - base.float()
    peak = float(delta.abs().max())
    if not 0 < peak <= h.cap:
        raise ArithmeticError("invalid initial perturbation after rounding")
    result = {"mode": mode, "prompt_index": index, "prompt_tokens": ids.shape[-1],
              "controller_seconds": seconds, "max_abs_delta": peak,
              "fraction_unchanged": float((delta == 0).double().mean()),
              "effective_sha256": sha256(effective.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()}
    if mode == "corr" and index == 0:
        t0 = time.perf_counter()
        stats(base, effective, h.cap)
        h.precision_audit(ids)
        result["separate_first_task_diagnostic_seconds"] = time.perf_counter() - t0
    return result


def execute(a):
    if (not a.execute or not a.approval_reference.strip() or os.getenv("HF_HUB_OFFLINE") != "1"
            or os.getenv("CUDA_VISIBLE_DEVICES") != "" or torch.get_num_threads() != 4):
        raise ValueError("approved offline four-thread CPU timing only")
    commit = run.require_clean_checkout()
    if run.training_code_sha() != read_json(EVIDENCE / "profile_results.json")["provenance"]["training_code_sha"]:
        raise ValueError("R15 training library mismatch")
    cfg = run.read_config(CONFIG)
    a.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    result = {"schema": 1, "commit": commit, "library_sha256": run.training_code_sha(),
              "state": "running", "device": "cpu", "dtype": "bfloat16", "torch": str(torch.__version__),
              "threads": torch.get_num_threads(), "approval_reference_sha256": digest(a.approval_reference),
              "config_sha256": digest(cfg), "prompt_list_sha256": digest(PROMPTS),
              "deadline_seconds": 1200, "generated_answers": 0, "scored_answers": 0, "trials": []}
    path = a.out / "timing.json"
    write_json(path, result)

    def check():
        if time.monotonic()-start >= result["deadline_seconds"]:
            raise TimeoutError("CPU timing deadline exceeded")

    try:
        state, first = initial_state(a.initial, cfg)
        model, tok, device = run.load_model(cfg, "cpu", "frozen", allow_cpu_bf16_staging=True,
            required_host_dtype="bfloat16", local_files_only=True, artifact_dir=a.out)
        base = run.model_hash(model)
        if base != first["base_sha"] or device.type != "cpu":
            raise ValueError("unexpected base or device")
        h = run.Harness(cfg, model, tok, device, "swpl_corr")
        h.controller.load_state_dict(state, strict=True)
        h.controller.eval()
        model.eval()
        result.update(base_sha=base, controller_sha256=controller_sha(state),
                      initial_generation_sha256=first["generation_sha256"], cap=h.cap)
        with torch.inference_mode():
            for index, mode in order():
                check()
                ids = run.ids_for(tok, {"prompt": PROMPTS[index]}, device)
                trial = run_trial(h, ids, mode, index)
                result["trials"].append(trial)
                write_json(path, result)
                print(index, mode, round(trial["controller_seconds"], 4), flush=True)
        check()
        if controller_sha(h.controller.state_dict()) != first["controller_sha256"] or h.wrapper.bind_count:
            raise ValueError("controller changed or generation binding used")
        result["median_seconds"] = {m: median(r["controller_seconds"] for r in result["trials"]
                                              if r["mode"] == m) for m in MODES}
        result["state"] = "complete"
    except BaseException as exc:
        result.update(state="failed", error=type(exc).__name__)
        raise
    finally:
        result["elapsed_seconds"] = time.monotonic()-start
        write_json(path, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--approval-reference", required=True)
    p.add_argument("--execute", action="store_true")
    execute(p.parse_args())
