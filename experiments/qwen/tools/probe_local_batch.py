"""Local CPU timing and parity only. Never reads a benchmark split or scores answers."""
import argparse
from contextlib import contextmanager, ExitStack
import hashlib
import os
from pathlib import Path
import statistics
import time

import torch
from torch import nn

from src.data import digest, write_json
from src.distribution import BoundLinear
from src.run import (Harness, environment, generate_wall_timed, git_head, host_memory,
                     ids_for, load_model, model_hash, read_config, require_clean_checkout,
                     rng_for)


class SeparateLinear(nn.Module):
    """Apply one already-bound down projection per independent batch row."""
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.calls = 0

    def forward(self, x):
        if x.ndim != 3 or x.shape[0] != len(self.layers):
            raise ValueError("unexpected request dimension")
        self.calls += 1
        return torch.cat([layer(x[i:i+1]) for i, layer in enumerate(self.layers)], dim=0)


@contextmanager
def separate_bindings(mlp, weights):
    """Install one BoundLinear per prompt for the entire cached greedy decode."""
    original = mlp.down_proj
    if (torch.is_grad_enabled() or not weights or not isinstance(original, BoundLinear)
            or original._effective is not None or original.training or original.base.training):
        raise ValueError("batch probe requires an unbound, inference-only projection")
    layers = [BoundLinear(original.base).eval() for _ in weights]
    combined = SeparateLinear(layers).eval()
    with ExitStack() as stack:
        for layer, weight in zip(layers, weights):
            stack.enter_context(layer.bind(weight))
        mlp.down_proj = combined
        try:
            yield combined
            if any(layer._effective is not weight or layer.bind_count != 1
                   for layer, weight in zip(layers, weights)):
                raise RuntimeError("request-local weight binding changed during generation")
        finally:
            mlp.down_proj = original


def tokens_through_eos(ids, eos):
    stops = {eos} if isinstance(eos, int) else set(eos or [])
    for position, token in enumerate(ids):
        if token in stops:
            return ids[:position+1]
    return ids


def replay(harness, prompts, weights, count, batched):
    """Replay the exact same weights. No RNG, candidate selection or task scoring."""
    if len(prompts) != len(weights) or not prompts or any(
            p.shape != prompts[0].shape or p.ndim != 2 or p.shape[0] != 1 for p in prompts):
        raise ValueError("one unpadded equal-length prompt per weight is required")
    model, tok, device = harness.model, harness.tok, harness.device
    if device.type != "cpu" or model.training or torch.is_grad_enabled():
        raise ValueError("only local CPU inference is supported")
    eos = model.generation_config.eos_token_id
    groups = [range(len(prompts))] if batched else [[i] for i in range(len(prompts))]
    sequences = []
    calls = []
    started = time.perf_counter()
    for group in groups:
        ids = torch.cat([prompts[i] for i in group])
        if batched:
            layer = model.model.layers[harness.cfg["layer"]].mlp
            binding = separate_bindings(layer, weights)
        else:
            binding = harness.bind(weights[group[0]])
        with binding as combined:
            out, _, _, _, steps = generate_wall_timed(
                model, tok, ids, device, count, attention_mask=torch.ones_like(ids),
                assume_unpadded=True)
            if batched and (combined.calls != steps or steps < 1):
                raise RuntimeError("generation did not apply all fixed weights at every step")
            calls.append(steps)
        for continuation in out[:, ids.shape[1]:].tolist():
            sequences.append(tokens_through_eos(continuation, eos))
    return sequences, {"total_seconds": time.perf_counter()-started, "forward_calls": calls,
                       "output_lengths": list(map(len, sequences)), "token_digest": digest(sequences)}


def run_probe(out, approval):
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("require HF_HUB_OFFLINE=1 and CUDA_VISIBLE_DEVICES='' before launch")
    commit = require_clean_checkout()
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    def check_time():
        if time.monotonic() - start >= 2700:
            raise TimeoutError("CPU timing probe exceeded its cooperative 45-minute ceiling")

    cfg = read_config(Path(__file__).resolve().parents[1] / "configs/f3.4b.json")
    if cfg["dtype"] != "bfloat16" or cfg["model"]["id"] != "Qwen/Qwen3-4B":
        raise ValueError("unexpected CPU probe configuration")
    record = {"schema": 1, "state": "running", "git_commit": commit,
              "approval_reference_sha256": hashlib.sha256(approval.encode()).hexdigest(),
              "cooperative_deadline_seconds": 2700, "config_sha256": digest(cfg),
              "purpose": "untrained controller timing and parity on four synthetic prompts",
              "dataset_accessed": False, "task_scoring": False, "model": cfg["model"],
              "device": "cpu", "dtype": "bfloat16", "controller_seed": 101,
              "threads": 4, "request_count": 4, "max_new_tokens": 32,
              "replays": [], "host_memory_preload": host_memory()}
    result = out / "probe.json"
    write_json(result, record)
    try:
        torch.set_num_threads(4)
        torch.manual_seed(101)
        model, tok, device = load_model(cfg, "cpu", "frozen", allow_cpu_bf16_staging=True,
            artifact_dir=out, required_host_dtype="bfloat16", local_files_only=True)
        check_time()
        record["model_load_elapsed_seconds"] = time.monotonic()-start
        record["base_before"] = model_hash(model)
        write_json(out / "environment.json", environment(device))
        torch.manual_seed(101)
        harness = Harness(cfg, model, tok, device, "swpl_corr")
        model.eval()
        harness.controller.eval()
        record["parameter_counts"] = harness.counts()
        with torch.inference_mode():
            prompts, weights = [], []
            timing = []
            for index in range(4):
                check_time()
                text = (f"Describe a river valley at hour {index + 1} of a field survey. "
                        "Explain the landscape and observations in two clear sentences.")
                ids = ids_for(tok, {"prompt": text}, device)
                prompts.append(ids)
                before = time.perf_counter()
                weights.append(harness.effective(ids, rng_for(device, 101, "batch_probe", index)))
                timing.append(time.perf_counter()-before)
            record["controller_seconds"] = timing
            record["prompt_lengths"] = [p.shape[1] for p in prompts]
            record["weight_hashes"] = [hashlib.sha256(
                w.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() for w in weights]
            if len(set(record["weight_hashes"])) != 4:
                raise RuntimeError("probe requires four distinct effective weights")
            write_json(result, record)
            for batched in (False, True):
                check_time()
                replay(harness, prompts, weights, 2, batched)
            reference = None
            for batched in (False, True, True, False):
                check_time()
                seq, metrics = replay(harness, prompts, weights, 32, batched)
                if reference is None:
                    reference = seq
                metrics.update(batched=batched, matches_serial=[x == y for x, y in zip(seq, reference)])
                record["replays"].append(metrics)
                write_json(result, record)
            for w, expected in zip(weights, record["weight_hashes"]):
                if hashlib.sha256(w.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() != expected:
                    raise RuntimeError("effective weight changed between replays")
        record["base_after"] = model_hash(model)
        if record["base_before"] != record["base_after"] or git_head() != commit:
            raise RuntimeError("base parameters or checkout changed during probe")
        record["all_token_sequences_equal"] = all(
            all(r["matches_serial"]) for r in record["replays"])
        def median(batched):
            return statistics.median(r["total_seconds"] for r in record["replays"]
                                     if r["batched"] == batched)
        record["serial_over_batch"] = median(False)/median(True)
        record["serial_over_batch_including_controller"] = (
            (median(False)+sum(timing))/(median(True)+sum(timing)))
        check_time()
        record["state"] = "complete"
    except Exception as error:
        record["state"] = "failed"
        record["error_type"] = type(error).__name__
        raise
    finally:
        record["elapsed_seconds"] = time.monotonic()-start
        write_json(result, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--approval-reference", required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute or not args.approval_reference.strip():
        parser.error("explicit CPU probe opt-in and approval reference required")
    run_probe(args.out, args.approval_reference.strip())


if __name__ == "__main__":
    main()
