"""Read a downloaded, watcher-bound controller backup on CPU without altering the run."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
from zipfile import ZipFile

import numpy as np
import torch
from safetensors.torch import load as load_safetensors

from src.artifact_transfer import verify_runtime_artifacts
from src.data import digest
from src.run import checkpoint_validation_components, metrics_chain_digest, validate_checkpoint_controller_optimizer


def restored_state(raw, cfg, arm):
    # NumPy's MT19937 state uses an ndarray of uint32 values. Allow only
    # those NumPy types in the weights-only loader for our own training files.
    with torch.serialization.safe_globals([np._core.multiarray._reconstruct, np.ndarray, np.dtype,
                                           np.dtypes.UInt32DType]):
        state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if state["schema"] != 1 or arm not in {"swpl_corr", "swpl_ind", "swpl_static", "det", "lora"}:
        raise ValueError("unexpected training-state schema or arm")
    controller, optimizer = checkpoint_validation_components(cfg, arm)
    validate_checkpoint_controller_optimizer(state, controller, optimizer)
    controller.load_state_dict(state["controller"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    tensors = list(controller.state_dict().values())
    for slots in optimizer.state.values():
        if not {"step", "exp_avg", "exp_avg_sq"} <= slots.keys() or float(slots["step"]) != state["step"]:
            raise ValueError("unexpected AdamW state")
        tensors.extend(v for v in slots.values() if torch.is_tensor(v))
    if (state["step"] and not optimizer.state) or not all(torch.isfinite(t).all() for t in tensors):
        raise ValueError("incomplete or nonfinite controller or optimizer")
    random.Random().setstate(state["order_rng"])
    random.Random().setstate(state["rng"]["python"])
    np.random.RandomState().set_state(state["rng"]["numpy"])
    torch.Generator(device="cpu").set_state(state["rng"]["torch_cpu"])
    # CPU hosts cannot restore the source CUDA topology. Require the single
    # device RNG byte array and leave its real restore to the source audits.
    cuda = state["rng"]["torch_cuda"]
    if (not isinstance(cuda, list) or len(cuda) != 1 or not torch.is_tensor(cuda[0])
            or cuda[0].dtype != torch.uint8 or cuda[0].ndim != 1 or cuda[0].numel() == 0):
        raise ValueError("expected one stored CUDA RNG state")
    return state


def validate_order(state, cfg, seed):
    # Replay the training permutation including skipped examples and epoch changes.
    count = len(cfg["datasets"]) * cfg["train_per_task"]
    accepted = state["step"] * cfg["grad_accum"]
    visited = accepted + state["skipped"]
    if (not 0 < count == len(state["order"]) or not 0 <= state["skipped"] <= accepted * (2 * count - 1)
            or not 0 <= state["step"] <= cfg["steps"]):
        raise ValueError("invalid saved order, step or skip count")
    rng = random.Random(seed)
    order = list(range(count))
    rng.shuffle(order)
    while visited > count:
        rng.shuffle(order)
        visited -= count
    if order != state["order"] or visited != state["cursor"] or rng.getstate() != state["order_rng"]:
        raise ValueError("training permutation or cursor does not replay")


def verify(archive, manifest, expected_sha, commit):
    archive = Path(archive)
    verified = verify_runtime_artifacts(archive, manifest)
    if verified["archive_sha256"] != expected_sha:
        raise ValueError("watcher archive digest mismatch")
    with ZipFile(archive) as bundle:
        def read(name):
            return json.loads(bundle.read(name))
        meta, cfg, data = [read(f + ".json") for f in ("run", "config", "data_manifest")]
        arm, seed = meta["arm"], meta["seed"]
        if (meta["git_commit"] != commit or meta["command"] != "train"
                or meta["config_sha"] != digest(cfg) or set(data["files"]) != {"train", "dev"}):
            raise ValueError("training identity mismatch")
        name = bundle.read("training_state.pt.latest").decode("ascii").strip()
        match = re.fullmatch(r"training_state\.step(\d{8})\.\d{20}\.pt", name)
        if not match:
            raise ValueError("invalid generation pointer")
        raw = bundle.read(name)
        sha = hashlib.sha256(raw).hexdigest()
        if bundle.read(name + ".sha256").decode().split() != [sha, name]:
            raise ValueError("optimizer sidecar mismatch")
        state = restored_state(raw, cfg, arm)
        step = state["step"]
        if (step != int(match[1]) or state["base_sha"] != meta["base_sha"]
                or state["code_sha"] != meta["code_tree_sha"]
                or state["config_sha"] != digest(cfg) or state["data_sha"] != digest(data)):
            raise ValueError("state provenance differs from training metadata")
        validate_order(state, cfg, seed)
        log = bundle.read("train_metrics.jsonl")
        metrics = [json.loads(row) for row in log.splitlines()]
        if (len(log) != state["metrics_offset"] or metrics_chain_digest(log) != state["metrics_sha"]
                or [item["step"] for item in metrics] != list(range(1, step + 1))
                or not all(math.isfinite(m[k]) for m in metrics for k in ("loss", "grad_norm"))
                or (step and (metrics[-1]["target_tokens"] != state["tokens"]
                              or metrics[-1]["length_skips"] != state["skipped"]))):
            raise ValueError("log and generation boundaries differ")
        status = read("status.json")["state"]
        if status == "running":
            stamp = read("milestone.json")
            expected = {"sha256": sha, "step": step, "generation": name, "terminal_audit": False,
                        "metrics_offset": len(log), "metrics_sha": state["metrics_sha"]}
            if any(stamp[k] != v for k, v in expected.items()):
                raise ValueError("intermediate snapshot metadata mismatch")
        elif status == "complete":
            cli, watch = read("checkpoint_audit.json"), read("checkpoint_watch.json")
            controller_bytes = bundle.read("controller.safetensors")
            inference = load_safetensors(controller_bytes)
            if (step != cfg["steps"] or cli["state"] != "passed" or watch["state"] != "passed"
                    or cli["result"] != watch["final_audit"] or cli["result"]["sha256"] != sha
                    or hashlib.sha256(controller_bytes).hexdigest() != read("checkpoint.json")["artifact_sha"]
                    or inference.keys() != state["controller"].keys()
                    or any(not torch.equal(v, state["controller"][k]) for k, v in inference.items())):
                raise ValueError("terminal model differs from audited training state")
        else:
            raise ValueError("failed or unknown run requires independent failure review")
    return {"archive_sha256": expected_sha, "commit": commit, "arm": arm, "seed": seed,
            "status": status, "step": step, "generation": name, "generation_sha256": sha,
            "base_sha": state["base_sha"], "cursor": state["cursor"], "tokens": state["tokens"],
            "metrics_sha256": state["metrics_sha"], "adamw_parameter_states": len(state["optimizer"]["state"]),
            "cpu_state_restore": "passed", "cuda_rng": "stored_only", "shutdown_authorized": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--watcher-sha256", required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, args.manifest, args.watcher_sha256, args.commit), sort_keys=True))


if __name__ == "__main__":
    main()
