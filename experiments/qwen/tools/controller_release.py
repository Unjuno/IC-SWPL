"""Export the audited R15 controller and run one prompt offline without a dataset."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time
from zipfile import ZipFile

from safetensors.torch import load
import torch

from src import run
from src.approval_budget import NORMAL_F3_ARMS
from src.data import digest, read_json, write_json
from tools.normal_panel import EVIDENCE, Q
from tools.report_training import verify_handoff

ARM = "swpl_corr"
SEED = 101
TRAIN_COMMIT = "4266a0b0c67091b934c396e0e082e80ecac269d1"
LIBRARY = "5167b0d2c0d9c8ce2ab35ed2b5b562819f5e93b4c93c4a13fe8545288245cb47"
SCOPE = "R15_DEVELOPMENT_CONTROLLER"
CONFIG = Q / "configs/f3.optimized.t4-r15.json"
USER_RNG = "single-user-prompt-v1"


def provenance(report, expected, handoff, cfg):
    if (digest(report) != expected or report["scope"] != "R15_NORMAL_TRAINING_RESOURCES"
            or report["seed"] != SEED or report["commit"] != TRAIN_COMMIT
            or report["base_sha"] != read_json(EVIDENCE / "smoke/summary.json")["base_sha"]
            or report["config_sha"] != digest(cfg) or cfg != run.read_config(CONFIG)
            or not all(report[k] for k in ("archived_ledger_sha256", "notebook_audit_sha256",
                                           "budget_audit_sha256", "archive_sha256"))
            or [x["arm"] for x in report["arms"]] != list(NORMAL_F3_ARMS)):
        raise ValueError("expected a matching whole-seed R15 report")
    for row in report["arms"]:
        r = row["checkpoint_report"]
        if (not r["terminal_copy_verified"] or r["watcher_incidents"] or r["arm"] != row["arm"]
                or r["commit"] != TRAIN_COMMIT or r["seed"] != SEED or r["code_tree_sha"] != report["code_tree_sha"]
                or r["config_sha"] != digest(cfg) or row["updates"] != cfg["steps"]
                or r["copies"][-1]["status"] != "complete" or r["copies"][-1]["step"] != cfg["steps"]
                or r["copies"][-1]["arm"] != row["arm"] or r["copies"][-1]["seed"] != SEED
                or r["copies"][-1]["commit"] != TRAIN_COMMIT or r["copies"][-1]["cpu_state_restore"] != "passed"
                or r["copies"][-1]["base_sha"] != report["base_sha"]):
            raise ValueError("missing terminal evidence")
    learned = report["arms"][0]
    identity = {"arm": ARM, "seed": SEED, "git_commit": TRAIN_COMMIT,
                "code_tree_sha": report["code_tree_sha"], "base_sha": report["base_sha"],
                "config_sha": report["config_sha"]}
    if (not handoff["verified"] or handoff["archive_sha256"] != learned["handoff_sha256"]
            or handoff["run"] != identity):
        raise ValueError("handoff does not match the reviewed controller")
    return {**identity, "scope": SCOPE, "schema": 1, "config": cfg,
            "training_report_sha256": expected, "handoff_sha256": learned["handoff_sha256"],
            "controller_sha256": learned["controller_sha256"], "training_library_sha256": LIBRARY,
            "notebook_audit_sha256": report["notebook_audit_sha256"], "prompt_rng": USER_RNG}


def checked_bytes(raw, card):
    if sha256(raw).hexdigest() != card["controller_sha256"]:
        raise ValueError("different controller bytes")
    weights = load(raw)
    controller, _ = run.checkpoint_validation_components(card["config"], ARM)
    controller.load_state_dict(weights, strict=True)
    if (not all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in weights.values())
            or sum(t.numel() for t in weights.values()) != 90_782):
        raise ValueError("unexpected controller size, dtype or values")
    return weights


def export(report, expected, archive, out):
    release = run.require_clean_checkout()
    if run.training_code_sha() != LIBRARY:
        raise ValueError("use the pinned R15 release library")
    handoff = verify_handoff(archive, archive.with_suffix(".manifest.json"))
    if read_json(archive.with_suffix(".manifest.json"))["schema"] != 2:
        raise ValueError("a watcher-backed handoff is required")
    with ZipFile(archive) as z:
        cfg = json.loads(z.read("checkpoint/config.json"))
        raw = z.read("checkpoint/controller.safetensors")
    card = {**provenance(read_json(report), expected, handoff, cfg), "export_commit": release}
    checked_bytes(raw, card)
    out.mkdir(exist_ok=False, parents=True)
    with (out/"controller.safetensors").open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    write_json(out/"manifest.json", card)
    checked, _ = open_controller(out, digest(card))
    if checked != card:
        raise ValueError("controller export readback failed")
    print(digest(card))


def open_controller(root, expected):
    card = read_json(root/"manifest.json")
    if (digest(card) != expected or card["schema"] != 1 or card["scope"] != SCOPE
            or card["arm"] != ARM or card["seed"] != SEED or card["git_commit"] != TRAIN_COMMIT
            or card["config"] != run.read_config(CONFIG) or card["config_sha"] != digest(card["config"])
            or card["base_sha"] != read_json(EVIDENCE / "smoke/summary.json")["base_sha"]
            or card["prompt_rng"] != USER_RNG or card["training_library_sha256"] != LIBRARY
            or run.training_code_sha() != LIBRARY):
        raise ValueError("wrong manifest digest or model library")
    return card, checked_bytes((root/"controller.safetensors").read_bytes(), card)


def weight_id(x):
    return sha256(x.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@torch.inference_mode()
def generate(h, question):
    from src.distribution import stats
    if h.arm != ARM or h.device.type != "cpu" or not isinstance(question, str) or not question.strip():
        raise ValueError("expected a single nonempty prompt for the CPU controller")
    cfg = h.cfg
    prompt = run.ids_for(h.tok, {"prompt": question}, h.device)
    n = prompt.shape[1]
    if n + cfg["max_new_tokens"] > cfg["max_tokens"]:
        raise ValueError("prompt exceeds the registered context allowance")
    key = digest(question)
    start = time.monotonic()
    eff = h.effective(prompt, run.rng_for(h.device, SEED, ARM, key, 0, USER_RNG))
    construction = time.monotonic()-start
    sha = weight_id(eff)
    numbers = stats(h.wrapper.base.weight, eff, h.cap)
    if not 0 <= numbers["delta_max"] <= h.cap:
        raise ValueError("post-cast weight bound failed")
    before = h.wrapper.bind_count
    seen = 0

    def check(module, _inputs):
        nonlocal seen
        if module._effective is not eff:
            raise RuntimeError("generation changed or lost the bound matrix")
        seen += 1

    handle = h.wrapper.register_forward_pre_hook(check)
    try:
        with h.bind(eff):
            generated, wall, prefill, decode, calls = run.generate_wall_timed(
                h.model, h.tok, prompt, h.device, cfg["max_new_tokens"],
                attention_mask=torch.ones_like(prompt), assume_unpadded=True)
    finally:
        handle.remove()
    if (seen != calls or not 0 < calls <= cfg["max_new_tokens"] or h.wrapper.bind_count != before+1
            or h.wrapper._effective is not None or weight_id(eff) != sha):
        raise RuntimeError("generation did not preserve one matrix per request")
    return {"prompt_sha256": key, "prompt_tokens": n, "effective_weight_sha256": sha,
            "binding_count": h.wrapper.bind_count-before, "projection_calls": seen,
            "generation_forward_calls": calls, "construction_seconds": construction, "generation_seconds": wall,
            "prefill_seconds": prefill, "decode_seconds": decode, "weights": numbers,
            "answer": h.tok.decode(generated[0, n:], skip_special_tokens=True)}


@torch.no_grad()
def infer(a):
    if (not a.execute or not a.approval_reference.strip() or os.getenv("CUDA_VISIBLE_DEVICES") != ""
            or os.getenv("HF_HUB_OFFLINE") != "1" or torch.get_num_threads() != 4):
        raise ValueError("use an approved offline four-thread CPU request")
    release = run.require_clean_checkout()
    card, state = open_controller(a.controller, a.manifest_sha256)
    if release != card["export_commit"]:
        raise ValueError("run from the recorded inference release")
    question = a.prompt.read_text(encoding="utf-8")
    if not question.strip():
        raise ValueError("empty prompt")
    a.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    stamp = {"scope": "UNSCORED_USER_PROMPT", "commit": release, "controller_manifest": a.manifest_sha256,
             "approval_reference_sha256": digest(a.approval_reference), "prompt_sha256": digest(question),
             "device": "cpu", "threads": 4, "torch": str(torch.__version__), "max_seconds": 900}
    write_json(a.out/"status.json", {**stamp, "state": "running"})
    try:
        cfg = card["config"]
        model, tok, device = run.load_model(cfg, "cpu", "frozen", allow_cpu_bf16_staging=True,
            required_host_dtype=cfg["dtype"], local_files_only=True, artifact_dir=a.out)
        if run.model_hash(model) != card["base_sha"] or next(model.parameters()).dtype != torch.bfloat16:
            raise ValueError("wrong base model or dtype")
        h = run.Harness(cfg, model, tok, device, ARM)
        h.controller.load_state_dict(state, strict=True)
        h.controller.eval()
        h.model.eval()
        if time.monotonic()-start >= stamp["max_seconds"]:
            raise TimeoutError("offline request expired before generation")
        result = generate(h, question)
        if run.model_hash(model) != card["base_sha"]:
            raise RuntimeError("frozen base changed")
        elapsed = time.monotonic()-start
        if elapsed >= stamp["max_seconds"]:
            raise TimeoutError("offline request exceeded the cooperative time limit")
        write_json(a.out/"response.json", result)
        write_json(a.out/"status.json", {**stamp, "state": "complete", "base_sha": card["base_sha"],
                                         "elapsed_seconds": elapsed, "response_sha256": digest(result)})
    except BaseException as exc:
        write_json(a.out/"status.json", {**stamp, "state": "failed", "error": type(exc).__name__,
                                         "elapsed_seconds": time.monotonic()-start})
        raise
    print(result["answer"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    pack = commands.add_parser("export")
    for name in ("report", "handoff", "out"):
        pack.add_argument("--"+name, type=Path, required=True)
    pack.add_argument("--report-sha256", required=True)
    request = commands.add_parser("infer")
    for name in ("controller", "prompt", "out"):
        request.add_argument("--"+name, type=Path, required=True)
    request.add_argument("--manifest-sha256", required=True)
    request.add_argument("--approval-reference", required=True)
    request.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if args.action == "export":
        export(args.report, args.report_sha256, args.handoff, args.out)
    else:
        infer(args)
