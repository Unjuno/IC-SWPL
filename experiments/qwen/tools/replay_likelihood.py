"""Secondary, post-generation answer likelihood on the 640 original R15 development keys."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import fmean
import time
from zipfile import ZipFile

from safetensors.torch import load
import torch
from torch.nn.functional import cross_entropy

from src import run
from src.approval_budget import NORMAL_F3_ARMS
from src.data import digest, read_json, write_json
from tools.diagnose_dev_scoring import verified_log
from tools.normal_panel import EVIDENCE, METHODS, PLAN, Q, TASKS, panel
from tools.report_panel import report
from tools.verify_training_copy import verify

DESIGN = Q / "plans/r15-answer-likelihood.json"
ARMS = ("frozen", *METHODS)
CONTROLS = ("frozen", "swpl_corr_ind_eval", "swpl_corr_mean_eval")
COMPONENTS = ("with_eos", "content", "first_token", "eos")


def source(arm):
    return "swpl_corr" if arm in CONTROLS[1:] else arm


def checked_sources(a, spec, cfg):
    scores = report(a.baseline, [a.methods], a.data)
    train = read_json(a.training_report)
    plan, rows = panel(a.data, cfg)
    base = read_json(EVIDENCE / "smoke/summary.json")["base_sha"]
    if (digest(scores) != a.scores_sha256 or digest(train) != a.report_sha256
            or train["scope"] != "R15_NORMAL_TRAINING_RESOURCES"
            or train["seed"] != spec["seed"] or train["commit"] != spec["training_commit"]
            or train["base_sha"] != base or train["config_sha"] != digest(cfg)
            or not train["notebook_audit_sha256"] or not train["archive_sha256"]
            or [r["arm"] for r in train["arms"]] != list(NORMAL_F3_ARMS)
            or plan != read_json(PLAN) or digest(plan) != spec["panel_sha256"]
            or plan["draws_per_example"] != spec["draws_per_example"]
            or scores["requests"] != spec["request_count"] or len(scores["arms"]) != len(ARMS)
            or {r["arm"] for r in scores["arms"]} != set(ARMS)):
        raise ValueError("expected complete, matched training and score reports")
    states, artifacts = {}, {"frozen": None}
    for row in train["arms"]:
        arm = row["arm"]
        receipt = row["checkpoint_report"]
        final = receipt["copies"][-1]
        tag = f"{arm}_{spec['seed']}-terminal"
        if (final["tag"] != tag or not receipt["terminal_copy_verified"]
                or receipt["commit"] != train["commit"] or receipt["seed"] != train["seed"]
                or receipt["config_sha"] != train["config_sha"] or receipt["code_tree_sha"] != train["code_tree_sha"]):
            raise ValueError("unverified checkpoint receipt")
        path = next(p for p in sorted(a.copies.glob(f"{tag}*/{tag}.zip"))
                    if p.is_file() and run.file_sha(p) == final["archive_sha256"] and p.with_suffix(".manifest.json").is_file())
        witness = verify(path, path.with_suffix(".manifest.json"), final["archive_sha256"], train["commit"])
        with ZipFile(path) as bundle:
            data = bundle.read("controller.safetensors")
        artifacts[arm] = sha256(data).hexdigest()
        if (witness["arm"] != arm or witness["seed"] != train["seed"] or witness["status"] != "complete"
                or witness["step"] != cfg["steps"] or witness["base_sha"] != base
                or witness["generation_sha256"] != final["generation_sha256"]
                or artifacts[arm] != row["controller_sha256"]):
            raise ValueError("incorrect terminal artifact")
        states[arm] = load(data)
    requests = {}
    for entry in scores["arms"]:
        arm = entry["arm"]
        root = a.baseline if arm == "frozen" else a.methods
        folder = root / "panel" / f"{arm}_{spec['seed']}"
        env = read_json(folder / "environment.json")
        if (entry["commit"] != train["commit"] or entry["code_tree_sha"] != train["code_tree_sha"]
                or entry["config_sha"] != digest(cfg) or entry["seed"] != train["seed"]
                or entry["controller_sha"] != artifacts[source(arm)] or entry["base_sha"] != base
                or env["torch"] != spec["torch"] or env["torch_num_threads"] != spec["threads"]
                or env["packages"]["transformers"] != spec["transformers"] or env["device"] != "cpu"):
            raise ValueError("different evaluation release, device or controller")
        requests[arm] = verified_log(folder / "eval_items.jsonl", entry["log_sha256"])
    return rows, requests, states, base, artifacts


def components(logits, labels, prompt_len, scalar):
    targets = labels[0, prompt_len:]
    if (len(targets) < 2 or logits.shape[:2] != labels.shape or labels.shape[0] != 1
            or prompt_len < 1 or (labels[0, :prompt_len] != -100).any() or (targets < 0).any()):
        raise ValueError("expected one prompt with masked labels then answer and EOS")
    losses = cross_entropy(logits[0, prompt_len-1:-1].float(), targets, reduction="none")
    if (not torch.isfinite(losses).all() or not math.isclose(losses.mean().item(), float(scalar),
                                                              rel_tol=1e-5, abs_tol=1e-6)):
        raise ValueError("token losses disagree with the model")
    values = losses.tolist()
    return {"target_tokens": len(values), "with_eos": fmean(values), "content": fmean(values[:-1]),
            "first_token": values[0], "eos": values[-1]}


@torch.inference_mode()
def measure(h, row, item, cfg, seed):
    if (row["id"] != item["id"] or row["task"] != item["task"] or item["length_failure"]
            or not item["request_fits"] or item["answer_token_nll"] is not None or item["answer_tokens"] != 0):
        raise ValueError("requires an eligible draw with no generation-time NLL")
    prompt = run.ids_for(h.tok, {"prompt": row["prompt"]}, h.device)
    n = prompt.shape[1]
    if item["prompt_tokens"] != n or n + cfg["max_new_tokens"] > cfg["max_tokens"]:
        raise ValueError("prompt or eligibility changed")
    gen = run.rng_for(h.device, seed, h.arm, row["id"], item["draw"], "eval")
    eff = h.effective(prompt, gen)
    matrix = None if eff is None else sha256(eff.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    before = h.wrapper.bind_count if h.wrapper is not None else 0
    with h.bind(eff):
        p, full, labels = run.ids_for(h.tok, row, h.device, training=True)
        if (not torch.equal(prompt, p) or full.shape[1] > cfg["max_tokens"]
                or not torch.equal(full[:, n:], labels[:, n:]) or full[0, -1].item() != h.tok.eos_token_id):
            raise ValueError("target sequence mismatch")
        result = h.model(input_ids=full, labels=labels, use_cache=False)
        values = components(result.logits, labels, n, result.loss)
    if h.wrapper is not None and h.wrapper.bind_count != before + 1:
        raise ValueError("expected a single bind")
    return {"arm": h.arm, "id": row["id"], "task": row["task"], "draw": item["draw"],
            "prompt_tokens": n, "effective_weight_sha256": matrix, **values}


def keys(arm, rows, draws):
    return [(arm, r["task"], r["id"], i) for r in rows for i in range(draws[arm])]


def summarize(records, rows, spec):
    draws = spec["draws_per_example"]
    expected = [key for arm in ARMS for key in keys(arm, rows, draws)]
    if (len(expected) != spec["request_count"]
            or [(r["arm"], r["task"], r["id"], r["draw"]) for r in records] != expected):
        raise ValueError("missing, extra or unordered draw")
    lengths = {}
    items = defaultdict(list)
    for r in records:
        n = r["target_tokens"]
        if (type(n) is not int or n < 2 or lengths.setdefault(r["id"], n) != n
                or any(not math.isfinite(r[k]) or r[k] < 0 for k in COMPONENTS)
                or not math.isclose(r["with_eos"]*n, r["content"]*(n-1) + r["eos"], abs_tol=1e-8)
                or (n == 2 and r["content"] != r["first_token"])):
            raise ValueError("inconsistent target lengths or loss components")
        items[r["arm"], r["task"], r["id"]].append(r)
    values = {key: {k: fmean(v[k] for v in group) for k in COMPONENTS} for key, group in items.items()}
    outputs = {}
    for arm in ARMS:
        req = [r for r in records if r["arm"] == arm]
        total = sum(r["target_tokens"] for r in req)
        by_task = {}
        for task in TASKS:
            subset = [values[arm, task, r["id"]] for r in rows if r["task"] == task]
            by_task[task] = {k: fmean(v[k] for v in subset) for k in COMPONENTS}
        outputs[arm] = {"target_tokens": total, "requests": len(req),
                        "token_weighted_nll": math.fsum(r["target_tokens"]*r["with_eos"] for r in req)/total,
                        "tasks": by_task, "macro": {k: fmean(t[k] for t in by_task.values()) for k in COMPONENTS}}
    comparisons = {}
    for ctrl in CONTROLS:
        differences = {}
        for task in TASKS:
            ids = [r["id"] for r in rows if r["task"] == task]
            diff = [{k: values["swpl_corr", task, i][k]-values[ctrl, task, i][k] for k in COMPONENTS} for i in ids]
            differences[task] = {k: fmean(x[k] for x in diff) for k in COMPONENTS}
        comparisons[ctrl] = {"tasks": differences,
                             "macro": {k: fmean(t[k] for t in differences.values()) for k in COMPONENTS}}
    return {"arms": outputs, "correlated_minus_control": comparisons}


@torch.no_grad()
def execute(a):
    spec = read_json(DESIGN)
    cfg = run.read_config(Q / "configs/f3.optimized.t4-r15.json")
    env = run.environment(torch.device("cpu"))
    if (not a.execute or not a.approval_reference.strip() or a.plan_sha256 != digest(spec)
            or spec["training_code_sha256"] != run.training_code_sha()
            or os.getenv("CUDA_VISIBLE_DEVICES") != "" or os.getenv("HF_HUB_OFFLINE") != "1"
            or env["torch_num_threads"] != spec["threads"] or env["torch"] != spec["torch"]
            or env["packages"]["transformers"] != spec["transformers"]):
        raise ValueError("expected a matching approved offline CPU release and plan")
    commit = run.require_clean_checkout()
    a.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    status = {"scope": spec["name"], "commit": commit, "plan_sha256": digest(spec),
              "training_report_sha256": a.report_sha256, "score_report_sha256": a.scores_sha256,
              "approval_reference_sha256": digest(a.approval_reference),
              "generated_answers": 0, "deadline_seconds": spec["deadline_seconds"]}
    write_json(a.out / "status.json", {**status, "state": "running"})

    def check():
        if time.monotonic()-start >= spec["deadline_seconds"]:
            raise TimeoutError("CPU replay deadline exceeded")

    try:
        rows, requests, states, base, artifacts = checked_sources(a, spec, cfg)
        check()
        model, tok, device = run.load_model(cfg, "cpu", "frozen", allow_cpu_bf16_staging=True,
            required_host_dtype="bfloat16", local_files_only=True, artifact_dir=a.out)
        model.eval()
        if run.model_hash(model) != base:
            raise ValueError("frozen weights changed")
        path = a.out / "items.jsonl"
        with path.open("x", encoding="utf-8", newline="\n") as out:
            for arm in ARMS:
                check()
                h = run.Harness(cfg, model, tok, device, arm)
                try:
                    if arm != "frozen":
                        h.controller.load_state_dict(states[source(arm)], strict=True)
                        h.controller.eval()
                    draws = spec["draws_per_example"][arm]
                    inputs = [r for r in rows for _ in range(draws)]
                    for i, (row, item) in enumerate(zip(inputs, requests[arm], strict=True)):
                        check()
                        if item["draw"] != i % draws:
                            raise ValueError("wrong draw index")
                        rec = measure(h, row, item, cfg, spec["seed"])
                        out.write(json.dumps(rec, allow_nan=False, sort_keys=True) + "\n")
                        out.flush()
                    print(arm, len(inputs), "saved request keys", flush=True)
                finally:
                    if h.wrapper is not None:
                        model.model.layers[cfg["layer"]].mlp.down_proj = h.wrapper.base
        if run.model_hash(model) != base:
            raise ValueError("base changed during replay")
        checked = summarize([json.loads(line) for line in path.read_bytes().splitlines()], rows, spec)
        result = {**status, **checked, "base_sha": base, "controller_sha256": artifacts,
                  "items_sha256": run.file_sha(path), "torch": env["torch"], "threads": env["torch_num_threads"]}
        write_json(a.out / "summary.json", result)
        check()
        write_json(a.out / "status.json", {**status, "state": "complete", "elapsed_seconds": time.monotonic()-start,
                                          "result_sha256": digest(result)})
    except BaseException as exc:
        write_json(a.out / "status.json", {**status, "state": "failed", "elapsed_seconds": time.monotonic()-start,
                                          "error": type(exc).__name__})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "methods", "data", "training-report", "copies", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("scores-sha256", "report-sha256", "plan-sha256", "approval-reference"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--execute", action="store_true")
    execute(parser.parse_args())
