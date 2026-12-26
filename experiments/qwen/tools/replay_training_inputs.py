"""Reconstruct R15 training counters from the pinned tokenizer without loading weights."""
from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
import platform
import random
from tempfile import TemporaryDirectory

from src import run
from src.data import checked_rows, digest, read_json, read_jsonl

Q = Path(__file__).resolve().parents[1]
ROOT = Q / "results/normal_t4_emulated_r15"
CONFIG = Q / "configs/f3.optimized.t4-r15.json"
FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")


def tokenize(tok, row):
    """Check the supervised boundary and invariance to changing the answer."""
    expected = tok.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                                       tokenize=True, add_generation_prompt=True, enable_thinking=False)
    if not expected:
        raise ValueError("empty question")
    # A deliberately inapplicable target. Never use it for training or evaluation.
    alt = {**row, "reference": "unrelated target 93147"}
    answer_ids = []
    for item in (row, alt):
        prompt, full, labels = run.ids_for(tok, item, "cpu", training=True)
        answer = tok.encode(item["reference"], add_special_tokens=False) + [tok.eos_token_id]
        if (len(answer) < 2 or prompt.tolist() != [expected] or full.tolist() != [expected + answer]
                or labels.tolist() != [[-100] * len(expected) + answer]):
            raise ValueError("answer entered the prompt, or the loss boundary changed")
        answer_ids.append(answer)
    if answer_ids[0] == answer_ids[1] or run.ids_for(tok, {"prompt": row["prompt"]}, "cpu").tolist() != [expected]:
        raise ValueError("the alternate target did not test the same question")
    return {"id": row["id"], "task": row["task"], "prompt_tokens": len(expected),
            "target_tokens": len(answer_ids[0]), "prompt_ids_sha256": digest(expected)}


def schedule(rows, cfg, seed):
    """Replay shuffled visits on CPU with a single EOS per accepted presentation."""
    n = len(rows)
    if not n or len(set(r["id"] for r in rows)) != n:
        raise ValueError("require distinct training rows")
    generator = random.Random(seed)
    order = list(range(n))
    epochs, visits = 0, 0
    per_step, accepted = [], []
    tokens, skips = 0, 0
    for _ in range(cfg["steps"]):
        for _ in range(cfg["grad_accum"]):
            for _ in range(2*n):
                if visits % n == 0:
                    generator.shuffle(order)
                    epochs += 1
                item = rows[order[visits % n]]
                visits += 1
                if item["prompt_tokens"] + item["target_tokens"] <= cfg["max_tokens"]:
                    accepted.append(item)
                    tokens += item["target_tokens"]
                    break
                skips += 1
            else:
                raise ValueError("no eligible row")
        per_step.append((tokens, skips))
    ids = [r["id"] for r in accepted]
    by_task = {}
    for task in sorted(set(r["task"] for r in rows)):
        sizes = [r["target_tokens"] for r in accepted if r["task"] == task]
        by_task[task] = {"presentations": len(sizes), "target_tokens": sum(sizes),
                         "target_length_counts": {str(k): v for k, v in sorted(Counter(sizes).items())}}
    return {"seed": seed, "epochs_started": epochs, "visited_rows": visits, "presentations": len(ids),
            "unique_ids": len(set(ids)), "accepted_id_sequence_sha256": digest(ids),
            "target_tokens": tokens, "length_skips": skips, "eos_tokens": len(ids),
            "eos_fraction_of_tokens": len(ids) / tokens,
            "eos_fraction_of_loss_coefficients": sum(1 / r["target_tokens"] for r in accepted) / len(ids),
            "tasks": by_task, "token_skip_counter_sha256": digest(per_step)}


def check_trace(replay, trace, cfg):
    pairs = [(v["target_tokens"], v["length_skips"]) for v in trace]
    if ([r["step"] for r in trace] != list(range(1, cfg["steps"] + 1))
            or any(type(v) is not int for pair in pairs for v in pair)
            or digest(pairs) != replay["token_skip_counter_sha256"]):
        raise ValueError("observed training counters differ from token replay")


def audit(data):
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("use offline CPU")
    commit = run.require_clean_checkout()
    cfg = run.read_config(CONFIG)
    receipt = read_json(ROOT / "model_receipt.json")
    log = ROOT / "seed_101/swpl_corr"
    reference = read_json(log / "measurement.json")
    if (cfg["tokenizer"] != {"id": receipt["repo_id"], "revision": receipt["revision"]}
            or read_json(data / "manifest.json") != read_json(ROOT / "manifest.json")
            or digest(cfg) != reference["checkpoint_report"]["config_sha"]
            or run.file_sha(log / "train_metrics.jsonl") != reference["metrics_file_sha256"]):
        raise ValueError("inconsistent tokenizer, row manifest, config or trace")
    raw = checked_rows(data, "train", cfg)
    import transformers
    import tokenizers
    from huggingface_hub import snapshot_download
    source = Path(snapshot_download(receipt["repo_id"], revision=receipt["revision"], local_files_only=True))
    # Isolate verified files so a stray local template cannot change the prompt.
    with TemporaryDirectory() as tmp:
        for name in FILES:
            dst = Path(tmp) / name
            dst.write_bytes((source / name).read_bytes())
            if run.file_sha(dst) != receipt["files"][name]["sha256"]:
                raise ValueError("tokenizer receipt mismatch")
        tok = transformers.AutoTokenizer.from_pretrained(tmp, local_files_only=True, trust_remote_code=False)
        if len(tok) != receipt["tokenizer_size"] or not isinstance(tok.eos_token_id, int):
            raise ValueError("wrong vocabulary or EOS")
        rows = [tokenize(tok, row) for row in raw]
    predictions = [schedule(rows, cfg, seed) for seed in cfg["seeds"]]
    if predictions[0]["seed"] != 101:
        raise ValueError("unexpected reference seed")
    check_trace(predictions[0], read_jsonl(log / "train_metrics.jsonl"), cfg)
    return {"scope": "OFFLINE_TRAIN_INPUT_RECONSTRUCTION", "commit": commit,
            "python": platform.python_version(), "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__, "training_code_sha": run.training_code_sha(),
            "tokenizer": cfg["tokenizer"], "files": {name: receipt["files"][name] for name in FILES},
            "config_sha256": digest(cfg), "training_file_sha256": read_json(ROOT / "manifest.json")["files"]["train"],
            "rows_checked": len(rows), "rows_and_prompt_hashes_sha256": digest(rows),
            "max_prompt_tokens": max(r["prompt_tokens"] for r in rows),
            "max_full_tokens": max(r["prompt_tokens"] + r["target_tokens"] for r in rows),
            "prompt_invariant_to_target_and_mask_verified": True,
            "checked_trace": {"seed": 101, "arm": "swpl_corr", "sha256": reference["metrics_file_sha256"]},
            "expected_schedules": predictions,
            "limits": "Reconstruction from code and inputs. Only the named trace is checked here. Counter agreement cannot identify every sample or establish absence of all leakage."}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.data)
    with args.out.open("x", encoding="utf-8", newline="\n") as dest:
        json.dump(result, dest, indent=2, sort_keys=True, allow_nan=False)
        dest.write("\n")
