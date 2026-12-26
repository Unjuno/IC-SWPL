"""Exercise the real frozen ledger with synthetic development responses and no model."""
import argparse
import json

import pytest
import torch

from src.data import digest, read_json, write_json
from tools import format_remainder as rem, normal_panel as panel
from tools.diagnose_dev_scoring import verified_log

PLAN = read_json(rem.REGISTERED)
SHA = "0d7dd823fcbc21c632b3f07429c9b7fe89cb1f7f7f45306f26de3f7da20a7001"


def test_diagnostic_conditions_locked_and_disjoint():
    assert digest(PLAN) == SHA
    old = verified_log(rem.R7 / "eval_items.jsonl", PLAN["prior_minimum_log_sha256"])
    keys = set(PLAN["ordered_ids"])
    assert not keys.intersection(x["id"] for x in old)
    assert not keys.intersection(read_json(rem.PLAN)["ordered_ids"])
    assert PLAN["requests_per_stage"] == len(keys) == 169
    assert PLAN["counts"] == {"arc": 85, "gsm8k": 84}
    assert PLAN["suffix"] == rem.SUFFIX == read_json(rem.LOCK)["suffix"]
    a, b = (PLAN["prompt_hashes"][m] for m in rem.MODES)
    assert len(a) == len(b) == len(keys) and all(i != j for i, j in zip(a, b))


def test_selection_independent_of_response_and_order():
    rows = [dict(id=f"{task}{i}", task=task) for task in rem.TASKS for i in range(128)]
    old = {f"{task}{i}" for task in rem.TASKS for i in range(32)}
    recent = {f"arc{i}" for i in range(27, 43)} | {f"gsm8k{i}" for i in range(28, 44)}
    selected = rem.remaining(rows, old, recent)
    trial = rem.remaining([{**r, "reference": "changed"} for r in reversed(rows)], old, recent)
    assert [x["id"] for x in trial] == [x["id"] for x in selected]
    with pytest.raises(ValueError):
        rem.remaining(rows, old, set())


def test_only_one_frozen_request_per_variant_and_strict_audit(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    monkeypatch.setattr(rem.run, "require_clean_checkout", lambda: "a"*40)
    monkeypatch.setattr(rem.run, "git_head", lambda: "a"*40)
    monkeypatch.setattr(rem.run, "code_tree_sha", lambda: "f"*64)
    fixture = [dict(id=k, task=k.split(":")[0], labels=["A", "B"],
                    reference="A" if k.startswith("arc:") else "2") for k in PLAN["ordered_ids"]]
    monkeypatch.setattr(panel, "panel", lambda *a: (read_json(rem.PLAN), []))
    monkeypatch.setattr(rem, "design", lambda *a: (PLAN, {m: fixture for m in rem.MODES}))
    data = tmp_path / "data"
    write_json(data / "manifest.json", read_json(rem.EVIDENCE / "manifest.json"))
    base = read_json(rem.EVIDENCE / "smoke/summary.json")["base_sha"]
    seen = []

    def fake(args, cfg, out):
        assert args.device == "cpu" and args.split == "dev" and args.arm == "frozen"
        assert args.evaluation_dtype == "bfloat16" and args.checkpoint is None
        mode = read_json(out / "panel.json")["variant"]
        seen.append(mode)
        good = mode == "reminder"
        items = [dict(id=r["id"], task=r["task"], draw=0, request_fits=True,
                      length_failure=False, answer=r["reference"] if good else "", success=good,
                      generation_forward_calls=1) for r in args._shared_rows]
        path = out / "eval_items.jsonl"
        path.write_text("".join(json.dumps(x)+"\n" for x in items), encoding="utf-8")
        write_json(out / "environment.json", {"device": "cpu", "torch_num_threads": 4})
        write_json(out / "summary.json", dict(examples=169, draws=169, base_sha=base,
            evaluation_base_sha=base, task_accuracy={t: int(good) for t in rem.TASKS},
            checkpoint_artifact_sha=None, evaluation_total_seconds=1, evaluation_dtype="bfloat16",
            eval_items_sha256=rem.run.file_sha(path)))

    monkeypatch.setattr(rem.run, "evaluate", fake)
    args = argparse.Namespace(data=data, out=tmp_path / "run", execute=True, approval_reference="unit",
                              plan_sha256="bad")
    with pytest.raises(ValueError):
        rem.execute(args)
    assert not args.out.exists()
    args.plan_sha256 = SHA
    rem.execute(args)
    assert seen == list(rem.MODES)
    report = rem.report(args.out, data)
    assert report["transitions"]["format"]["arc"]["reminder_only"] == 85
    assert report["transitions"]["protocol"]["gsm8k"]["reminder_only"] == 84
    wrong = args.out / "original/panel/frozen_101/panel.json"
    write_json(wrong, {**read_json(wrong), "variant": "reminder"})
    with pytest.raises(ValueError):
        rem.report(args.out, data)
