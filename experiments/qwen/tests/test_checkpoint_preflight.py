from pathlib import Path
from types import SimpleNamespace

import pytest

from src import run
from src.data import digest, digest_bytes, manifest_key, make_row, write_json, write_jsonl


CONFIG = Path(__file__).resolve().parents[1] / "configs/f3.minimum.json"


def make_bundle(tmp_path, monkeypatch):
    cfg = run.read_config(CONFIG)
    commit, tree = "a" * 40, "b" * 64
    monkeypatch.setattr(run, "git_head", lambda: commit)
    monkeypatch.setattr(run, "code_tree_sha", lambda: tree)
    data = tmp_path / "data"
    data.mkdir()
    train = [make_row("gsm8k", "train", i, {"question": f"train {i}", "answer": "#### 1"})
             for i in range(2)]
    dev = [make_row("gsm8k", "train", i + 2, {"question": f"dev {i}", "answer": "#### 1"})
           for i in range(2)]
    write_jsonl(data / "train.jsonl", train)
    write_jsonl(data / "dev.jsonl", dev)
    manifest = {"source": manifest_key(cfg), "files": {
        split: digest_bytes((data / f"{split}.jsonl").read_bytes()) for split in ("train", "dev")}}
    write_json(data / "manifest.json", manifest)

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    controller = checkpoint / "controller.safetensors"
    controller.write_bytes(b"controller fixture")
    profile = {"provenance": {"git_commit": "d" * 40}, "variants": []}
    decision = {"profile_results_sha256": digest(profile), "selected_chunk": cfg["chunk"],
                "selected_recompute": cfg["recompute"]}
    optimization = {"profile_sha256": digest(profile), "decision_sha256": digest(decision),
                     "profile_commit": "d" * 40, "selected_chunk": cfg["chunk"],
                     "selected_recompute": cfg["recompute"]}
    write_json(checkpoint / "optimization_profile.json", profile)
    write_json(checkpoint / "optimization_decision.json", decision)
    run_info = {"command": "train", "arm": "swpl_corr", "seed": 101,
                "config_sha": digest(cfg), "git_commit": commit, "code_tree_sha": tree,
                "optimization": optimization}
    write_json(checkpoint / "run.json", run_info)
    write_json(checkpoint / "status.json", {"state": "complete"})
    write_json(checkpoint / "data_manifest.json", manifest)
    write_json(checkpoint / "checkpoint.json", {
        "arm": "swpl_corr", "seed": 101, "config_sha": digest(cfg),
        "base_sha": "c" * 64, "artifact_sha": run.file_sha(controller),
        "git_commit": commit, "code_tree_sha": tree, "optimization": optimization})
    args = SimpleNamespace(checkpoint=checkpoint, data=data, seed=101)
    return cfg, args, data


def test_checkpoint_preflight_validates_full_dev_artifact_before_model_load(tmp_path, monkeypatch):
    cfg, args, _ = make_bundle(tmp_path, monkeypatch)
    bundle = run.validate_checkpoint_bundle(cfg, args, "swpl_corr")
    assert bundle["info"]["base_sha"] == "c" * 64
    assert bundle["path"] == args.checkpoint.resolve()


def test_checkpoint_preflight_requires_the_exact_optimized_config(tmp_path, monkeypatch):
    cfg, args, _ = make_bundle(tmp_path, monkeypatch)
    cfg["chunk"] *= 2
    with pytest.raises(ValueError, match="checkpoint provenance mismatch"):
        run.validate_checkpoint_bundle(cfg, args, "swpl_corr")


def test_checkpoint_preflight_rejects_corrupt_unselected_train_split(tmp_path, monkeypatch):
    cfg, args, data = make_bundle(tmp_path, monkeypatch)
    with (data / "train.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("{}\n")
    with pytest.raises(ValueError, match="train data mismatch"):
        run.validate_checkpoint_bundle(cfg, args, "swpl_corr")


def test_checkpoint_preflight_rejects_wrong_artifact_provenance(tmp_path, monkeypatch):
    cfg, args, _ = make_bundle(tmp_path, monkeypatch)
    checkpoint_json = args.checkpoint / "checkpoint.json"
    info = run.read_json(checkpoint_json)
    info["git_commit"] = "d" * 40
    write_json(checkpoint_json, info)
    with pytest.raises(ValueError, match="provenance"):
        run.validate_checkpoint_bundle(cfg, args, "swpl_corr")


def test_checkpoint_preflight_rejects_tampered_optimization_evidence(tmp_path, monkeypatch):
    cfg, args, _ = make_bundle(tmp_path, monkeypatch)
    evidence = args.checkpoint / "optimization_profile.json"
    profile = run.read_json(evidence)
    profile["variants"].append({"tampered": True})
    write_json(evidence, profile)
    with pytest.raises(ValueError, match="optimization evidence checksum"):
        run.validate_checkpoint_bundle(cfg, args, "swpl_corr")
