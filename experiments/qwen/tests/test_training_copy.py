"""A local backup can be checked without interacting with the live training process."""
import json
import random

import pytest
import torch

from src import checkpoint_watch as watch, run
from src.data import digest, write_json
from tools.report_checkpoints import audit as audit_copies, changes
from tools.verify_training_copy import validate_order, verify


def test_permutation_replays_skips_exact_boundary_and_reshuffle():
    cfg = dict(grad_accum=1, steps=5, train_per_task=4, datasets={"arc": {}})
    rng = random.Random(101)
    order = list(range(4))
    rng.shuffle(order)
    state = dict(order=order, order_rng=rng.getstate(), step=3, skipped=1, cursor=4)
    validate_order(state, cfg, 101)
    rng.shuffle(order)
    state.update(order_rng=rng.getstate(), step=4, cursor=1)
    validate_order(state, cfg, 101)
    for mutation in ({"cursor": 2}, {"order": order[::-1]}, {"order_rng": random.Random(13).getstate()}):
        with pytest.raises(ValueError, match="replay"):
            validate_order({**state, **mutation}, cfg, 101)


@pytest.mark.parametrize("step", [0, 1])
def test_intermediate_cpu_copy_requires_external_digest_rng_and_optimizer(tmp_path, monkeypatch, step):
    folder = tmp_path / "lora_101"
    folder.mkdir()
    cfg = dict(shape=[4, 5], lora_rank=2, lr=.001, weight_decay=0., steps=4, grad_accum=1,
               datasets={"arc": {}}, train_per_task=4)
    data = {"files": {"train": "a"*64, "dev": "b"*64}}
    commit = "1"*40
    meta = dict(arm="lora", seed=101, command="train", base_sha="2"*64,
                git_commit=commit, code_tree_sha="3"*64, config_sha=digest(cfg))
    for name, value in {"config": cfg, "run": meta, "data_manifest": data, "status": {"state": "running"},
                        "environment": {}, "optimization_profile": {}, "optimization_decision": {}}.items():
        write_json(folder / (name + ".json"), value)
    model, optimizer = run.checkpoint_validation_components(cfg, "lora")
    metrics = b""
    if step:
        sum(p.square().mean() for p in model.parameters()).backward()
        optimizer.step()
        metrics = (json.dumps(dict(step=1, grad_norm=.1, loss=.2, target_tokens=6, length_skips=0))+"\n").encode()
    (folder / "train_metrics.jsonl").write_bytes(metrics)
    rng = random.Random(101)
    order = list(range(4))
    rng.shuffle(order)
    # This fixture exercises only the byte-array check. No CUDA generator is restored.
    state = run.rng_state()
    monkeypatch.setattr(run, "rng_state", lambda: state)
    for label, cuda_rng in (("present", [torch.zeros(4, dtype=torch.uint8)]), ("missing", None)):
        state["torch_cuda"] = cuda_rng
        run.save_training_state(folder / "training_state.pt", controller=model, optimizer=optimizer,
            step=step, order=order, cursor=step, skipped=0, tokens=step*6, order_rng=rng,
            metrics_offset=len(metrics), metrics_sha=run.metrics_chain_digest(metrics),
            config_sha=digest(cfg), data_sha=digest(data), code_sha=meta["code_tree_sha"], base_sha=meta["base_sha"])
        receipt = watch.export_milestone(folder, tmp_path / label, watch.observe_latest_checkpoint(folder), step)
        tag = receipt["tag"]
        assert tag == f"lora_101-after-{step:03d}"
        stem = tmp_path / label / tag / tag
        paths = (stem.with_suffix(".zip"), stem.with_suffix(".manifest.json"))
        with pytest.raises(ValueError, match="digest mismatch"):
            verify(*paths, "4"*64, commit)
        if cuda_rng is None:
            with pytest.raises(ValueError, match="CUDA RNG"):
                verify(*paths, receipt["archive_sha256"], commit)
        else:
            checked = verify(*paths, receipt["archive_sha256"], commit)
            assert checked["step"] == step and checked["cpu_state_restore"] == "passed"
            assert bool(checked["adamw_parameter_states"]) is bool(step)
            assert checked["cuda_rng"] == "stored_only" and checked["shutdown_authorized"] is False
            with pytest.raises(ValueError, match="identity mismatch"):
                verify(*paths, receipt["archive_sha256"], "5"*40)
            event = {"event": "checkpoint_published", "elapsed_seconds": 30.0,
                     **watch.observe_latest_checkpoint(folder)}
            published = {"event": "interim_copy_available", **receipt}
            events = tmp_path / "events.jsonl"
            def emit(*records):
                events.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
            emit(event, published)
            report = audit_copies(events, tmp_path / label, commit)
            assert report["last_observed_step"] == report["last_backed_up_step"] == step
            assert not report["terminal_copy_verified"] and not report["shutdown_authorized"]
            copy = report["copies"][0]
            if step:
                assert copy["change_from_initial"] is None and copy["last_update"]["target_tokens"] == 6
            else:
                assert copy["change_from_initial"]["changed"] == 0 and copy["last_update"] is None
            emit(event, {**published, "archive_sha256": "b"*64})
            with pytest.raises(ValueError, match="matching downloaded archive"):
                audit_copies(events, tmp_path / label, commit)
            emit({**event, "sha256": "b"*64}, published)
            with pytest.raises(ValueError, match="observed generation"):
                audit_copies(events, tmp_path / label, commit)
            emit(event, event, published)
            with pytest.raises(ValueError, match="publication order"):
                audit_copies(events, tmp_path / label, commit)


def test_copy_report_changes_are_over_parameter_values():
    left = {"a": torch.tensor([0., 2.]), "b": torch.tensor([1., 1.])}
    right = {"a": torch.tensor([0., 5.]), "b": torch.tensor([-3., 1.])}
    assert changes(left, right) == {"numel": 4, "changed": 2, "rms": 2.5, "max_abs": 4.}
    with pytest.raises(ValueError, match="state keys"):
        changes(left, {"b": right["b"]})
