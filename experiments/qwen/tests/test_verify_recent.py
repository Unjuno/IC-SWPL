"""Exercise a host backup racing a further metric append, without a GPU."""
import json
from pathlib import Path
import random

import pytest
import torch

from src import checkpoint_watch as watch, run
from src.data import digest, write_json
from tools.verify_recent import check


def test_watcher_bound_host_copy_preserves_later_log_without_treating_it_as_saved(tmp_path, monkeypatch):
    folder = tmp_path / "lora_101"
    folder.mkdir()
    cfg = dict(shape=[4, 5], lora_rank=2, lr=.001, weight_decay=0., steps=4,
               grad_accum=1, datasets={"arc": {}}, train_per_task=4)
    data = {"files": {"train": "a"*64, "dev": "b"*64}}
    meta = dict(arm="lora", seed=101, command="train", base_sha="2"*64,
                git_commit="1"*40, code_tree_sha="3"*64, config_sha=digest(cfg))
    objects = {"config": cfg, "run": meta, "data_manifest": data, "status": {"state": "running"},
               "environment": {}, "optimization_profile": {}, "optimization_decision": {}}
    for name, obj in objects.items():
        write_json(folder / (name + ".json"), obj)
    controller, opt = run.checkpoint_validation_components(cfg, "lora")
    rng = random.Random(101)
    order = list(range(4))
    rng.shuffle(order)
    state = run.rng_state()
    state["torch_cuda"] = [torch.zeros(4, dtype=torch.uint8)]
    monkeypatch.setattr(run, "rng_state", lambda: state)
    events, metrics = folder / "events.jsonl", folder / "train_metrics.jsonl"
    raw = b""
    log = []
    for step in range(2):
        if step:
            sum(p.square().mean() for p in controller.parameters()).backward()
            opt.step()
            raw = (json.dumps(dict(step=1, grad_norm=.1, loss=.2, target_tokens=6, length_skips=0))+"\n").encode()
        metrics.write_bytes(raw)
        run.save_training_state(folder/"training_state.pt", controller=controller, optimizer=opt,
            step=step, order=order, cursor=step, skipped=0, tokens=step*6, order_rng=rng,
            metrics_offset=len(raw), metrics_sha=run.metrics_chain_digest(raw), config_sha=digest(cfg),
            data_sha=digest(data), code_sha=meta["code_tree_sha"], base_sha=meta["base_sha"])
        snapshot = watch.observe_latest_checkpoint(folder)
        log.append(dict(event="checkpoint_published", **snapshot))
        if not step:
            receipt = watch.export_milestone(folder, tmp_path / "t", snapshot, 0)
            tag = receipt["tag"]
            log.append(dict(event="interim_copy_available", **receipt))
            initial = tmp_path / "t" / tag / (tag+".zip")
    payload = folder / snapshot["generation"]
    sidecar = Path(str(payload)+".sha256")
    inputs = initial, receipt["archive_sha256"], meta["git_commit"], events, payload, metrics
    events.write_text("".join(json.dumps(x)+"\n" for x in log), encoding="utf-8")
    metrics.write_bytes(raw+b'{"step":2')
    ok = check(*inputs)
    assert ok["step"] == 1 and ok["metrics_offset"] == len(raw) and metrics.read_bytes() != raw
    assert ok["host_restore"] == "passed" and ok["cuda_rng"] == "stored_only"
    assert ok["terminal_audit"] is ok["shutdown_authorized"] is ok["resume_authorized"] is False
    for p, change in ((events, events.read_bytes()+b'{"event":"terminal_copy_available"}\n'),
                      (events, events.read_bytes().replace(tag.encode(), b"bad")),
                      (payload, b"x"+payload.read_bytes()[1:]), (sidecar, b"bad"), (metrics, raw[:-1])):
        old = p.read_bytes()
        p.write_bytes(change)
        with pytest.raises(ValueError):
            check(*inputs)
        p.write_bytes(old)

    # Exercise the optional host collector against the same live state.
    import shutil
    from tools.collect_milestones import collect_recent
    from src.approval_budget import NORMAL_F3_ARMS
    host = tmp_path / "downloads"
    config = dict(approved=True, seed=101, gpu="Tesla T4", approval_reference="fixture",
                  arms=list(NORMAL_F3_ARMS), scope_kind="normal_f3_seed_t4_101",
                  approved_total_runtime_seconds=58500, scope_started_unix_seconds=1,
                  source_commit=meta["git_commit"], session_name="ic-swpl-test")
    (host / "events").mkdir(parents=True)
    shutil.copyfile(events, host / "events" / events.name)
    shutil.copytree(initial.parent, host / "transfers" / tag)
    row = dict(arm="lora", step=1, events=events.name, copies=[0], terminal=False)

    def fetch(src, dst):
        assert "/train/lora_101/" in src
        shutil.copyfile(folder / Path(src).name, dst)

    assert collect_recent(config, host, row, fetch) == 1
    stored = host / "recent" / "lora_101" / payload.name
    assert json.loads((stored / "report.json").read_text()) == ok
    assert collect_recent(config, host, row, fetch) is None
    assert collect_recent(config, host, dict(row, copies=[1]), fetch) is None
    assert collect_recent(config, host, dict(row, terminal=True), fetch) is None
