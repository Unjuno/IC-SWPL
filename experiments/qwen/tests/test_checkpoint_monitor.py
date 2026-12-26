import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

import pytest

import src.checkpoint_watch as watch


def test_deadline_parser_accepts_integral_decimal_and_rejects_fractional_seconds():
    assert watch._deadline_seconds("2700.0") == 2700
    assert watch._deadline_seconds("2700") == 2700
    with pytest.raises(argparse.ArgumentTypeError, match="whole number of seconds"):
        watch._deadline_seconds("2700.5")
    with pytest.raises(argparse.ArgumentTypeError, match="whole number of seconds"):
        watch._deadline_seconds("0")


def test_observe_latest_checkpoint_requires_published_pointer_and_valid_sidecar(tmp_path):
    payload = tmp_path / "training_state.step00000001.00000000000000000001.pt"
    payload.write_bytes(b"checkpoint fixture")
    sha = hashlib.sha256(payload.read_bytes()).hexdigest()
    (tmp_path / (payload.name + ".sha256")).write_text(f"{sha}  {payload.name}\n", encoding="ascii")
    (tmp_path / "training_state.pt.latest").write_text(payload.name + "\n", encoding="ascii")

    assert watch.observe_latest_checkpoint(tmp_path) == {
        "generation": payload.name, "step": 1, "sha256": sha, "bytes": len(b"checkpoint fixture")}

    (tmp_path / (payload.name + ".sha256")).write_text("bad checksum  " + payload.name + "\n", encoding="ascii")
    assert watch.observe_latest_checkpoint(tmp_path) is None


def test_observe_latest_checkpoint_ignores_temporary_or_malformed_generations(tmp_path):
    (tmp_path / "training_state.pt.latest").write_text("training_state.step00000001.pt.tmp\n", encoding="ascii")
    assert watch.observe_latest_checkpoint(tmp_path) is None


def test_running_milestone_roundtrip_uses_only_the_published_metrics(tmp_path):
    import torch
    from src.run import load_training_state, save_training_state, metrics_chain_digest
    from src.artifact_transfer import extract_runtime_artifacts

    folder = tmp_path / "swpl_corr_101"
    folder.mkdir()
    for name in ("config", "environment", "data_manifest", "optimization_profile", "optimization_decision"):
        watch.write_json(folder / (name + ".json"), {})
    watch.write_json(folder / "status.json", {"state": "running"})
    watch.write_json(folder / "run.json", {"command": "train", "arm": "swpl_corr", "seed": 101})
    model = torch.nn.Linear(4, 3)
    opt = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 4)).square().mean().backward()
    opt.step()
    metrics = b'{"step":1}\n'
    log = folder / "train_metrics.jsonl"
    log.write_bytes(metrics)
    provenance = dict(base_sha="a"*64, config_sha="b"*64, data_sha="c"*64, code_sha="d"*64)
    checkpoint = folder / "training_state.pt"
    save_training_state(checkpoint, controller=model, optimizer=opt, step=1, **provenance,
                        order=[0, 1], cursor=1, skipped=0, tokens=2, order_rng=random.Random(3),
                        metrics_offset=len(metrics), metrics_sha=metrics_chain_digest(metrics))
    snapshot = watch.observe_latest_checkpoint(folder)
    newer = metrics + b'{"step":2}\n'
    log.write_bytes(newer)
    save_training_state(checkpoint, controller=model, optimizer=opt, step=2, **provenance,
                        order=[0, 1], cursor=0, skipped=0, tokens=4, order_rng=random.Random(3),
                        metrics_offset=len(newer), metrics_sha=metrics_chain_digest(newer))
    target = tmp_path / "exports"
    report = watch.export_milestone(folder, target, snapshot, 1)
    with pytest.raises(ValueError, match="invalid milestone"):
        watch.export_milestone(folder, target, snapshot, 0)
    tag = report["tag"]
    assert tag == "swpl_corr_101-after-001"
    restored = tmp_path / "restored"
    result = extract_runtime_artifacts(target / tag / (tag + ".zip"),
                                       target / tag / (tag + ".manifest.json"), restored)
    assert result["archive_sha256"] == report["archive_sha256"]
    assert watch.observe_latest_checkpoint(restored) == snapshot
    assert watch.observe_latest_checkpoint(folder)["step"] == 2 and log.read_bytes() == newer
    assert (restored / "train_metrics.jsonl").read_bytes() == metrics
    assert watch.read_json(restored / "milestone.json")["terminal_audit"] is False
    assert watch.read_json(restored / "status.json")["state"] == "running"
    copy = torch.nn.Linear(4, 3)
    new_opt = torch.optim.AdamW(copy.parameters())
    state = load_training_state(restored / "training_state.pt", controller=copy, optimizer=new_opt,
                                device=torch.device("cpu"), **provenance)
    assert state["step"] == 1 and len(new_opt.state) == len(opt.state)
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), copy.parameters()))
    with pytest.raises(FileExistsError):
        watch.export_milestone(folder, target, snapshot, 1)
    with pytest.raises(ValueError, match="outside"):
        watch.export_milestone(folder, folder / "nested", snapshot, 1)
    log.write_bytes(b'{"step":2}\n')
    with pytest.raises(ValueError, match="log prefix"):
        watch.export_milestone(folder, tmp_path / "bad-log", snapshot, 1)
    (folder / snapshot["generation"]).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="differs"):
        watch.export_milestone(folder, tmp_path / "bad-state", snapshot, 1)


def test_cli_forwards_generated_training_command_after_separator(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(watch, "run_monitored",
                        lambda command, run_dir, **kwargs: captured.update(
                            command=command, run_dir=run_dir, **kwargs) or 0)
    monkeypatch.setattr(sys, "argv", ["checkpoint_watch", "--run-dir", str(tmp_path / "run"),
        "--deadline-seconds", "2700", "--poll-seconds", "5", "--milestone-root", str(tmp_path / "milestones"), "--",
        sys.executable, "-m", "src.run", "train", "--config", "f3.minimum.json", "--execute"])

    with pytest.raises(SystemExit) as exited:
        watch.main()

    assert exited.value.code == 0
    assert captured["command"] == [sys.executable, "-m", "src.run", "train",
                                    "--config", "f3.minimum.json", "--execute"]
    assert captured["run_dir"] == str(tmp_path / "run")
    assert captured["deadline_seconds"] == 2700 and captured["poll_seconds"] == 5
    assert captured["milestone_root"] == tmp_path / "milestones"


def test_monitor_wait_is_bounded_by_deadline_and_wakes_on_worker_exit(tmp_path, monkeypatch):
    run_dir = tmp_path / "train" / "swpl_corr_101"
    run_dir.mkdir(parents=True)
    generation = "training_state.step00000001.00000000000000000001.pt"
    sha = "a" * 64
    snapshot = {"generation": generation, "step": 1, "sha256": sha, "bytes": 123}
    independent = {"run_dir": str(run_dir), "status": "complete", "arm": "swpl_corr",
                   "seed": 101, "configured_steps": 1, "step": 1, "timestamp": 1,
                   "path": run_dir / generation, "sha256": sha, "metrics_offset": 1,
                   "metrics_sha256": "b" * 64, "uncheckpointed_log_bytes": 0,
                   "base_sha": "c" * 64, "fallback_generation": False,
                   "inference_artifact_sha256": "d" * 64}

    class FinishedProcess:
        returncode = None
        waits = []

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            self.waits.append(timeout)
            self.returncode = 0
            return self.returncode

        def send_signal(self, _signal):
            raise AssertionError("completed fixture worker should not be signaled")

    process = FinishedProcess()
    monkeypatch.setattr(watch.subprocess, "Popen", lambda *a, **kw: process)
    monkeypatch.setattr(watch, "observe_latest_checkpoint", lambda _: snapshot)
    monkeypatch.setattr(watch, "verify_shutdown_audit", lambda _: independent)

    assert watch.run_monitored(["fixture-train"], run_dir, deadline_seconds=5,
                               poll_seconds=60, milestone_root=tmp_path/"bundles") == 0

    assert 0 < process.waits[0] <= 5
    assert process.waits[1] is None
    tag = "swpl_corr_101-terminal"
    target = tmp_path / "bundles" / tag
    verified = watch.verify_runtime_artifacts(target/(tag+".zip"), target/(tag+".manifest.json"))
    log = (run_dir.parent / "swpl_corr_101.checkpoint-watch.jsonl").read_text().splitlines()
    assert json.loads(log[-1]) == {"event":"terminal_copy_available", "tag":tag, "status":"complete",
                                  "step":1,"archive_sha256":verified["archive_sha256"]}


def test_shutdown_gate_requires_cli_and_independent_audits_to_match(tmp_path, monkeypatch):
    result = {"run_dir": str(tmp_path), "status": "failed", "arm": "swpl_corr",
              "seed": 101, "configured_steps": 10, "step": 1, "timestamp": 1,
              "path": tmp_path / "training_state.step00000001.00000000000000000001.pt",
              "sha256": "a" * 64, "metrics_offset": 1, "metrics_sha256": "b" * 64,
              "uncheckpointed_log_bytes": 0, "base_sha": "c" * 64,
              "fallback_generation": False}
    (tmp_path / "checkpoint_audit.json").write_text(json.dumps({
        "state": "passed", "result": {**result, "path": str(result["path"])}}), encoding="utf-8")
    monkeypatch.setattr(watch, "audit_training_checkpoint", lambda _: result)

    assert watch.verify_shutdown_audit(tmp_path) == result

    result["step"] = 0
    with pytest.raises(ValueError, match="disagree on step"):
        watch.verify_shutdown_audit(tmp_path)
    result["step"] = 1
    result["fallback_generation"] = True
    with pytest.raises(ValueError, match="disagree on fallback_generation"):
        watch.verify_shutdown_audit(tmp_path)


def test_shutdown_gate_rejects_missing_or_failed_cli_audit(tmp_path):
    (tmp_path / "checkpoint_audit.json").write_text(json.dumps({"state": "failed"}), encoding="utf-8")
    with pytest.raises(ValueError, match="absent or did not pass"):
        watch.verify_shutdown_audit(tmp_path)


def test_monitoring_code_is_provenanced_without_invalidating_training_profile(monkeypatch):
    import src.run as run

    training_files = []
    monkeypatch.setattr(run, "code_tree_file_sha",
                        lambda path: training_files.append(Path(path).name) or "a" * 64)
    run.training_code_sha()
    assert "checkpoint_watch.py" not in training_files
    assert training_files

    full_tree_files = []
    monkeypatch.setattr(run, "code_tree_file_sha",
                        lambda path: full_tree_files.append(Path(path).name) or "b" * 64)
    run.code_tree_sha()
    assert "checkpoint_watch.py" in full_tree_files
    assert "job_watch.py" not in training_files
    assert "job_watch.py" in full_tree_files


def test_training_code_hash_normalizes_crlf_and_lf(tmp_path, monkeypatch):
    import src.run as run

    root=tmp_path/"qwen"
    src=root/"src"
    src.mkdir(parents=True)
    (src/"module.py").write_bytes(b"value = 1\r\n")
    monkeypatch.setattr(run.Path, "resolve", lambda self: root/"src"/"run.py")
    # Keep path discovery narrow while preserving the production hash code.
    monkeypatch.setattr(run.Path, "rglob", lambda self,pattern: [src/"module.py"]
                        if self==root/"src" else [])
    digest_inputs=[]
    real_digest=run.digest
    def capture_digest(value):
        digest_inputs.append(value)
        return real_digest(value)
    monkeypatch.setattr(run,"digest",capture_digest)
    (src/"module.py").write_bytes(b"value = 1\r\n")
    crlf_sha=run.training_code_sha()
    assert "src/module.py" in digest_inputs[-1]
    (src/"module.py").write_bytes(b"value = 1\n")
    assert run.training_code_sha()==crlf_sha


def test_monitored_command_records_checkpoint_and_requires_terminal_audit(tmp_path, monkeypatch):
    run_dir = tmp_path / "train" / "swpl_corr_101"
    generation = "training_state.step00000001.00000000000000000001.pt"
    payload = run_dir / generation
    sha = hashlib.sha256(b"fixture state").hexdigest()
    independent = {"run_dir": str(run_dir), "status": "failed", "arm": "swpl_corr",
                   "seed": 101, "configured_steps": 10, "step": 1, "timestamp": 1,
                   "path": payload, "sha256": sha, "metrics_offset": 1,
                   "metrics_sha256": "b" * 64, "uncheckpointed_log_bytes": 0,
                   "base_sha": "c" * 64, "fallback_generation": False}
    monkeypatch.setattr(watch, "audit_training_checkpoint", lambda _: independent)
    child = """
import hashlib, json, pathlib, sys, time
folder=pathlib.Path(sys.argv[1]); folder.mkdir(parents=True)
name='training_state.step00000001.00000000000000000001.pt'
payload=folder/name; payload.write_bytes(b'fixture state')
sha=hashlib.sha256(payload.read_bytes()).hexdigest()
time.sleep(2)
(folder/(name+'.sha256')).write_text(sha+'  '+name+'\\n',encoding='ascii')
(folder/'training_state.pt.latest').write_text(name+'\\n',encoding='ascii')
result={'run_dir':str(folder),'status':'failed','arm':'swpl_corr','seed':101,'configured_steps':10,'step':1,'timestamp':1,'path':str(payload),'sha256':sha,'metrics_offset':1,'metrics_sha256':'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb','uncheckpointed_log_bytes':0,'base_sha':'cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc','fallback_generation':False}
(folder/'checkpoint_audit.json').write_text(json.dumps({'state':'passed','result':result}),encoding='utf-8')
print('fixture worker done',flush=True)
time.sleep(2)
"""

    assert watch.run_monitored([sys.executable, "-c", child, str(run_dir)], run_dir,
                               deadline_seconds=30, poll_seconds=1) == 0

    records = [json.loads(line) for line in (tmp_path / "train" / "swpl_corr_101.checkpoint-watch.jsonl").read_text().splitlines()]
    assert [(item["event"], item["step"]) for item in records
            if item["event"].startswith("checkpoint_published")] == [("checkpoint_published", 1)]
    report = json.loads((run_dir / "checkpoint_watch.json").read_text())
    assert report["state"] == "passed" and report["final_audit"]["sha256"] == sha
