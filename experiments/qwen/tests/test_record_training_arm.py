import json
import pytest

from src.data import digest, read_json, write_json
from tools import record_training_arm as rec


def test_whitelist_known_watcher_and_metric_fields():
    raw = (rec.EVIDENCE / "seed_101/first_update_events.jsonl").read_bytes()
    metrics = b'{"step":1,"loss":2,"grad_norm":1,"target_tokens":10,"length_skips":0}\n'
    rec.validate_log_fields(raw, metrics)
    row = json.loads(raw.splitlines()[0])

    def check(item, log=metrics):
        rec.validate_log_fields(json.dumps(item).encode(), log)
    with pytest.raises(ValueError):
        check({**row, "notes": "extra"})
    with pytest.raises(ValueError):
        check({**row, "generation": "unexpected"})
    with pytest.raises(ValueError):
        check(row, b'{"step":1}')
    item = dict(event="terminal_copy_available", status="complete", tag="det_101-terminal",
                archive_sha256="1"*64, step=100)
    check(item)
    with pytest.raises(ValueError):
        check({**item, "status": "failed"})


def test_terminal_audits_and_scope(tmp_path, monkeypatch):
    cfg = {"steps": 100}
    base = read_json(rec.EVIDENCE / "smoke/summary.json")["base_sha"]
    common = dict(seed=101, arm="det", base_sha=base, config_sha=digest(cfg), code_tree_sha="f"*64)
    receipt = dict(**common, commit="a"*40, copies=[{"base_sha": base}])
    model = tmp_path / "controller.safetensors"
    model.write_bytes(b"fixture")
    write_json(tmp_path / "checkpoint.json", dict(**common, git_commit=receipt["commit"],
               artifact_sha=rec.file_sha(model)))
    result = dict(fallback_generation=False, status="complete", uncheckpointed_log_bytes=0,
        step=100, configured_steps=100, base_sha=base, inference_artifact_sha256=rec.file_sha(model))
    write_json(tmp_path / "config.json", cfg)
    write_json(tmp_path / "checkpoint_audit.json", dict(state="passed", result=result))
    watch = dict(state="passed", command_exit_code=0, final_audit=result)
    write_json(tmp_path / "checkpoint_watch.json", watch)
    write_json(tmp_path / "resource_metrics.json",
               {"timing_components": {"optimizer_update_checkpoint_seconds_samples": [1]*100}})
    monkeypatch.setattr(rec, "summarize_run", lambda *a: ({"arm": "det"}, [(17, 0)]))
    row = rec.terminal(receipt, tmp_path)
    assert row["shutdown_authorized"] is row["seed_audit_included"] is False
    assert len(row["update_seconds"]) == 100
    for edit in (dict(command_exit_code=1), dict(final_audit={**result, "step": 99})):
        write_json(tmp_path / "checkpoint_watch.json", {**watch, **edit})
        with pytest.raises(ValueError):
            rec.terminal(receipt, tmp_path)
    write_json(tmp_path / "checkpoint_watch.json", watch)
    model.write_bytes(b"changed")
    with pytest.raises(ValueError):
        rec.terminal(receipt, tmp_path)


def test_no_measurement_for_partial_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(rec, "audit", lambda *a: {"terminal_copy_verified": False})
    with pytest.raises(ValueError):
        rec.prepare(tmp_path / "log", tmp_path / "copies", "0"*40, tmp_path / "publication")
    assert not (tmp_path / "publication").exists()
