"""Exercise the Notebook 06 CLI adapter without Colab, model loading or an actual launch."""
import json
from pathlib import Path

import pytest

from src.data import digest
from tools import t4_notebook_stage as stage


def obj(mode="preview"):
    base = {"mode": mode, "commit": "a"*40, "training_sha": "b"*64, "reference": "scope-x",
            "approved": True, "allow_emulated_bf16": True, "start": 123, "seed": 101}
    if mode != "profile":
        base.update(profile_ref="scope-p", seed=102, previous_report_sha256="c"*64)
    if mode == "train":
        base["commands_digest"] = "d"*64
    return base


@pytest.mark.parametrize(("mode", "cells"), (("profile", [1,3,6,7]), ("preview", [1,3,6,9]),
                                              ("train", [1,3,6,9,16,17,18])))
def test_only_expected_cells_and_stage_settings(tmp_path, mode, cells):
    import hashlib
    record = obj(mode)
    code = stage.stage_code(json.loads(stage.BOOK.read_text(encoding="utf-8")), record)
    assert list(code) == cells
    assert True in code[1].co_consts
    ns = dict(Q=stage.Q, RUNS=tmp_path, RUNTIME={"gpu": "Tesla T4"}, ALLOW_EMULATED_BF16=True,
              TAG="qwen3_4b_bf16_emulated", hashlib=hashlib)
    exec(code[3], ns)
    assert ns["STAGE"] == ("profile" if mode == "profile" else "primary")
    assert ns["SEED"] == record["seed"] and ns["RUN_NORMAL_TRAINING"] is False
    assert ns["RUN_PROFILE"] is (mode == "profile")
    assert ns["RUN_PRIMARY_TRAINING"] is (mode == "train")
    assert ns["GPU_APPROVAL"]["scope_started_unix_seconds"] == record["start"]
    assert ns["GPU_APPROVAL"]["reference"] == record["reference"]
    assert ns["GPU_APPROVAL"]["approved"] is True
    assert ns["GPU_APPROVAL"]["total_seconds"] == (14400 if mode == "profile" else 16200)
    assert ns["REVIEWED_PRIMARY_SHA"] == record.get("commands_digest", "")
    assert ns["PREVIOUS_REPORT_SHA"] == record.get("previous_report_sha256", "")
    assert ns["PROFILE_REFERENCE"] == record.get("profile_ref", "")


def test_request_defaults_and_drift_fail_closed():
    for change in [{"approved": False}, {"allow_emulated_bf16": False}, {"start": True},
                   {"seed": 101}, {"reference": "x'\nvalue"}, {"reference": "scope-p"},
                   {"other": "field"}, {"commit": "a" * 39}, {"previous_report_sha256": ""}]:
        with pytest.raises(ValueError):
            stage.request({**obj(), **change})
    with pytest.raises(ValueError):
        stage.request({**obj(), "mode": "train"})
    book = json.loads(stage.BOOK.read_text(encoding="utf-8"))
    book["cells"][3]["source"].append("RUN_PRIMARY_TRAINING=False")
    with pytest.raises(ValueError):
        stage.stage_code(book, obj("train"))
    if stage.ROOT != Path("/content/IC-SWPL"):
        with pytest.raises(RuntimeError):
            stage.execute(obj())


def test_a_changed_command_cannot_pass_review(tmp_path):
    file = tmp_path / "commands.json"
    generated = [["python", "-m", "src.checkpoint_watch", "--", "train"]]
    stage.reviewed(generated, file, obj())
    with pytest.raises(FileExistsError):
        stage.reviewed(generated, file, obj())
    approved = {**obj("train"), "commands_digest": digest(generated)}
    stage.reviewed(generated, file, approved)
    with pytest.raises(ValueError, match="preview"):
        stage.reviewed(generated, file, obj("train"))
    with pytest.raises(ValueError):
        stage.reviewed([["python", "train"]], file, approved)
    with pytest.raises(ValueError):
        stage.reviewed(generated + generated, file, approved)
    file.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="preview"):
        stage.reviewed(generated, file, approved)
