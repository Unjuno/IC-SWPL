import json
from pathlib import Path

import pytest

from src.artifact_transfer import (
    extract_runtime_artifacts,
    pack_runtime_artifacts,
    verify_runtime_artifacts,
)


def test_partial_checkpoint_bundle_roundtrips_with_provenance(tmp_path):
    source = tmp_path / "runs"
    run = source / "f3_minimum" / "train" / "swpl_corr_101"
    run.mkdir(parents=True)
    (run / "status.json").write_text('{"state":"failed"}\n', encoding="utf-8")
    (run / "training_state.step00000003.00000000000000000003.pt").write_bytes(
        b"optimizer and controller state\x00"
    )
    (run / "training_state.step00000003.00000000000000000003.pt.sha256").write_text(
        "evidence-sidecar\n", encoding="ascii"
    )
    output = tmp_path / "exports"

    packed = pack_runtime_artifacts(source, output, "failed-run")
    assert packed["file_count"] == 3
    assert verify_runtime_artifacts(packed["archive"], packed["manifest"])["verified"]

    destination = tmp_path / "recovered"
    report = extract_runtime_artifacts(packed["archive"], packed["manifest"], destination)
    assert report["verified"] is True
    assert (destination / "f3_minimum/train/swpl_corr_101/status.json").read_text() == '{"state":"failed"}\n'
    assert (destination / "f3_minimum/train/swpl_corr_101/training_state.step00000003.00000000000000000003.pt").read_bytes() == b"optimizer and controller state\x00"


def test_bundle_refuses_reused_tag_and_keeps_existing_export(tmp_path):
    source = tmp_path / "runs"
    source.mkdir()
    (source / "status.json").write_text("{}\n", encoding="utf-8")
    packed = pack_runtime_artifacts(source, tmp_path / "exports", "same")
    original = Path(packed["archive"]).read_bytes()
    with pytest.raises(FileExistsError, match="choose a new tag"):
        pack_runtime_artifacts(source, tmp_path / "exports", "same")
    assert Path(packed["archive"]).read_bytes() == original


def test_bundle_verifier_rejects_archive_tampering(tmp_path):
    source = tmp_path / "runs"
    source.mkdir()
    (source / "record.json").write_text('{"x":1}\n', encoding="utf-8")
    packed = pack_runtime_artifacts(source, tmp_path / "exports", "tamper")
    Path(packed["archive"]).write_bytes(Path(packed["archive"]).read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="checksum or manifest identity"):
        verify_runtime_artifacts(packed["archive"], packed["manifest"])


def test_bundle_verifier_rejects_unsafe_manifest_member(tmp_path):
    source = tmp_path / "runs"
    source.mkdir()
    (source / "record.json").write_text('{}\n', encoding="utf-8")
    packed = pack_runtime_artifacts(source, tmp_path / "exports", "unsafe")
    manifest_path = Path(packed["manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][0]["path"] = "../escape"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe artifact path"):
        verify_runtime_artifacts(packed["archive"], manifest_path)


def test_bundle_refuses_symlinks_and_output_inside_source(tmp_path):
    source = tmp_path / "runs"
    source.mkdir()
    (source / "record.json").write_text('{}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="outside the source tree"):
        pack_runtime_artifacts(source, source / "exports", "nested")
    try:
        (source / "linked.json").symlink_to(source / "record.json")
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is unavailable")
    with pytest.raises(ValueError, match="symlink"):
        pack_runtime_artifacts(source, tmp_path / "exports", "symlink")


def test_extractor_refuses_existing_destination(tmp_path):
    source = tmp_path / "runs"
    source.mkdir()
    (source / "record.json").write_text('{}\n', encoding="utf-8")
    packed = pack_runtime_artifacts(source, tmp_path / "exports", "existing")
    destination = tmp_path / "existing"
    destination.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        extract_runtime_artifacts(packed["archive"], packed["manifest"], destination)
