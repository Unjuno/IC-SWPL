import json
import sys
import types

from src.data import (checked_rows, digest_bytes, prepare, read_json, read_jsonl,
                      write_json, write_jsonl)


def _gsm_rows(count):
    return [{"question": f"Synthetic arithmetic item {i}: compute {i}+1.",
             "answer": f"reasoning #### {i + 1}"}
            for i in range(count)]


def _arc_rows(count, split):
    return [{"question": f"Synthetic science item {split}-{i}.",
             "choices": {"label": ["A", "B"], "text": ["first", "second"]},
             "answerKey": "A"}
            for i in range(count)]


def test_prepare_is_revision_pinned_train_dev_only_and_reproducible(tmp_path, monkeypatch):
    from pathlib import Path

    config_path = Path(__file__).resolve().parents[1] / "configs/f3.minimum.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    calls = []

    def fake_load_dataset(dataset_id, subset, *, revision, split, streaming):
        calls.append((dataset_id, subset, revision, split, streaming))
        assert revision == config["datasets"]["gsm8k" if dataset_id == "openai/gsm8k" else "arc"]["revision"]
        assert streaming is True
        if split != "train" and not (dataset_id == "allenai/ai2_arc" and split == "validation"):
            raise AssertionError(f"unexpected dataset split access: {dataset_id}/{split}")
        if dataset_id == "openai/gsm8k":
            return _gsm_rows(256)
        if dataset_id == "allenai/ai2_arc" and split == "train":
            return _arc_rows(256, split)
        if dataset_id == "allenai/ai2_arc" and split == "validation":
            return _arc_rows(128, split)
        raise AssertionError(f"unexpected dataset access: {dataset_id}/{split}")

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=fake_load_dataset))
    first, second = tmp_path / "first", tmp_path / "second"
    prepare(config, first, "dev")
    prepare(config, second, "dev")

    assert [call[3] for call in calls] == ["train", "train", "validation"] * 2
    assert all(call[4] for call in calls)
    for out in (first, second):
        assert not (out / "test.jsonl").exists()
        assert len(checked_rows(out, "train", config)) == 256
        assert len(checked_rows(out, "dev", config)) == 64
        train_ids = {row["id"] for row in checked_rows(out, "train", config)}
        dev_ids = {row["id"] for row in checked_rows(out, "dev", config)}
        train_prompts = {row["prompt_hash"] for row in checked_rows(out, "train", config)}
        dev_prompts = {row["prompt_hash"] for row in checked_rows(out, "dev", config)}
        assert train_ids.isdisjoint(dev_ids)
        assert train_prompts.isdisjoint(dev_prompts)
        manifest = read_json(out / "manifest.json")
        assert manifest["source"]["datasets"] == config["datasets"]
        assert set(manifest["files"]) == {"train", "dev"}
    for name in ("train.jsonl", "dev.jsonl", "manifest.json", "dedup_audit.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    manifest = read_json(second / "manifest.json")
    train_path = second / "train.jsonl"
    incomplete = read_jsonl(train_path)[:-1]
    train_path.unlink()
    write_jsonl(train_path, incomplete)
    manifest["files"]["train"] = digest_bytes(train_path.read_bytes())
    write_json(second / "manifest.json", manifest)
    import pytest
    with pytest.raises(ValueError, match="per-task example counts differ"):
        checked_rows(second, "train", config)


def test_data_cli_requires_execute_before_preparation(tmp_path, monkeypatch):
    from pathlib import Path
    import pytest
    import src.run as run

    config_path = Path(__file__).resolve().parents[1] / "configs/f3.minimum.json"
    out = tmp_path / "data"
    called = []
    monkeypatch.setattr(sys, "argv", ["qwen-run", "data", "--config", str(config_path),
                                      "--data", str(out), "--split", "dev"])
    monkeypatch.setattr(run, "prepare", lambda *args: called.append(args))
    with pytest.raises(SystemExit, match="explicit --execute required"):
        run.main()
    assert called == []
    assert not out.exists()


def test_prepare_preserves_partial_output_and_never_starts_dataset_access(tmp_path, monkeypatch):
    from pathlib import Path
    import pytest

    config_path = Path(__file__).resolve().parents[1] / "configs/f3.minimum.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    out = tmp_path / "partial"
    out.mkdir()
    marker = out / "researcher-artifact.txt"
    marker.write_text("preserve\n", encoding="utf-8")
    calls = []
    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(
        load_dataset=lambda *args, **kwargs: calls.append((args, kwargs))))
    with pytest.raises(FileExistsError):
        prepare(config, out, "dev")
    assert marker.read_text(encoding="utf-8") == "preserve\n"
    assert calls == []
