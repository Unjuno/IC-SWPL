import json
import sys
import types

from src.data import checked_rows, prepare, read_json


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
