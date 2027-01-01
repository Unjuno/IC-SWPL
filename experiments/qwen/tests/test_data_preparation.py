import json
import sys
import types

from src.data import (checked_rows, digest_bytes, prepare, read_json, read_jsonl,
                      write_json, write_jsonl, make_row)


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


def test_confirmation_subset_is_reproducible_and_bound_to_rule(tmp_path, monkeypatch):
    from pathlib import Path
    import pytest
    from src.data import digest

    cfg = read_json(Path(__file__).resolve().parents[1] / "configs/f3.minimum.json")
    cfg["confirmation_budget"] = {
        "test_examples": 5,
        "test_examples_by_task": {"gsm8k": 2, "arc": 3},
        "test_subset": {
            "method": "sha256_rank_v1",
            "seed": 19,
            "source_counts": {"gsm8k": 8, "arc": 7},
        },
    }

    def load(dataset_id, subset, *, revision, split, streaming):
        if dataset_id == "openai/gsm8k":
            rows = _gsm_rows(8 if split == "test" else 256)
            if split == "test":
                for row in rows:
                    row["question"] = "Official mock: " + row["question"]
            return rows
        return _arc_rows(7 if split == "test" else 256, split)

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load))
    first, second = tmp_path / "first", tmp_path / "second"
    for path in (first, second):
        prepare(cfg, path, "dev")
        prepare(cfg, path, "test")
    assert (first / "test.jsonl").read_bytes() == (second / "test.jsonl").read_bytes()
    rows = checked_rows(first, "test", cfg)
    for task, dataset_id, count in (("gsm8k", "openai/gsm8k", 2), ("arc", "allenai/ai2_arc", 3)):
        source = load(dataset_id, None, revision=None, split="test", streaming=True)
        ids = [make_row(task, "test", i, row)["id"] for i, row in enumerate(source)]
        expected = sorted(ids, key=lambda item: (digest([19, item]), item))[:count]
        assert [row["id"] for row in rows if row["task"] == task] == expected
    cfg["confirmation_budget"]["test_subset"]["seed"] = 20
    with pytest.raises(ValueError, match="test subset rule differs"):
        checked_rows(first, "test", cfg)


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


def test_dev_manifest_is_published_only_after_dedup_audit(tmp_path,monkeypatch):
    import pytest
    import src.data as data_module
    from pathlib import Path
    config=json.loads((Path(__file__).resolve().parents[1]/"configs/f3.minimum.json").read_text(encoding="utf-8"))
    def fake_load_dataset(dataset_id,subset,*,revision,split,streaming):
        if dataset_id=="openai/gsm8k":
            return _gsm_rows(256)
        return _arc_rows(256 if split=="train" else 128,split)
    monkeypatch.setitem(sys.modules,"datasets",types.SimpleNamespace(load_dataset=fake_load_dataset))
    write_json_original=data_module.write_json
    def fail_audit(path,value):
        if Path(path).name=="dedup_audit.json":
            raise OSError("simulated audit write failure")
        return write_json_original(path,value)
    monkeypatch.setattr(data_module,"write_json",fail_audit)
    out=tmp_path/"interrupted-data"
    with pytest.raises(OSError,match="audit write failure"):
        prepare(config,out,"dev")
    assert (out/"train.jsonl").is_file() and (out/"dev.jsonl").is_file()
    assert not (out/"manifest.json").exists()


def test_prepare_test_rejects_wrong_task_mix_before_writing(tmp_path, monkeypatch):
    import pytest
    from pathlib import Path

    config=json.loads((Path(__file__).resolve().parents[1]/"configs/f5.template.json").read_text(encoding="utf-8"))
    config["train_per_task"]=2
    config["dev_per_task"]=2
    config["confirmation_budget"]={"test_examples":3,"test_examples_by_task":{"gsm8k":2,"arc":1}}
    train=[make_row("gsm8k","train",0,{"question":"old one","answer":"#### 1"}),
           make_row("gsm8k","train",1,{"question":"old two","answer":"#### 2"}),
           make_row("arc","train",0,{"question":"old science 0","choices":{"label":["A","B"],"text":["x","y"]},"answerKey":"A"}),
           make_row("arc","train",1,{"question":"old science 1","choices":{"label":["A","B"],"text":["x","y"]},"answerKey":"A"})]
    out=tmp_path/"prepared"
    out.mkdir()
    dev=[make_row("gsm8k","dev",0,{"question":"dev one","answer":"#### 1"}),
         make_row("gsm8k","dev",1,{"question":"dev two","answer":"#### 2"}),
         make_row("arc","dev",0,{"question":"dev science 0","choices":{"label":["A","B"],"text":["x","y"]},"answerKey":"A"}),
         make_row("arc","dev",1,{"question":"dev science 1","choices":{"label":["A","B"],"text":["x","y"]},"answerKey":"A"})]
    write_jsonl(out/"train.jsonl",train)
    write_jsonl(out/"dev.jsonl",dev)
    manifest={"source":__import__("src.data",fromlist=["manifest_key"]).manifest_key(config),
              "files":{"train":digest_bytes((out/"train.jsonl").read_bytes()),
                       "dev":digest_bytes((out/"dev.jsonl").read_bytes())}}
    write_json(out/"manifest.json",manifest)
    def fake_load(dataset_id,subset,*,revision,split,streaming):
        assert split=="test"
        if dataset_id=="openai/gsm8k":
            return [{"question":"official a","answer":"work #### 5"}]
        return [{"question":"official b","choices":{"label":["A","B"],"text":["x","y"]},"answerKey":"A"},
                {"question":"official c","choices":{"label":["A","B"],"text":["x","y"]},"answerKey":"B"}]
    monkeypatch.setitem(sys.modules,"datasets",types.SimpleNamespace(load_dataset=fake_load))
    with pytest.raises(ValueError,match="task counts differ from approved budget"):
        prepare(config,out,"test")
    assert not (out/"test.jsonl").exists()


def test_checked_test_rows_requires_prespecified_per_task_budget(tmp_path):
    import pytest
    from src.data import manifest_key

    config_path = __import__("pathlib").Path(__file__).resolve().parents[1] / "configs/f5.template.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["train_per_task"]=2
    config["dev_per_task"]=2
    config["confirmation_budget"]={"test_examples":3,"test_examples_by_task":{"gsm8k":2,"arc":1}}
    rows=[make_row("gsm8k","test",0,{"question":"1+1?","answer":"#### 2"}),
          make_row("gsm8k","test",1,{"question":"3+1?","answer":"#### 4"}),
          make_row("arc","test",0,{"question":"choose","choices":{"label":["A","B"],"text":["x","y"]},"answerKey":"A"})]
    out=tmp_path/"test-data"
    out.mkdir()
    path=out/"test.jsonl"
    write_jsonl(path,rows)
    manifest={"source":manifest_key(config),"files":{"test":digest_bytes(path.read_bytes())}}
    write_json(out/"manifest.json",manifest)
    assert len(checked_rows(out,"test",config))==3

    tampered=[rows[0],make_row("arc","test",1,{"question":"different choose","choices":{"label":["A","B"],"text":["x","y"]},"answerKey":"B"}),rows[2]]
    path.unlink()
    write_jsonl(path,tampered)
    manifest["files"]["test"]=digest_bytes(path.read_bytes())
    write_json(out/"manifest.json",manifest)
    with pytest.raises(ValueError,match="test per-task example counts"):
        checked_rows(out,"test",config)
