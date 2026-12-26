"""Offline CLI transfer tests. No actual session or account access."""
import json
from pathlib import Path
import shutil

import pytest

from src.artifact_transfer import pack_runtime_artifacts
from src.approval_budget import NORMAL_F3_ARMS
from tools import collect_milestones as collect


@pytest.fixture
def source(tmp_path):
    scope = dict(approved=True, seed=101, gpu="Tesla T4", approval_reference="fixture",
                 arms=list(NORMAL_F3_ARMS), scope_kind="normal_f3_seed_t4_101",
                 approved_total_runtime_seconds=58500, scope_started_unix_seconds=1,
                 source_commit="f"*40, session_name="ic-swpl-test")
    arm = scope["arms"][0]
    root = tmp_path / "root"
    root.mkdir()
    run = dict(arm=arm, seed=101, git_commit=scope["source_commit"],
               execution_approval=dict(reference="fixture"))
    (root / "run.json").write_text(json.dumps(run))
    stream, calls = [], []
    out = tmp_path / "host"
    for step, suffix, kind in [(25, "after-025", "interim"), (100, "terminal", "terminal")]:
        tag = f"{arm}_101-{suffix}"
        stream.append(dict(event="checkpoint_published", step=step))
        result = pack_runtime_artifacts(root, tmp_path / "source", tag)
        stream.append(dict(event=kind+"_copy_available", step=step, tag=tag, status="complete",
                           archive_sha256=result["archive_sha256"]))

    def fetch(path, dest):
        calls.append(path)
        if path.endswith(".jsonl"):
            dest.write_bytes(b"".join(json.dumps(x).encode()+b"\n" for x in stream))
        else:
            shutil.copyfile(tmp_path / "source" / Path(path).parent.name / Path(path).name, dest)
    return scope, arm, out, fetch, stream, calls


def test_replay_no_duplicate_download_or_false_completion(source):
    scope, arm, out, fetch, stream, calls = source
    later = stream[2:]
    del stream[2:]
    first = collect.collect_arm(scope, arm, out, fetch)
    assert first["copies"] == [25] and not first["terminal"]
    stream.extend(later)
    second = collect.collect_arm(scope, arm, out, fetch)
    assert second["copies"] == [25, 100] and second["terminal"]
    assert len([p for p in calls if p.endswith(".zip")]) == 2
    assert all(p.startswith(collect.BASE + "/") for p in calls)
    assert "normal_f3_qwen3_4b_bf16_emulated/seed_101_" in calls[0]
    assert calls[0].endswith("/train/swpl_corr_101.checkpoint-watch.jsonl")
    del stream[2:]
    with pytest.raises(ValueError, match="history diverged"):
        collect.collect_arm(scope, arm, out, fetch)


def test_partial_and_transient_download(source):
    scope, arm, out, fetch, _, _calls = source

    def partial(path, dest):
        dest.write_bytes(b'{"event":')

    with pytest.raises(collect.Unavailable):
        collect.collect_arm(scope, arm, out, partial)

    def timeout(path, dest):
        if path.endswith(".zip"):
            dest.write_bytes(b"incomplete")
            raise collect.Unavailable()
        fetch(path, dest)

    with pytest.raises(collect.Unavailable):
        collect.collect_arm(scope, arm, out, timeout)
    assert not list((out / "transfers").iterdir())
    assert collect.collect_arm(scope, arm, out, fetch)["terminal"]
    assert len(list(out.glob("pending-*"))) == 1


@pytest.mark.parametrize("bad", ["tag", "sha", "commit", "scope", "arm"])
def test_fail_closed(source, bad):
    scope, arm, out, fetch, stream, calls = source
    if bad == "tag":
        stream[1]["tag"] = "../swpl_ind_101-terminal"
    elif bad == "sha":
        stream[1]["archive_sha256"] = "b"*64
    elif bad == "commit":
        scope["source_commit"] = "d"*40
    elif bad == "scope":
        scope["approved"] = False
    else:
        arm = "unexpected"
    with pytest.raises(ValueError):
        collect.collect_arm(scope, arm, out, fetch)
    assert not list(out.glob("transfers/*"))
    if bad in ("scope", "arm"):
        assert not calls


def test_native_scope(source):
    scope, *_ = source
    scope.update(gpu="NVIDIA L4", scope_kind="normal_f3_seed_101",
                 approved_total_runtime_seconds=45000)
    path, _ = collect.scope_paths(scope)
    assert "normal_f3_qwen3_4b_bf16/seed_101_" in path


def test_failed_terminal_is_preserved_for_review(source):
    scope, arm, out, fetch, stream, _ = source
    stream[-1]["status"] = "failed"
    row = collect.collect_arm(scope, arm, out, fetch)
    assert row["terminal"] and row["status"] == "failed"
    assert (out / "transfers" / stream[-1]["tag"]).is_dir()


def test_cli_only_reads_exact_scope_and_exits_on_failure(source, monkeypatch):
    scope, arm, out, fetch, stream, calls = source
    stream[-1]["status"] = "failed"
    cfg = out.parent / scope["session_name"] / "sessions.json"
    cfg.parent.mkdir()
    cfg.touch()
    record = out.parent / "scope.json"
    record.write_text(json.dumps(scope))
    monkeypatch.setattr("sys.argv", ["collect", "--config", str(cfg), "--cli", "colab",
                                     "--out", str(out), "--scope", str(record)])
    monkeypatch.setattr(collect.time, "time", lambda: 10)

    def run(cmd, **kwargs):
        assert cmd[:7] == ["colab", "--auth=adc", "--config", str(cfg), "download",
                           "-s", scope["session_name"]]
        fetch(cmd[7], Path(cmd[8]))
        return collect.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(collect.subprocess, "run", run)
    assert collect.main() == 2
    assert len(calls) == 5 and all("swpl_corr_101" in s for s in calls)
    assert json.loads((out / "collection.jsonl").read_text())["shutdown_authorized"] is False
