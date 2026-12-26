"""Read-only Colab CLI milestone collection for one approved five-arm training scope.

Run under WSL from experiments/qwen. Only download from the named session.
No allocation, training, ledger mutation, runtime stop or shutdown authorization.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import time
from zipfile import ZipFile

from src.approval_budget import (NORMAL_F3_ARMS, NORMAL_F3_SEEDS, T4_F3_TOTAL_SECONDS,
                                 normal_training_scope)
from src.artifact_transfer import verify_runtime_artifacts


BASE = "/content/IC-SWPL/artifacts"
POLL = 240


class Unavailable(Exception):
    """A read failed. This does not establish that the runtime stopped."""


def scope_paths(scope):
    seed = scope["seed"]
    t4 = scope["gpu"] == "Tesla T4"
    ref = scope["approval_reference"]
    if (scope.get("approved") is not True or type(seed) is not int or seed not in NORMAL_F3_SEEDS
            or scope["gpu"] not in ("Tesla T4", "NVIDIA L4")
            or scope["arms"] != list(NORMAL_F3_ARMS)
            or scope["scope_kind"] != normal_training_scope(seed, t4)
            or not re.fullmatch(r"ic-swpl-[a-zA-Z0-9_-]+", scope["session_name"])
            or not re.fullmatch("[a-f0-9]{40}", scope["source_commit"])
            or not isinstance(ref, str) or not ref.strip()
            or type(scope["scope_started_unix_seconds"]) is not int
            or scope["approved_total_runtime_seconds"] != (T4_F3_TOTAL_SECONDS if t4 else 45000)):
        raise ValueError("unexpected scope")
    key = sha256(ref.encode()).hexdigest()[:12]
    tag = "qwen3_4b_bf16" + ("_emulated" if t4 else "")
    return f"{BASE}/runs/normal_f3_{tag}/seed_{seed}_{key}/train", f"{BASE}/milestones/{key}"


def check_copy(folder, tag, event, scope, arm):
    archive = folder / (tag + ".zip")
    report = verify_runtime_artifacts(archive, folder / (tag + ".manifest.json"))
    if report["archive_sha256"] != event["archive_sha256"]:
        raise ValueError("watcher and transfer disagree")
    with ZipFile(archive) as z:
        run = json.loads(z.read("run.json"))
        if (run["arm"] != arm or run["seed"] != scope["seed"]
                or run["git_commit"] != scope["source_commit"]
                or run["execution_approval"]["reference"] != scope["approval_reference"]):
            raise ValueError("wrong run")


def collect_arm(scope, arm, dest, download):
    train, milestones = scope_paths(scope)
    if arm not in scope["arms"]:
        raise ValueError("unknown arm")
    label = f"{arm}_{scope['seed']}"
    events = dest / "events"
    copies = dest / "transfers"
    events.mkdir(parents=True, exist_ok=True)
    copies.mkdir(exist_ok=True)
    path = events / f"{label}-{time.time_ns()}.jsonl"
    download(f"{train}/{label}.checkpoint-watch.jsonl", path)
    raw = path.read_bytes()
    if not raw or not raw.endswith(b"\n"):
        raise Unavailable("partial log")
    previous = events / (label + ".accepted")
    if previous.exists() and not raw.startswith(previous.read_bytes()):
        raise ValueError("watcher history diverged")
    terminal, step, saves, status = False, None, [], None
    for line in raw.splitlines():
        if terminal:
            raise ValueError("unexpected record after terminal copy")
        item = json.loads(line)
        kind = item["event"]
        if kind in ("checkpoint_published", "checkpoint_published_before_exit"):
            step = item["step"]
        if kind not in ("interim_copy_available", "terminal_copy_available"):
            continue
        terminal = kind == "terminal_copy_available"
        if terminal:
            status = item["status"]
        tag = item["tag"]
        if not re.fullmatch(label + ("-terminal" if terminal else r"-after-[0-9]{3}"), tag):
            raise ValueError("wrong milestone")
        folder = copies / tag
        if not folder.exists():
            pending = dest / f"pending-{tag}-{time.time_ns()}"
            pending.mkdir()
            for suffix in (".manifest.json", ".zip"):
                download(f"{milestones}/{tag}/{tag}{suffix}", pending / (tag + suffix))
            check_copy(pending, tag, item, scope, arm)
            pending.rename(folder)
        else:
            check_copy(folder, tag, item, scope, arm)
        saves.append(item["step"])
    tmp = path.with_suffix(".new")
    tmp.write_bytes(raw)
    tmp.replace(previous)
    return dict(arm=arm, step=step, copies=saves, terminal=terminal, status=status, events=path.name)


def collect_recent(scope, dest, row, download):
    """Keep a newer live state if available. Published archives always take priority."""
    if row["terminal"] or not row["copies"] or row["copies"][0] != 0:
        return None
    if row["step"] is None or not row["copies"][-1] < row["step"] < 100:
        return None
    from src.checkpoint_watch import GENERATION
    from tools.verify_recent import check

    train, _ = scope_paths(scope)
    label = f"{row['arm']}_{scope['seed']}"
    events = dest / "events" / row["events"]
    records = [json.loads(line) for line in events.read_bytes().splitlines()]
    if any(r["event"] not in ("checkpoint_published", "interim_copy_available") for r in records):
        return None
    stamp = [r for r in records if r["event"] == "checkpoint_published"][-1]
    name = stamp["generation"]
    match = GENERATION.fullmatch(name)
    if not match or int(match.group(1)) != row["step"]:
        raise ValueError("unexpected generation")
    tag = label + "-after-000"
    initial = dest / "transfers" / tag / (tag + ".zip")
    anchor, = [r for r in records if r.get("tag") == tag]
    current = dest / "recent" / label / name
    if current.exists():
        return None
    current.parent.mkdir(parents=True, exist_ok=True)
    pending = dest / f"pending-{label}-{time.time_ns()}"
    pending.mkdir()
    for filename in (name, name + ".sha256", "train_metrics.jsonl"):
        download(f"{train}/{label}/{filename}", pending / filename)
    receipt = check(initial, anchor["archive_sha256"], scope["source_commit"], events,
                    pending / name, pending / "train_metrics.jsonl")
    (pending / "events.jsonl").write_bytes(events.read_bytes())
    (pending / "report.json").write_text(json.dumps(receipt, sort_keys=True) + "\n", encoding="utf-8")
    pending.rename(current)
    return receipt["step"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("scope", "out", "config", "cli"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--recent", action="store_true",
                        help="also download and CPU-verify a newer checkpoint between archives")
    a = parser.parse_args()
    scope = json.loads(a.scope.read_text(encoding="utf-8"))
    scope_paths(scope)
    session = scope["session_name"]
    if a.config.parent.name != session or not a.config.is_file():
        raise ValueError("use the existing private session registry")
    start = scope["scope_started_unix_seconds"]
    end = start + scope["approved_total_runtime_seconds"]

    def download(source, path):
        if not start <= time.time() < end or path.exists():
            raise ValueError("outside scope or duplicate path")
        cmd = [str(a.cli), "--auth=adc", "--config", str(a.config), "download", "-s",
               session, source, str(path)]
        try:
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  timeout=min(90, max(1, end - time.time())))
        except subprocess.TimeoutExpired as exc:
            raise Unavailable("read timeout") from exc
        if proc.returncode or not path.is_file():
            raise Unavailable("read unavailable")

    a.out.mkdir(parents=True, exist_ok=True)
    binding = a.out / "scope.json"
    if not binding.exists():
        with binding.open("x", encoding="utf-8") as f:
            json.dump(scope, f, sort_keys=True)
    if json.loads(binding.read_text(encoding="utf-8")) != scope:
        raise ValueError("mismatched output scope")
    remaining = scope["arms"].copy()
    while remaining and start <= time.time() < end:
        tick = time.monotonic()
        while remaining:
            try:
                row = collect_arm(scope, remaining[0], a.out, download)
            except Unavailable as exc:
                row = dict(arm=remaining[0], observation=str(exc))
            if a.recent and "copies" in row:
                try:
                    row["recent_restored"] = collect_recent(scope, a.out, row, download)
                except (Unavailable, ValueError, OSError, RuntimeError) as exc:
                    # Never promote an unverified copy or block scheduled ZIP retrieval.
                    row["recent_error"] = type(exc).__name__
            row.update(unix_seconds=time.time(), shutdown_authorized=False)
            with (a.out / "collection.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, sort_keys=True) + "\n")
            print(json.dumps(row), flush=True)
            if not row.get("terminal"):
                break
            if row["status"] != "complete":
                return 2
            remaining.pop(0)
        if remaining:
            time.sleep(max(0, min(end - time.time(), tick + POLL - time.monotonic())))
    return 1 if remaining else 0


if __name__ == "__main__":
    raise SystemExit(main())
