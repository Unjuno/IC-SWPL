"""Check a read-only generation download between normal watcher ZIP transfers."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
from zipfile import ZipFile

from src.checkpoint_watch import GENERATION
from src.data import digest
from src.run import file_sha, metrics_chain_digest
from tools.verify_training_copy import restored_state, validate_order, verify


def check(initial, initial_sha, commit, events, payload, metrics):
    """Match a host backup to the same run. Never touch the run, ledger or published pointer."""
    base = verify(initial, initial.with_suffix(".manifest.json"), initial_sha, commit)
    with ZipFile(initial) as z:
        cfg, meta, data = (json.loads(z.read(k + ".json")) for k in ("config", "run", "data_manifest"))
    rows = [json.loads(line) for line in events.read_bytes().splitlines()]
    stamps = [r for r in rows if r["event"] == "checkpoint_published"]
    anchor = [r for r in rows if r["event"] == "interim_copy_available" and r["step"] == 0]
    if (base["status"] != "running" or base["step"] != 0 or len(anchor) != 1
            or anchor[0]["archive_sha256"] != initial_sha
            or anchor[0]["tag"] != f"{base['arm']}_{base['seed']}-after-000"
            or not stamps or stamps[0]["generation"] != base["generation"]
            or stamps[0]["sha256"] != base["generation_sha256"]
            or any(b["step"] <= a["step"] for a, b in zip(stamps, stamps[1:]))
            or any(r["event"] not in ("checkpoint_published", "interim_copy_available") for r in rows)):
        raise ValueError("require an uninterrupted, matching live watcher prefix")
    last = stamps[-1]
    step = last["step"]
    match = GENERATION.fullmatch(payload.name)
    if (not match or int(match.group(1)) != step or not 0 < step < cfg["steps"]
            or payload.name != last["generation"] or payload.stat().st_size != last["bytes"]):
        raise ValueError("wrong generation or step")
    raw = payload.read_bytes()
    stamp = sha256(raw).hexdigest()
    if (stamp != last["sha256"]
            or Path(str(payload)+".sha256").read_text(encoding="ascii").split() != [stamp, payload.name]):
        raise ValueError("payload, sidecar and watcher must agree")
    state = restored_state(raw, cfg, base["arm"])
    validate_order(state, cfg, base["seed"])
    if (state["step"] != step or state["base_sha"] != base["base_sha"]
            or state["config_sha"] != digest(cfg) or state["data_sha"] != digest(data)
            or state["code_sha"] != meta["code_tree_sha"]):
        raise ValueError("state belongs to a different source")
    # A further update may have been appended before the metric download.
    log = metrics.read_bytes()
    offset = state["metrics_offset"]
    prefix = log[:offset]
    if (not 0 < offset <= len(log) or not prefix.endswith(b"\n")
            or metrics_chain_digest(prefix) != state["metrics_sha"]):
        raise ValueError("metric prefix disagrees with saved state")
    records = [json.loads(s) for s in prefix.splitlines()]
    if ([r["step"] for r in records] != list(range(1, step+1))
            or not all(math.isfinite(r[k]) for r in records for k in ("loss", "grad_norm"))
            or records[-1]["target_tokens"] != state["tokens"]
            or records[-1]["length_skips"] != state["skipped"]):
        raise ValueError("step or data counter mismatch")
    return {"scope": "HOST_COPY_OF_LIVE_GENERATION", "arm": base["arm"], "seed": base["seed"],
            "commit": commit, "initial_archive_sha256": initial_sha, "events_sha256": file_sha(events),
            "generation_sha256": stamp, "generation": payload.name, "step": step,
            "metrics_sha256": state["metrics_sha"], "metrics_offset": offset,
            "metrics_download_sha256": sha256(log).hexdigest(), "tokens": state["tokens"],
            "cursor": state["cursor"], "host_restore": "passed", "cuda_rng": "stored_only",
            "terminal_audit": False, "resume_authorized": False, "shutdown_authorized": False}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("initial", "events", "payload", "metrics", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    for name in ("initial-sha", "commit"):
        p.add_argument("--"+name, required=True)
    a = p.parse_args()
    receipt = check(a.initial, a.initial_sha, a.commit, a.events, a.payload, a.metrics)
    with a.out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(receipt, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
