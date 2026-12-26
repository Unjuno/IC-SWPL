"""Publish a small measurement record for one terminal arm before the independent seed audit."""
import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from src.artifact_transfer import extract_runtime_artifacts
from src.data import digest, read_json
from src.run import file_sha
from tools.report_checkpoints import audit
from tools.report_training import EVIDENCE, summarize_run


def validate_log_fields(events, metrics):
    """Only the known numeric logs and fixed watcher schema are publishable here."""
    publication = {"bytes", "elapsed_seconds", "event", "generation", "sha256", "step"}
    transfer = {"archive_sha256", "event", "step", "tag"}
    fields = {"checkpoint_published": publication, "checkpoint_published_before_exit": publication,
              "interim_copy_available": transfer, "terminal_copy_available": transfer | {"status"}}
    for line in events.splitlines():
        row = json.loads(line)
        if set(row) != fields.get(row["event"]) or type(row["step"]) is not int:
            raise ValueError("preserve the original event stream and review unexpected fields")
        if "generation" in row:
            if (not re.fullmatch(r"training_state\.step\d{8}\.\d+\.pt", row["generation"])
                    or not re.fullmatch("[a-f0-9]{64}", row["sha256"]) or type(row["bytes"]) is not int
                    or type(row["elapsed_seconds"]) not in (float, int)):
                raise ValueError("unexpected generation metadata")
        elif (not re.fullmatch(r"(swpl_corr|swpl_ind|swpl_static|det|lora)_\d+-(after-\d{3}|terminal)", row["tag"])
              or not re.fullmatch("[a-f0-9]{64}", row["archive_sha256"]) or row.get("status", "complete") != "complete"):
            raise ValueError("unexpected transfer metadata")
    for line in metrics.splitlines():
        row = json.loads(line)
        if set(row) != {"step", "loss", "grad_norm", "target_tokens", "length_skips"} or any(
                type(v) not in (float, int) for v in row.values()):
            raise ValueError("unexpected metrics fields")


def terminal(verified, folder):
    arm, seed = verified["arm"], verified["seed"]
    cfg = read_json(folder / "config.json")
    stored = read_json(folder / "checkpoint.json")
    cli, watch = [read_json(folder / (p+".json")) for p in ("checkpoint_audit", "checkpoint_watch")]
    result = cli["result"]
    final = verified["copies"][-1]
    smoke = read_json(EVIDENCE / "smoke/summary.json")
    identity = {"git_commit": verified["commit"], "code_tree_sha": verified["code_tree_sha"],
                "config_sha": verified["config_sha"], "base_sha": smoke["base_sha"], "arm": arm, "seed": seed}
    if (cli["state"] != "passed" or watch["state"] != "passed" or watch["command_exit_code"] != 0
            or watch["final_audit"] != result or result["fallback_generation"] is not False
            or result["status"] != "complete" or result["uncheckpointed_log_bytes"] != 0
            or result["step"] != result["configured_steps"] or result["step"] != cfg["steps"]
            or result["base_sha"] != smoke["base_sha"] or final["base_sha"] != smoke["base_sha"]
            or any(stored[k] != value for k, value in identity.items())
            or stored["artifact_sha"] != result["inference_artifact_sha256"]
            or file_sha(folder / "controller.safetensors") != stored["artifact_sha"]):
        raise ValueError("unmatched post-training audit")
    row, counters = summarize_run(folder, verified, result, cfg, arm, seed)
    timing = read_json(folder / "resource_metrics.json")["timing_components"]
    samples = timing["optimizer_update_checkpoint_seconds_samples"]
    return {**row, "seed": seed, "base_sha": smoke["base_sha"],
            "scope": "SINGLE_ARM_DEVELOPMENT_TRAINING", "shutdown_authorized": False,
            "seed_audit_included": False, "cli_audit_sha256": digest(cli), "watcher_audit_sha256": digest(watch),
            "token_skip_counter_sha256": digest(counters), "update_seconds": samples}


def prepare(events, copies, commit, out):
    receipt = audit(events, copies, commit)
    if not receipt["terminal_copy_verified"] or receipt["watcher_incidents"]:
        raise ValueError("requires a reviewed terminal transfer without unresolved incidents")
    item = receipt["copies"][-1]
    tag = item["tag"]
    archives = sorted(p for p in copies.glob(f"{tag}*/{tag}.zip")
                      if p.is_file() and file_sha(p) == item["archive_sha256"]
                      and p.with_suffix(".manifest.json").is_file())
    if not archives:
        raise ValueError("missing terminal archive")
    archive = archives[0]
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "terminal"
        transport = extract_runtime_artifacts(archive, archive.with_suffix(".manifest.json"), root)
        if not transport["verified"] or transport["archive_sha256"] != item["archive_sha256"]:
            raise ValueError("terminal re-extraction mismatch")
        record = terminal(receipt, root)
        metrics = (root / "train_metrics.jsonl").read_bytes()
        stream = events.read_bytes()
        validate_log_fields(stream, metrics)
    out.mkdir(exist_ok=False, parents=True)
    (out / "events.jsonl").write_bytes(stream)
    (out / "train_metrics.jsonl").write_bytes(metrics)
    if (file_sha(out / "events.jsonl") != receipt["watcher_log_sha256"]
            or file_sha(out / "train_metrics.jsonl") != record["metrics_file_sha256"]):
        raise ValueError("changed log bytes")
    with (out / "measurement.json").open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(record, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    if read_json(out / "measurement.json") != record:
        raise ValueError("record readback mismatch")
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("events", "copies", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--commit", required=True)
    args = p.parse_args()
    row = prepare(args.events, args.copies, args.commit, args.out)
    print(json.dumps({k: v for k, v in row.items() if k not in ("checkpoint_report", "update_seconds")}))
