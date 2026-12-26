"""Audit one watcher log against downloaded training snapshots. This never authorizes shutdown."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

from src.profiling import controller_difference, controller_sha
from src.run import file_sha
from tools.verify_training_copy import restored_state, verify


def changes(left, right):
    diff = controller_difference(left, right)
    diff["changed"] = sum(int((left[k] != right[k]).sum()) for k in left)
    return diff


def audit(events, copies, commit):
    """Compare copies to an independent stream from src.checkpoint_watch, without writing to either."""
    raw = events.read_bytes()
    if not raw.endswith(b"\n") or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("truncated watcher log or invalid source commit")
    receipts, failed, published = [], [], {}
    origin, prior_log, initial, previous = None, b"", None, None
    terminal = False
    for line in raw.splitlines():
        item = json.loads(line)
        kind = item["event"]
        if terminal:
            raise ValueError("event after terminal copy")
        if kind in ("checkpoint_published", "checkpoint_published_before_exit"):
            step = item["step"]
            elapsed = item["elapsed_seconds"]
            if (type(step) is not int or step <= max(published, default=-1)
                    or not math.isfinite(elapsed) or elapsed < 0
                    or (published and elapsed < published[max(published)]["elapsed_seconds"])):
                raise ValueError("inconsistent checkpoint publication order")
            published[step] = item
        elif kind in ("interim_copy_failed", "deadline_sigterm"):
            failed.append({"event": kind, "step": item.get("step")})
        elif kind in ("interim_copy_available", "terminal_copy_available"):
            terminal = kind == "terminal_copy_available"
            tag = item["tag"]
            if not re.fullmatch(r"(?:swpl_corr|swpl_ind|swpl_static|det|lora)_\d+-(?:after-\d{3}|terminal)", tag):
                raise ValueError("unexpected bundle tag")
            paths = [p for p in copies.glob(f"{tag}*/{tag}.zip")
                     if p.is_file() and file_sha(p) == item["archive_sha256"] and p.with_suffix(".manifest.json").is_file()]
            if not paths:
                raise ValueError("no matching downloaded archive for " + tag)
            archive = sorted(paths)[0]
            witness = verify(archive, archive.with_suffix(".manifest.json"), item["archive_sha256"], commit)
            step = witness["step"]
            record = published.get(step)
            if (not record or step != max(published) or step != item["step"]
                    or record["sha256"] != witness["generation_sha256"] or record["generation"] != witness["generation"]
                    or witness["status"] != ("complete" if terminal else "running")
                    or (terminal and item.get("status") != "complete")):
                raise ValueError("archive conflicts with observed generation")
            with ZipFile(archive) as z:
                meta = json.loads(z.read("run.json"))
                cfg = json.loads(z.read("config.json"))
                metrics = z.read("train_metrics.jsonl")
                state_bytes = z.read(witness["generation"])
                label = "terminal" if terminal else f"after-{json.loads(z.read('milestone.json'))['threshold']:03d}"
                if (tag != f"{witness['arm']}_{witness['seed']}-{label}" or len(state_bytes) != record["bytes"]
                        or (origin is not None and origin != meta) or not metrics.startswith(prior_log)
                        or (receipts and step <= receipts[-1]["step"])):
                    raise ValueError("source, size, step, tag or metric prefix changed")
                state = restored_state(state_bytes, cfg, witness["arm"])
                controller = state["controller"]
            prior_log, origin = metrics, meta
            if step == 0:
                initial = controller
            receipts.append({**witness, "tag": tag, "controller_sha256": controller_sha(controller),
                             "observed_elapsed_seconds": record["elapsed_seconds"],
                             "last_update": json.loads(metrics.splitlines()[-1]) if metrics else None,
                             "change_from_initial": changes(initial, controller) if initial is not None else None,
                             "change_from_previous": changes(previous, controller) if previous is not None else None})
            previous = controller
        else:
            raise ValueError("unrecognized watcher event")
    if not receipts:
        raise ValueError("no restored training copy in this log")
    return {"schema": 1, "commit": commit, "watcher_log_sha256": hashlib.sha256(raw).hexdigest(),
            "arm": origin["arm"], "seed": origin["seed"], "config_sha": origin["config_sha"],
            "code_tree_sha": origin["code_tree_sha"], "checkpoint_observations": len(published),
            "last_observed_step": max(published), "last_backed_up_step": receipts[-1]["step"],
            "terminal_copy_verified": terminal, "shutdown_authorized": False,
            "watcher_incidents": failed, "copies": receipts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("events", "copies", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    report = audit(args.events, args.copies, args.commit)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
