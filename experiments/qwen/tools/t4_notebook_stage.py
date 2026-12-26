"""Run one explicitly selected Notebook 06 stage on an already assigned dedicated Colab T4."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

Q = Path(__file__).resolve().parents[1]
ROOT = Q.parents[1]
BOOK = ROOT / "notebooks/06_normal_development.ipynb"


def request(obj):
    mandatory = {"mode", "reference", "start", "seed", "commit", "training_sha",
                 "approved", "allow_emulated_bf16"}
    mode = obj.get("mode")
    if mode not in {"profile", "preview", "train"}:
        raise ValueError("use a profile, preview or train request")
    if mode != "profile":
        mandatory |= {"profile_ref", "previous_report_sha256"}
    if mode == "train":
        mandatory.add("commands_digest")
    if (set(obj) != mandatory or obj["approved"] is not True or obj["allow_emulated_bf16"] is not True
            or type(obj["start"]) is not int or obj["start"] <= 0
            or type(obj["seed"]) is not int or obj["seed"] not in ((101,) if mode == "profile" else (102, 103))):
        raise ValueError("unexpected supplemental approval settings")
    for key in ("commit", "training_sha", "commands_digest", "previous_report_sha256"):
        n = 40 if key == "commit" else 64
        if key in obj and (not isinstance(obj[key], str) or not re.fullmatch("[0-9a-f]{"+str(n)+"}", obj[key])):
            raise ValueError("invalid digest "+key)
    for key in ("reference", "profile_ref"):
        if key in obj and (not isinstance(obj[key], str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,180}", obj[key])):
            raise ValueError("use a nonsecret approval label")
    if obj.get("profile_ref") == obj["reference"]:
        raise ValueError("separate stage references required")
    return obj


def stage_code(book, obj):
    """Patch only single-use cell settings in memory. Keep the checkout unchanged."""
    obj = request(obj)
    mode = obj["mode"]
    indices = {"profile": (1, 3, 6, 7), "preview": (1, 3, 6, 9), "train": (1, 3, 6, 9, 16, 17, 18)}[mode]
    cells = {i: "".join(book["cells"][i]["source"]) for i in indices}
    edits = [(1, "ALLOW_EMULATED_BF16=False", "ALLOW_EMULATED_BF16=True"),
             (3, "'approved':False,'reference':''", "'approved':True,'reference':"+repr(obj["reference"])),
             (3, "'scope_started_unix_seconds':None", "'scope_started_unix_seconds':"+str(obj["start"]))]
    if mode == "profile":
        edits.append((3, "RUN_PROFILE=False", "RUN_PROFILE=True"))
    else:
        edits.extend([(3, "STAGE='profile'", "STAGE='primary'"),
                      (3, "SEED=101", "SEED="+str(obj["seed"])),
                      (3, "PROFILE_REFERENCE=''", "PROFILE_REFERENCE="+repr(obj["profile_ref"])),
                      (3, "PREVIOUS_REPORT_SHA=''", "PREVIOUS_REPORT_SHA="+repr(obj["previous_report_sha256"]))])
        if mode == "train":
            edits.extend([(3, "RUN_PRIMARY_TRAINING=False", "RUN_PRIMARY_TRAINING=True"),
                          (3, "REVIEWED_PRIMARY_SHA=''", "REVIEWED_PRIMARY_SHA="+repr(obj["commands_digest"]))])
    for i, before, after in edits:
        if cells[i].count(before) != 1:
            raise ValueError(f"unexpected setting in Notebook 06 cell {i}")
        cells[i] = cells[i].replace(before, after)
    return {i: compile(src, f"06_normal_development_cell_{i}", "exec") for i, src in cells.items()}


def reviewed(generated, receipt, obj):
    from src.data import digest
    if len(generated) != 1 or "src.checkpoint_watch" not in generated[0]:
        raise ValueError("a single watcher-wrapped command is required")
    command_sha = digest(generated)
    if obj["mode"] == "preview":
        with receipt.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(generated, out, indent=2)
            out.write("\n")
        print("PREVIEW_OK", command_sha, flush=True)
    elif (obj["mode"] != "train" or obj["commands_digest"] != command_sha
            or json.loads(receipt.read_text(encoding="utf-8")) != generated):
        raise ValueError("training command differs from reviewed preview")


def execute(obj):
    from src.run import require_clean_checkout, training_code_sha
    obj = request(obj)
    if (ROOT != Path("/content/IC-SWPL") or Path(sys.prefix) != Q / ".venv-cuda"
            or sys.flags.optimize or obj["commit"] != require_clean_checkout()
            or obj["training_sha"] != training_code_sha()):
        raise RuntimeError("expected a clean approved Colab checkout with assertions and matching environment")
    cells = stage_code(json.loads(BOOK.read_text(encoding="utf-8")), obj)
    key = hashlib.sha256(obj["reference"].encode()).hexdigest()[:12]
    dest = ROOT / "artifacts/runs/cli" / key
    dest.mkdir(exist_ok=True, parents=True)
    ns = {"__name__": "__main__"}
    for i, code in cells.items():
        print("EXECUTE CELL", i, flush=True)
        exec(code, ns)
        if i == 1 and (ns["COMMIT"] != obj["commit"] or ns["RUNTIME"]["gpu"] != "Tesla T4"
                       or ns["TAG"] != "qwen3_4b_bf16_emulated"):
            raise RuntimeError("the approved supplemental stage requires a T4 with explicit emulation")
        if i == 3 and (ns["TRAIN_KEY"] != key or ns["SEED"] != obj["seed"]
                       or ns["GPU_APPROVAL"]["scope_started_unix_seconds"] != obj["start"]):
            raise RuntimeError("stage identity mismatch")
        if i == 6:
            ns["require_verified_snapshot"]()
            manifest = ns["manifest"]
            print("PINNED_SNAPSHOT_PASS", len(manifest["files"]), manifest["snapshot_bytes"], flush=True)
        if i == 9:
            reviewed(ns["generated"], dest / "reviewed_commands.json", obj)
    if obj["mode"] == "profile":
        print("PROFILE_OK", ns["PROFILE_RESULT"], flush=True)
    if obj["mode"] == "train":
        print("AUDIT_HANDOFF_OK", ns["OUT"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--request-json", required=True)
    execute(json.loads(p.parse_args().request_json))
