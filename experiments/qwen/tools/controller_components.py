"""Measure component changes on the original CPU-restorable R15 watcher copies."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from src.data import read_json
from src.profiling import controller_sha
from src.run import file_sha
from tools.plot_training import STUDY, traces
from tools.report_checkpoints import changes
from tools.verify_training_copy import restored_state, verify


def components(arm, state):
    """Partition stored coordinates exactly once, retaining the bias on a static prompt."""
    if arm == "lora":
        if set(state) != {"a", "b"}:
            raise ValueError("expected the two LoRA factors")
        return {k: {k: state[k]} for k in ("a", "b")}
    names = {"prompt_matrix": ["prompt.weight"], "prompt_bias": ["prompt.bias"],
             "coordinates": ["row.weight", "col.weight"], "hidden": ["net.0.weight", "net.0.bias"]}
    heads = ("net.2.weight", "net.2.bias")
    if set(state) != {k for values in names.values() for k in values} | set(heads):
        raise ValueError("unexpected controller names")
    outputs = {"swpl_corr": 14, "swpl_static": 14, "swpl_ind": 10, "det": 10}[arm]
    if state[heads[0]].shape != (outputs, 16) or state[heads[1]].shape != (outputs,):
        raise ValueError("unexpected marginal or dependence head")
    groups = {name: {k: state[k] for k in keys} for name, keys in names.items()}
    groups["marginal"] = {k: state[k][:10] for k in heads}
    if outputs == 14:
        groups["loadings"] = {k: state[k][10:] for k in heads}
    return groups


def snapshot(copies, record, step):
    check = record["checkpoint_report"]
    item, = [v for v in check["copies"] if v["step"] == step]
    tag = f"{record['arm']}_101-" + ("terminal" if step else "after-000")
    if item["tag"] != tag or item["base_sha"] != record["base_sha"]:
        raise ValueError("wrong training copy")
    files = sorted(p for p in copies.glob(f"{tag}*/{tag}.zip") if p.is_file()
                   and p.with_suffix(".manifest.json").is_file() and file_sha(p) == item["archive_sha256"])
    if not files:
        raise ValueError(f"missing verified copy for {tag}")
    path = files[0]
    witness = verify(path, path.with_suffix(".manifest.json"), item["archive_sha256"], check["commit"])
    if (any(item[k] != v for k, v in witness.items()) or witness["seed"] != 101
            or witness["arm"] != record["arm"] or witness["status"] != ("complete" if step else "running")):
        raise ValueError("witness differs from published training evidence")
    with ZipFile(path) as z:
        cfg = json.loads(z.read("config.json"))
        state = restored_state(z.read(witness["generation"]), cfg, record["arm"])
        if (state["config_sha"] != check["config_sha"] or state["code_sha"] != check["code_tree_sha"]
                or cfg["weight_decay"] != 0):
            raise ValueError("configuration or code mismatch")
        if step and hashlib.sha256(z.read("controller.safetensors")).hexdigest() != record["controller_sha256"]:
            raise ValueError("inference artifact mismatch")
    if controller_sha(state["controller"]) != item["controller_sha256"]:
        raise ValueError("controller tensor hash mismatch")
    return state


def compare(copies):
    arms, reference, provenance = {}, {}, None
    for record, _ in traces(STUDY):
        arm, check = record["arm"], record["checkpoint_report"]
        initial = snapshot(copies, record, 0)
        final = snapshot(copies, record, 100)
        for state in (initial, final):
            if provenance is None:
                provenance = state["data_sha"]
            if state["data_sha"] != provenance:
                raise ValueError("inconsistent training manifests")
        start, end = (components(arm, s["controller"]) for s in (initial, final))
        if arm == "swpl_corr":
            reference = start
        shared = sorted(start.keys() & reference.keys())
        updates = {k: changes(start[k], end[k]) for k in sorted(start)}
        aggregate = check["copies"][-1]["change_from_initial"]
        if (any(sum(x[f] for x in updates.values()) != aggregate[f] for f in ("numel", "changed"))
                or aggregate["numel"] != record["parameters"]["trainable_parameters"]):
            raise ValueError("component counts do not reconcile")
        arms[arm] = {"watcher_sha256": check["watcher_log_sha256"],
                     "initial_tensor_sha256": controller_sha(initial["controller"]),
                     "terminal_tensor_sha256": controller_sha(final["controller"]),
                     "common_entries_vs_corr": sum(updates[k]["numel"] for k in shared),
                     "same_initial_bytes_vs_corr": (all(controller_sha(start[k]) == controller_sha(reference[k])
                                                        for k in shared) if shared else None),
                     "updates_by_component": updates}
    return {"scope": "R15_CONTROLLER_COMPONENTS", "seed": 101, "steps": [0, 100],
            "training_commit": check["commit"], "config_sha": check["config_sha"],
            "data_sha": provenance, "arms": arms, "shutdown_authorized": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copies", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.copies)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    if read_json(args.out) != report:
        raise ValueError("component report readback mismatch")
