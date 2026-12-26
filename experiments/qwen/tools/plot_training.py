"""Rebuild measured training traces for a consecutive subset of the five R15 arms."""
from argparse import ArgumentParser
import json
import math
from pathlib import Path
from statistics import fmean, median
from xml.etree import ElementTree as ET

from src.approval_budget import NORMAL_F3_ARMS
from src.data import digest, read_json
from src.run import file_sha, metrics_chain_digest
from tools.plot_r15 import ROOT, Chart, GRID, INK, MUTED, TEAL, BLUE, WIDTH

LABELS = {
    "swpl_corr": "Correlated IC-SWPL",
    "swpl_ind": "Independent training",
    "swpl_static": "Input-independent",
    "det": "Deterministic correction",
    "lora": "LoRA",
    "swpl_corr_ind_eval": "Decorrelated inference",
    "swpl_corr_mean_eval": "Mean weights",
    "frozen": "Frozen Qwen3-4B"
}
STUDY = ROOT / "seed_101"


def trace(folder):
    r = read_json(folder / "measurement.json")
    check = r["checkpoint_report"]
    log = folder / "train_metrics.jsonl"
    raw = log.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    times = r["update_seconds"]
    if (r["scope"] != "SINGLE_ARM_DEVELOPMENT_TRAINING" or r["arm"] != folder.name
            or r["seed"] != 101 or check["seed"] != 101 or check["arm"] != r["arm"]
            or not check["terminal_copy_verified"] or check["last_backed_up_step"] != 100
            or file_sha(log) != r["metrics_file_sha256"] or file_sha(folder / "events.jsonl") != check["watcher_log_sha256"]
            or metrics_chain_digest(raw) != check["copies"][-1]["metrics_sha256"]
            or r["updates"] != 100 or len(times) != 100 or r["micro_forwards"] != 1600
            or [x["step"] for x in rows] != list(range(1, 101))
            or not all(math.isfinite(v) and v > 0 for v in times)
            or median(times) != r["update_with_save_seconds"]["median"]
            or r["peak_reserved_bytes"] > r["runtime_bytes"]
            or not (0 < r["peak_allocated_bytes"] <= r["peak_reserved_bytes"])):
        raise ValueError("training record and trace must agree")
    counts = [(x["target_tokens"], x["length_skips"]) for x in rows]
    if (digest(counts) != r["token_skip_counter_sha256"] or r["target_tokens"] != counts[-1][0]
            or r["length_skips"] != counts[-1][1]):
        raise ValueError("training data counter mismatch")
    losses = [x["loss"] for x in rows]
    if not all(math.isfinite(x) and x >= 0 for x in losses):
        raise ValueError("nonfinite loss")
    return r, losses


def traces(root):
    pairs = [trace(root / arm) for arm in NORMAL_F3_ARMS if (root / arm / "measurement.json").is_file()]
    if not pairs or tuple(r["arm"] for r, _ in pairs) != NORMAL_F3_ARMS[:len(pairs)]:
        raise ValueError("provide all consecutive finished arms in training order")
    shared = {(r["token_skip_counter_sha256"], r["base_sha"], r["runtime_bytes"],
               r["checkpoint_report"]["config_sha"], r["checkpoint_report"]["commit"],
               r["checkpoint_report"]["code_tree_sha"]) for r, _ in pairs}
    if len(shared) != 1:
        raise ValueError("training provenance or input counters differ")
    return pairs


def training_figure(pairs):
    n = len(pairs)
    low = math.floor(min(min(x) for _, x in pairs))
    high = max(low+1, math.ceil(max(max(x) for _, x in pairs)))
    last = pairs[-1][0]
    h = 409 + n * 111
    c = Chart(h, "Training loss and measured T4 cost",
              f"Seed 101    /    {n} of 5 training records    /    100 updates per condition    /    16 micro-forwards per update    /    BF16 emulation")
    c.label(42, 180, "Condition", 17, bold=True)
    c.label(318, 180, "Training loss", 17, bold=True)
    c.label(42, 205, "Extra parameters", 15, MUTED)
    c.label(318, 205, f"Shared scale {low}–{high}   ·   updates 1 to 100", 15, MUTED)
    for x, a, b in ((863, "Update", "median s"), (1053, "Peak VRAM", "reserved GiB"),
                    (1238, "Process", "minutes")):
        c.label(x, 180, a, 17, anchor="end", bold=True)
        c.label(x, 205, b, 15, MUTED, anchor="end")
    for i, (r, losses) in enumerate(pairs):
        top = 224 + 111*i
        color = TEAL if r["arm"] == "swpl_corr" else BLUE
        c.box(42, top, WIDTH - 84, 1, GRID)
        c.label(42, top+45, LABELS[r["arm"]], 18, color, bold=True)
        c.label(42, top+73, f'{r["parameters"]["additional_parameters"]:,}', 16, MUTED)
        c.box(318, top+18, 390, 76, "#f2f6f8")
        def y(v):
            return top + 94 - 76 * (v-low) / (high-low)
        for j, v in enumerate(losses):
            ET.SubElement(c.el, "circle", cx=f"{320+j*3.9:.2f}", cy=f"{y(v):.2f}", r="1.7", fill="#8199a7")
        for j in range(10):
            value = fmean(losses[10*j:10*(j+1)])
            c.box(319+39*j, y(value)-1.7, 37, 3.4, color, 1)
        for x, v in ((863, r["update_with_save_seconds"]["median"]),
                     (1053, r["peak_reserved_bytes"]/(2**30)), (1238, r["process_seconds"]/60)):
            c.label(x, top+62, f"{v:,.2f}", 23, INK, anchor="end", bold=True)
    y0 = 224 + n*111
    c.box(42, y0, WIDTH - 84, 1, GRID)
    c.label(42, y0+37, "Grey dots show each update loss. Short bars show consecutive ten-update means. Each process includes setup and saving.", 16)
    c.label(42, y0+68, f'Per condition     1,600 micro-forwards    /    {last["target_tokens"]:,} target tokens    /    {last["length_skips"]:,} length skips', 16, bold=True)
    c.label(42, y0+99, "The minibatch changes at every update. These training traces cannot establish an accuracy difference on new prompts.", 16, MUTED)
    c.label(42, y0+145, "Source    R15 seed_101    /    terminal watcher and CLI records, train_metrics.jsonl and measurement.json", 14, MUTED)
    return c.svg()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    svg = training_figure(traces(STUDY))
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        out.write(svg)
