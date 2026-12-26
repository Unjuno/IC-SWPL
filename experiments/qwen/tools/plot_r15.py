"""Deterministic static figures for the R15 GitHub report. Read archived numeric evidence only."""
from argparse import ArgumentParser
from pathlib import Path
from xml.etree import ElementTree as ET

from src.data import digest, read_json
from src.profiling import validate_profile_decision
from src.run import file_sha

Q = Path(__file__).resolve().parents[1]
ROOT = Q / "results/normal_t4_emulated_r15"
INK, MUTED, GRID = "#152d40", "#495f70", "#d5e0e6"
TEAL, BLUE, RUST = "#00695d", "#33578a", "#963f16"
WIDTH = 1280


class Chart:
    def __init__(self, height, heading, description):
        self.el = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox=f"0 0 {WIDTH} {height}",
                             width=str(WIDTH), height=str(height), role="img", **{"aria-labelledby": "title desc"})
        ET.SubElement(self.el, "title", id="title").text = heading
        ET.SubElement(self.el, "desc", id="desc").text = description
        self.box(0, 0, WIDTH, height, "#ffffff")
        self.label(42, 40, "IC-SWPL    /    QWEN3-4B    /    R15 DEVELOPMENT", 15, TEAL, bold=True)
        self.label(WIDTH-42, 40, "26 DEC 2026     UTC", 15, MUTED, anchor="end")
        self.label(42, 85, heading, 32, bold=True)
        self.label(42, 119, description, 17, MUTED)
        self.box(42, 142, WIDTH-84, 1, GRID)

    def box(self, x, y, w, h, color, radius=0):
        if w < 0 or h < 0:
            raise ValueError("negative bar")
        ET.SubElement(self.el, "rect", x=str(x), y=str(y), width=f"{w:.3f}", height=str(h),
                      rx=str(radius), fill=color)

    def label(self, x, y, text, size=16, color=INK, *, anchor="start", bold=False):
        attrs = {"font-family": "Arial, Liberation Sans, DejaVu Sans, sans-serif", "font-size": str(size),
                 "font-weight": "700" if bold else "400", "text-anchor": anchor}
        ET.SubElement(self.el, "text", x=str(x), y=str(y), fill=color, **attrs).text = str(text)

    def point(self, x, y, filled, color):
        ET.SubElement(self.el, "circle", cx=f"{x:.3f}", cy=str(y), r="5", fill=color if filled else "white",
                      stroke=color, **{"stroke-width": "2"})

    def svg(self):
        ET.indent(self.el)
        return ET.tostring(self.el, encoding="unicode") + "\n"


def profile_figure(profile, decision):
    validate_profile_decision(profile, decision)
    settings = ("chunk", "recompute", "optimizer_backend", "attention_backend")
    chosen = tuple(decision["selected_"+k] for k in settings)
    variants = {tuple(row[k] for k in settings): row for row in profile["summary"]}
    reference = (65536, True, "default", "sdpa")
    if (len(variants) != len(profile["summary"]) or len(variants) != 16
            or chosen != (131072, True, "default", "sdpa")):
        raise ValueError("wrong R15 profile or selection")
    gpu_gb = profile["profile_inputs"]["total_vram_bytes"]/1e9
    c = Chart(970, "Larger weight chunks shortened the measured update",
              f"Tesla T4, {gpu_gb:.2f} GB   /   BF16 emulation   /   Identical 16 training inputs   /   Two timed updates per viable configuration")
    c.label(42, 181, "With recomputation", 19, bold=True)
    c.point(423, 174, True, BLUE)
    c.label(438, 180, "First update", 16, BLUE)
    c.point(588, 174, False, BLUE)
    c.label(603, 180, "Second update", 16, BLUE)
    c.box(826, 164, 24, 19, "#d9f2ec", 3)
    c.label(860, 180, "Selected for training", 16, TEAL, bold=True)
    for x, label in ((42, "Chunk"), (190, "AdamW"), (303, "Attention"), (427, "Seconds per update"),
                     (935, "First / second (s)"), (1114, "Peak reserved")):
        c.label(x, 224, label, 15, MUTED, bold=True)
    c.label(1238, 247, "GB", 14, MUTED, anchor="end")
    left, scale = 435, 89
    for value in range(86, 92):
        x = left + scale*(value-86)
        c.label(x, 250, value, 14, MUTED, anchor="middle")
    combinations = [(o, a) for o in ("default", "fused") for a in ("sdpa", "eager")]
    for group, chunk in enumerate((32768, 65536, 131072)):
        top = 260 + group*162
        c.box(42, top, WIDTH-84, 1, GRID)
        for row, (opt, attn) in enumerate(combinations):
            key = (chunk, True, opt, attn)
            entry = variants[key]
            samples = entry["elapsed_seconds"]["samples"]
            if (entry["failures"] or len(samples) != 2 or not all(86 <= t <= 91 for t in samples)
                    or not 0 < entry["peak_cuda_reserved_bytes_max"] <= gpu_gb*1e9):
                raise ValueError("unexpected timing range, memory or incomplete pair")
            y = top + 22 + row*38
            selected = key == chosen
            color = TEAL if selected else BLUE
            if selected:
                c.box(33, y-17, WIDTH-66, 35, "#d9f2ec", 4)
            for i in range(6):
                c.box(left+scale*i, y-18, 1, 36, GRID)
            if row == 0:
                c.label(42, y+5, f"{chunk:,}", 17, TEAL if selected else INK, bold=True)
            if key in (chosen, reference):
                c.label(120, y+5, "Used" if selected else "Ref.", 14, color, bold=True)
            c.label(190, y+5, opt.capitalize(), 16, bold=selected)
            c.label(303, y+5, "SDPA" if attn == "sdpa" else "Eager", 16, bold=selected)
            for i, t in enumerate(samples):
                c.point(left+scale*(t-86), y+(-6.5 if i == 0 else 6.5), i == 0, color)
            c.label(935, y+5, f"{samples[0]:.2f} / {samples[1]:.2f}", 16, color, bold=selected)
            c.label(1238, y+5, f"{entry['peak_cuda_reserved_bytes_max']/1e9:.3f}", 16, anchor="end", bold=selected)
    for opt, attn in combinations:
        entry = variants[(65536, False, opt, attn)]
        if (entry["elapsed_seconds"]["samples"]
                or not any(e["phase"] == "warmup" and e["oom"] for e in entry["failures"])):
            raise ValueError("unverified out-of-memory category")
    c.box(33, 760, WIDTH-66, 80, "#fdf0e7", 5)
    c.label(48, 789, "Without recomputation   /   All four configurations ran out of memory during warmup", 18, RUST, bold=True)
    c.label(48, 820, "65,536 weights per chunk   •   Default or fused AdamW   ×   SDPA or eager attention   •   Eight planned timings are missing.", 16)
    gain = decision["selection_evidence"]["paired_speedups_reference_over_candidate"]
    c.label(42, 879, f"Reference time divided by selected time was {gain[0]:.4f} and {gain[1]:.4f}. Both exceeded the prespecified threshold.", 17, bold=True)
    c.label(42, 908, "The selected setting retained the reference optimizer and attention backend. The timings include neither scoring nor generation.", 16, MUTED)
    c.label(42, 943, "Source    R15 profile_results.json and optimization_decision.t4-r15.json    /    Peak reserved memory is the larger of the paired peaks.", 14, MUTED)
    return c.svg()


def format_figure(summary, parent, plan):
    if (summary["scope"] != plan["scope"] or digest(plan) != summary["plan_sha256"]
            or any(parent[k] != v for k, v in summary["original"].items()) or plan["requests"] != 32
            or parent["log_sha256"] != plan["baseline_items_sha256"]):
        raise ValueError("unmatched format diagnostic")
    c = Chart(720, "A format reminder changed the frozen model’s scores",
              "Same 32 development questions   /   Frozen Qwen3-4B   /   CPU BF16, four threads   /   128 new tokens at most")
    c.label(42, 179, "Counts out of 16 questions per task", 19, bold=True)
    for x, col in ((337, "Bare answers"), (568, "Strict correct"), (804, "Historical correct"), (1039, "Markdown correct")):
        c.label(x, 222, col, 16, MUTED, bold=True)
    counts = {}
    for i, task in enumerate(("arc", "gsm8k")):
        top = 238+154*i
        c.box(42, top, WIDTH-84, 1, GRID)
        c.label(42, top+34, "ARC-Challenge" if task == "arc" else "GSM8K", 18, bold=True)
        for j, (field, name, color) in enumerate((("original", "Original prompt", BLUE),
                                                ("appended_instruction", "With reminder", TEAL))):
            row = summary[field]["tasks"][task]
            nums = [row["protocol"]["parsed"], row["protocol"]["correct"],
                    row["recorded"]["correct"], row["markdown_sensitivity"]["correct"]]
            if (row["draws"] != 16 or any(type(v) is not int or not 0 <= v <= 16 for v in nums)
                    or nums[1] > nums[0] or row["input_length_failures"]):
                raise ValueError("invalid scoring counts")
            counts.setdefault(field, []).append(nums)
            y = top+71+43*j
            c.label(42, y+6, name, 17, color)
            c.label(289, y+5, f"{row['at_token_limit']} at cap", 14, MUTED, anchor="end")
            for x, count in zip((337, 568, 804, 1039), nums, strict=True):
                c.box(x, y-7, 142, 14, "#e9eef3", 2)
                c.box(x, y-7, 142*count/16, 14, color, 2)
                c.label(x+181, y+6, count, 17, color, anchor="end", bold=True)
    original, reminder = ([sum(pair) for pair in zip(*counts[k])] for k in ("original", "appended_instruction"))
    c.box(33, 551, WIDTH-66, 79, "#e9f5f3", 4)
    c.label(48, 582, f"All 32 inputs   /   Strict correct rose from {original[1]} to {reminder[1]}. Markdown correct fell from {original[3]} to {reminder[3]}.", 19, TEAL, bold=True)
    c.label(48, 611, "The wording can change both reasoning and format. All generations, including those at the token cap, remain in the denominator.", 16)
    c.label(42, 659, "Historical scoring accepts some explanations. The exploratory Markdown parser also accepts some bold final numbers.", 16, MUTED)
    c.label(42, 693, "Source    R15 format_probe/transitions.json    /    This post hoc check is separate from the controller comparisons.", 14, MUTED)
    return c.svg()


def figures():
    profile = read_json(ROOT / "profile_results.json")
    decision = read_json(Q / "configs/optimization_decision.t4-r15.json")
    summary = read_json(ROOT / "format_probe/transitions.json")
    parent, = read_json(ROOT / "panel32/baseline/scores.json")
    plan = read_json(ROOT / "format_probe_plan.json")
    for key, path in (("original", "panel32/baseline"), ("appended_instruction", "format_probe")):
        if summary[key]["log_sha256"] != file_sha(ROOT / path / "panel/frozen_101/eval_items.jsonl"):
            raise ValueError("changed frozen response log")
    return {"profile.svg": profile_figure(profile, decision),
            "format.svg": format_figure(summary, parent, plan)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    plots = figures()
    args.out.mkdir(parents=True, exist_ok=False)
    for name, svg in plots.items():
        (args.out / name).write_text(svg, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
