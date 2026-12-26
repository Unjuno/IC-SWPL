"""Plot verified paired outcomes of the extra frozen-model format check."""
from argparse import ArgumentParser
from pathlib import Path

from src.data import digest, read_json
from tools.format_remainder import MODES, REGISTERED, SCOPE, report
from tools.plot_r15 import BLUE, Chart, GRID, INK, MUTED, ROOT, RUST, TEAL, WIDTH

MEASURES = (("format", "Bare answer"), ("protocol", "Strict correct"),
            ("recorded", "Historical correct"), ("markdown_sensitivity", "Markdown correct"))
CELLS = (("both", "Both", BLUE), ("original_only", "Lost", RUST),
         ("reminder_only", "Gained", TEAL), ("neither", "Neither", "#e0e8ee"))


def check_pair(result, task, measure, total):
    pair = result["transitions"][measure][task]
    nums = [pair[key] for key, _, _ in CELLS]
    both, lost, gained, _ = nums
    if (any(type(n) is not int or n < 0 for n in nums)
            or pair["n"] != total or sum(nums) != total
            or pair["reminder_minus_original"] != (gained - lost) / total):
        raise ValueError("inconsistent paired counts or sign")
    for col, count in zip(result["conditions"], (both + lost, both + gained), strict=True):
        row = col["tasks"][task]
        expected = row["protocol"]["parsed"] if measure == "format" else row[measure]["correct"]
        if count != expected or row["draws"] != total or row["protocol"]["correct"] > row["protocol"]["parsed"]:
            raise ValueError("inconsistent prompt totals")
    return nums


def figure(result):
    plan = read_json(REGISTERED)
    if (result["scope"] != SCOPE or result["plan_sha256"] != digest(plan)
            or tuple(c["variant"] for c in result["conditions"]) != MODES
            or plan["counts"] != {"arc": 85, "gsm8k": 84}):
        raise ValueError("wrong scope, plan or paired conditions")
    c = Chart(805, "What changed with one answer-format reminder?",
              "Frozen Qwen3-4B    /    169 separate development inputs outside both earlier panels    /    338 single-response requests")
    c.label(42, 183, "Outcome", 17, bold=True)
    c.label(298, 183, "Paired responses", 17, bold=True)
    columns = (746, 841, 945, 1046)
    for x, (_, title, color) in zip(columns, CELLS, strict=True):
        c.label(x, 183, title, 16, color if title != "Neither" else MUTED, anchor="end", bold=True)
    c.label(1237, 183, "Original → reminder", 16, anchor="end", bold=True)
    for j, (task, title) in enumerate((("arc", "ARC-Challenge"), ("gsm8k", "GSM8K"))):
        total = plan["counts"][task]
        top = 204 + 229*j
        c.box(42, top, WIDTH-84, 32, "#f2f6f8")
        c.label(52, top+22, f"{title}    /    {total} questions", 16, bold=True)
        for i, (key, label) in enumerate(MEASURES):
            nums = check_pair(result, task, key, total)
            both, lost, gained, _ = nums
            y = top + 61 + 44*i
            c.label(42, y+6, label, 17)
            x = 298
            for n, col, (_, _, color) in zip(nums, columns, CELLS, strict=True):
                w = 359*n/total
                if w:
                    c.box(x, y-9, w, 18, color)
                x += w
                c.label(col, y+6, n, 18, MUTED if col == columns[-1] else INK, anchor="end")
            c.label(1237, y+6, f"{both+lost} → {both+gained}", 19, anchor="end", bold=True)
    c.box(42, 660, WIDTH-84, 1, GRID)
    c.label(42, 696, "Lost means only the original prompt met the stated outcome. Gained means only the reminder met it.", 17, bold=True)
    c.label(42, 728, "Bare answer counts valid formats regardless of correctness. The three correct rows rescore the same answers. Every question counts.", 16)
    c.label(42, 764, "Source    remaining_format/transitions.json    /    Frozen model diagnostic only    /    No learned weight intervention", 15, MUTED)
    return c.svg()


def replay(root, data):
    result = report(root, data)
    if result != read_json(root / "transitions.json"):
        raise ValueError("saved results differ from replayed logs")
    return figure(result)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--study", type=Path, default=ROOT / "remaining_format")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    svg = replay(args.study, args.data)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        f.write(svg)
