"""Task-level score and format counts for the eight original R15 development conditions."""
from argparse import ArgumentParser
from pathlib import Path

from src.data import digest, read_json
from tools.plot_r15 import BLUE, Chart, GRID, INK, MUTED, ROOT, RUST, TEAL, WIDTH
from tools.report_panel import PLAN, SCOPE, report

ARMS = {
    "frozen": "Fixed Qwen",
    "swpl_corr": "IC-SWPL",
    "swpl_corr_ind_eval": "IC-SWPL, decorrelated",
    "swpl_corr_mean_eval": "IC-SWPL, mean weights",
    "swpl_ind": "Independent training",
    "swpl_static": "Input-independent training",
    "det": "Deterministic correction",
    "lora": "LoRA",
}
RULES = ("protocol", "recorded", "markdown_sensitivity")
COLUMNS = (("Bare format", MUTED), ("Strict correct", TEAL), ("Logged correct", BLUE),
           ("Markdown correct", BLUE), ("At token cap", RUST))


def table(scores):
    plan = read_json(PLAN)
    source = scores["arms"]
    index = {v["arm"]: v for v in source}
    n = plan["examples_per_task"]
    if (scores["scope"] != SCOPE or scores["paired"]["seeds"] != [101] or n != 16
            or scores["examples"] != n*2 or scores["requests"] != plan["requests_with_one_seed"]
            or sum(v["request_count"] for v in source) != scores["requests"]
            or set(index) != set(ARMS) or len(index) != len(source)):
        raise ValueError("require exactly the original eight conditions")
    values = {}
    for arm in ARMS:
        r = index[arm]
        count = n*plan["draws_per_example"][arm]
        if (r["request_count"] != count*2 or r["panel_sha256"] != digest(plan) or r["seed"] != 101
                or r["max_new_tokens"] != plan["max_new_tokens"] or set(r["tasks"]) != {"gsm8k", "arc"}):
            raise ValueError("incorrect denominator or plan")
        for task, row in r["tasks"].items():
            if row["draws"] != count:
                raise ValueError("incorrect task count")
            invalid = row["input_length_failures"]
            cap = row["at_token_limit"]
            if (any(type(x) is not int for x in (cap, invalid))
                    or min(cap, invalid) < 0 or invalid+cap > count):
                raise ValueError("invalid length counts")
            for rule in RULES:
                ok, parsed = row[rule]["correct"], row[rule]["parsed"]
                if type(ok) is not int or type(parsed) is not int or not 0 <= ok <= parsed <= count-invalid:
                    raise ValueError("impossible parser counts")
            values[arm, task] = (count, row["protocol"]["parsed"], *(row[k]["correct"] for k in RULES), cap)
        for rule in RULES:
            if r["macro_accuracy"][rule] != sum(row[rule]["correct"] for row in r["tasks"].values()) / (2*count):
                raise ValueError("macro accuracy inconsistent with equal task denominators")
    return values


def figure(scores):
    values = table(scores)
    c = Chart(1096, "Answer format and accuracy by condition",
              "16 questions per task    /    Training seed 101    /    Each generation is scored once    /    640 requests across both tasks")
    columns = [355 + 182*i for i in range(5)]
    for key, title, top in (("arc", "ARC-Challenge", 180), ("gsm8k", "GSM8K", 582)):
        c.label(42, top, title, 22, bold=True)
        c.label(317, top, "N", 17, MUTED, anchor="end", bold=True)
        for x, (name, color) in zip(columns, COLUMNS, strict=True):
            c.label(x, top, name, 16, color, bold=True)
        for i, (arm, label) in enumerate(ARMS.items()):
            y = top + 48 + i*42
            count, *nums = values[arm, key]
            if i in (1, 2, 3):
                c.box(35, y-26, WIDTH-70, 41, "#eef7f6")
            bold = arm in ("frozen", "swpl_corr")
            c.label(42, y, label, 17, INK, bold=bold)
            c.label(317, y, count, 17, MUTED, anchor="end")
            for x, num, (_, color) in zip(columns, nums, COLUMNS, strict=True):
                c.box(x, y-14, 112, 13, GRID, 2)
                if num:
                    c.box(x, y-14, 112*num/count, 13, color, 2)
                c.label(x+149, y, num, 18, INK, anchor="end", bold=bold)
    c.box(42, 959, WIDTH-84, 1, GRID)
    c.label(42, 994, "Numbers are counts. Each bar spans 0 to N. Shaded rows use one learned controller with three inference rules.", 17, bold=True)
    c.label(42, 1027, "Strict scoring requires a bare label or number. Logged and Markdown scoring reuse the same responses. The cap is 128 tokens.", 16)
    c.label(42, 1063, "Source    R15 panel32    /    One or four requests per question    /    Development data only    /    No independent confirmation", 15, MUTED)
    return c.svg()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--panel", type=Path, default=ROOT / "panel32")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.panel / "baseline", [args.panel / "methods_101"], args.data)
    svg = figure(result)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        f.write(svg)
