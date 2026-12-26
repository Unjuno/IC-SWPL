"""Draw prospective H-F1 power and threshold attainment at a five-point population gap."""
from argparse import ArgumentParser
from pathlib import Path

from src.data import digest, read_json
from tools.calibrate_panels import GRID as PLAN, validate_grid
from tools.plot_r15 import BLUE, Chart, GRID, INK, MUTED, ROOT, TEAL, WIDTH

EVIDENCE = ROOT / "calibration/budget-grid.json"
SEED101 = ROOT / "seed_101/swpl_corr/measurement.json"
REGIMES = (("interior", "Interior"), ("near_floor", "Near floor"), ("seed_sensitive", "Larger seed shifts"))
FIELDS = ("usable_above_zero", "usable_above_zero_and_reaches_threshold")


def points(report):
    plan = read_json(PLAN)
    designs = plan["scenarios"]
    validate_grid(designs)
    if (report["plan_sha256"] != digest(plan) or report["scope"] != plan["name"]
            or plan["positive_threshold"] != .05 or plan["confidence"]["H-F1"] != .95):
        raise ValueError("unexpected simulation")
    grid = [(d, r, effect) for d in designs for r in plan["task_probabilities"] for effect in plan["target_effects"]]
    out = {}
    for (d, r, gap), record in zip(grid, report["scenarios"], strict=True):
        if (d != record["design"] or r != record["regime"] or record["population_gap"] != gap
                or record["task_probabilities"] != plan["task_probabilities"][r]):
            raise ValueError("unexpected simulation grid")
        if gap != .05:
            continue
        stats = record["comparisons"]["H-F1"]
        n = plan["simulation_reps"]
        a, b = (stats[k] for k in FIELDS)
        if (stats["confidence"] != .95 or not 0 <= b["count"] <= a["count"] <= n
                or any(v["denominator"] != n or v["fraction"] != v["count"]/n for v in (a, b))):
            raise ValueError("invalid simulation rates")
        out[d["id"], r] = (100*a["fraction"], 100*b["fraction"])
    return designs, out


def figure(report):
    designs, data = points(report)
    cost = read_json(SEED101)
    if cost["arm"] != "swpl_corr" or cost["updates"] != 100 or not 0 < cost["process_seconds"] <= 9900:
        raise ValueError("require measured seed-101 timing")
    hours = cost["process_seconds"]/3600
    c = Chart(805, "Detecting a simulated five-point gain",
              "H-F1    /    Synthetic binary outcomes    /    1,000 trials per cell    /    Same effect, different training and evaluation allocations")
    c.point(50, 177, True, TEAL)
    c.label(67, 183, "95% interval entirely above zero", 17, TEAL, bold=True)
    c.point(413, 177, False, BLUE)
    c.label(430, 183, "Also meets the five-point estimate threshold", 17, BLUE, bold=True)
    c.label(1237, 183, "Rates in percent", 16, MUTED, anchor="end")
    cols = (428, 705, 982)
    for x, (_, name) in zip(cols, REGIMES, strict=True):
        c.label(x, 230, name, 19, bold=True)
        for pos, value in ((0, 0), (76, 50), (152, 100)):
            c.label(x+pos, 258, value, 14, MUTED, anchor="middle")
    labels = [(42, "S"), (102, "N"), (159, "D"), (226, "Requests"), (330, "GPU h")]
    for x, label in labels:
        c.label(x, 258, label, 16, MUTED, bold=True)
    for i, d in enumerate(designs):
        y = 303 + 58*i
        marked = d["requests"] == 3840
        if marked:
            c.box(34, y-29, WIDTH-68, 57, "#eef7f6")
        values = (d["training_seeds"], d["inputs_per_task"], d["draws"], f"{d['requests']:,}",
                  f"{d['training_seeds']*hours:.1f}")
        for (x, _), value in zip(labels, values, strict=True):
            c.label(x, y+6, value, 18, INK, bold=marked)
        for x, (r, _) in zip(cols, REGIMES, strict=True):
            above, threshold = data[d["id"], r]
            for rate, dy, color, filled in ((above, -9, TEAL, True), (threshold, 10, BLUE, False)):
                c.box(x, y+dy-1, 152, 2, GRID)
                c.point(x+rate*1.52, y+dy, filled, color)
                c.label(x+222, y+dy+6, f"{rate:.1f}", 17, color, anchor="end", bold=filled)
    c.box(42, 640, WIDTH-84, 1, GRID)
    c.label(42, 673, "S training seeds    /    N questions per task    /    D draws per stochastic condition    /    Shading marks equal request counts.", 16, bold=True)
    c.label(42, 706, "GPU hours scale one measured 100-update T4 process. Setup outside training and local CPU inference are excluded.", 16)
    c.label(42, 739, "Larger seed shifts keep the interior task risks. Rates include collapsed intervals in the denominator. No official inputs were used.", 16)
    c.label(42, 775, "Source    calibration/budget-grid.json    /    Assumed effects only    /    No model efficacy decision", 15, MUTED)
    return c.svg()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    svg = figure(read_json(EVIDENCE))
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        f.write(svg)
