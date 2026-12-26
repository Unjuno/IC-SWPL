"""Verify published R15 figures against the archived requests and profile."""
from xml.etree.ElementTree import fromstring

import pytest

from tools.plot_r15 import ROOT, figures, format_figure, read_json


def test_figures_reproduce_exactly_and_include_failed_variants():
    rendered = figures()
    for name, svg in rendered.items():
        assert (ROOT / "figures" / name).read_text(encoding="utf8") == svg
        assert fromstring(svg).get("role") == "img"
    chart = fromstring(rendered["profile.svg"])
    points = chart.findall("{http://www.w3.org/2000/svg}circle")
    assert len(points) == 24 + 2  # plus the two legend markers
    assert "out of memory" in rendered["profile.svg"]
    assert "86.81 / 86.62" in rendered["profile.svg"]
    assert "Strict correct rose from 0 to 13" in rendered["format.svg"]
    assert "Markdown correct fell from 18 to 13" in rendered["format.svg"]


def test_frozen_figure_refuses_other_inputs_or_wrong_denominators():
    report = read_json(ROOT / "format_probe/transitions.json")
    plan = read_json(ROOT / "format_probe_plan.json")
    parent, = read_json(ROOT / "panel32/baseline/scores.json")
    with pytest.raises(ValueError, match="unmatched"):
        format_figure(report, {**parent, "log_sha256": "0"*64}, plan)
    report["appended_instruction"]["tasks"]["arc"]["draws"] = 15
    with pytest.raises(ValueError, match="scoring counts"):
        format_figure(report, parent, plan)
