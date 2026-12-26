from copy import deepcopy
from xml.etree import ElementTree as ET

import pytest

from tools import plot_budget as plots


def test_figure_covers_every_design_and_risk_at_the_threshold():
    report = plots.read_json(plots.EVIDENCE)
    designs, rows = plots.points(report)
    n = len(designs) * len(plots.REGIMES)
    chart = ET.fromstring(plots.figure(report))
    assert len(designs) == 6 and len(rows) == n == 18
    assert len(chart.findall("{*}circle")) == 2*n + 2
    assert all(0 <= threshold <= positive <= 100 for positive, threshold in rows.values())
    saved = plots.ROOT / "figures/budget-grid.svg"
    assert saved.read_text(encoding="utf-8") == plots.figure(report)


@pytest.mark.parametrize("tamper", [
    lambda r: r.update(plan_sha256="f"*64),
    lambda r: r["scenarios"].reverse(),
    lambda r: r["scenarios"].pop(),
    lambda r: r["scenarios"][1]["comparisons"]["H-F1"][plots.FIELDS[1]].update(denominator=999),
    lambda r: r["scenarios"][1]["comparisons"]["H-F1"][plots.FIELDS[0]].update(fraction=-.1),
])
def test_figure_rejects_changed_study_or_rate(tamper):
    obj = deepcopy(plots.read_json(plots.EVIDENCE))
    tamper(obj)
    with pytest.raises(ValueError):
        plots.figure(obj)
