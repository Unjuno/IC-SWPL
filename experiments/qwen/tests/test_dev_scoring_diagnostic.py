from decimal import Decimal

import pytest

from src.data import digest_bytes
from tools.diagnose_dev_scoring import values, verified_log


@pytest.mark.parametrize("text,expected", [
    (" 1,000.00 ", (Decimal(1000),) * 3),
    ("reason\nAnswer: 14", (Decimal(14), None, Decimal(14))),
    ("reason\n**Answer: 14**", (None, None, Decimal(14))),
    ("**Final answer:** $14", (None, None, Decimal(14))),
    ("**Answer: 14**\nincomplete", (None, None, None)),
    ("**Answer: 14 or 7**", (None, None, None)),
    ("**Answer: 7+7 = 14**", (None, None, None)),
    ("**Answer: 1,00**", (None, None, None)),
    ("", (None, None, None)),
])
def test_gsm_format_sensitivity_is_a_separate_last_line_rule(text, expected):
    assert values("gsm8k", text, []) == expected


def test_arc_protocol_requires_a_bare_valid_label():
    assert values("arc", " D. cloudy", ["A", "D"]) == ("D", None, "D")
    assert values("arc", " D\n", ["A", "D"]) == ("D", "D", "D")
    assert values("arc", " E", ["A", "D"]) == (None, None, None)


def test_tracked_windows_log_must_reproduce_original_checksum(tmp_path):
    log = tmp_path / "eval_items.jsonl"
    original = b'{"draw":1}\r\n'
    log.write_bytes(original.replace(b"\r\n", b"\n"))
    assert verified_log(log, digest_bytes(original)) == [{"draw": 1}]
    log.write_bytes(b'{"draw":2}\n')
    with pytest.raises(ValueError, match="digest mismatch"):
        verified_log(log, digest_bytes(original))


def paired_examples():
    from tools.diagnose_dev_scoring import RULES
    for arm in ("frozen", "swpl_corr", "swpl_corr_ind_eval", "swpl_corr_mean_eval"):
        n = 2 if arm in ("swpl_corr", "swpl_corr_ind_eval") else 1
        scores = {rule: [dict(task="arc", id=i, draw=d,
                             success=(rule != "protocol" and arm=="swpl_corr" and d==0 and i==0))
                         for i in (0,1) for d in range(n)] for rule in RULES}
        yield dict(arm=arm, seed=101, scores=scores, code_tree_sha="1"*64, commit="2"*40,
                   config_sha="3"*64, dev_sha256="4"*64, dtype="bfloat16", base_sha="5"*64,
                   evaluation_base_sha="5"*64, log_sha256="6"*64,
                   controller_sha=None if arm=="frozen" else "7"*64)


def test_dev_pairing_keeps_each_draw_and_noninformative_intervals_separate(monkeypatch):
    from tools import compare_dev_scoring as compare
    monkeypatch.setattr(compare, "REPEATS", 200)
    results = compare.paired_report(list(paired_examples()))["comparisons"]
    for h, contrast in results.items():
        rules = contrast["rules"]
        assert contrast["status"] == "UNCERTAIN"
        assert rules["protocol"]["effect"] == 0 and rules["protocol"]["ci"] is None
        assert rules["protocol"]["confidence"] == (.95 if h=="H-F1" else .975)
        assert rules["recorded"]["effect"] == .25
        assert rules["recorded"]["seeds"] == 1
    records = list(paired_examples())
    records[-1]["scores"]["recorded"].pop()
    with pytest.raises(ValueError, match="examples differ"):
        compare.paired_report(records)


def test_dev_pairing_rejects_missing_arm_mixed_code_and_wrong_controller():
    from tools.compare_dev_scoring import paired_report
    records = list(paired_examples())
    with pytest.raises(ValueError, match="matched arms"):
        paired_report(records[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        paired_report(records + [records[0]])
    for key in ("config_sha", "evaluation_base_sha", "code_tree_sha", "dev_sha256", "controller_sha"):
        with pytest.raises(ValueError):
            paired_report(records[:-1] + [{**records[-1], key:"9"*64}])


def test_r7_graph_reproduces_checked_evidence():
    import json
    from xml.etree import ElementTree as ET
    from tools.plot_r7_scoring import ROOT, figure
    scores, pairs = [json.loads((ROOT / (stem + ".json")).read_text(encoding="utf-8"))
                     for stem in ("scoring_diagnostic", "paired_scoring")]
    svg = figure(scores, pairs)
    assert svg == (ROOT / "scoring.svg").read_text(encoding="utf-8")
    assert len(ET.fromstring(svg).findall("{http://www.w3.org/2000/svg}circle")) == 3
    pairs["input_log_sha256"]["frozen_101"] = "a"*64
    with pytest.raises(ValueError, match="matched R7"):
        figure(scores, pairs)
