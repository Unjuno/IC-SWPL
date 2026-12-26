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
