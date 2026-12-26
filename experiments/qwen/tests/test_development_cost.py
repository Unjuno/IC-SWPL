from pathlib import Path
import pytest

from tools.development_cost import estimate
from src.data import read_json, digest


def test_normal_cost_counts_fixed_baseline_once_and_preserves_every_draw():
    root = Path(__file__).resolve().parents[1]
    cfg = read_json(root / "configs/f3.4b.json")
    data = read_json(root / "results/qwen3-4b-development-cost-2026-12-26.json")
    assert data["config_sha256"] == digest(cfg)
    rates = data["r7_cpu_bf16_4_threads"]
    for count, total in [(1, 5120), (3, 14848)]:
        report = estimate(cfg, count, rates)
        assert report == next(row for row in data["projections"] if len(row["seeds"]) == count)
        assert report["by_arm"]["frozen"]["eval_requests"] == 256
        assert report["by_arm"]["swpl_corr"]["eval_requests"] == count * 256 * 4
        assert report["by_arm"]["swpl_corr_mean_eval"]["eval_requests"] == count * 256
        assert report["counts"]["eval_requests"] == total
        assert report["counts"]["training_micro_forwards"] == 8000 * count
        assert report["counts"]["optimizer_updates"] == 500 * count
        assert report["counts"]["eval_processes"] == 1 + 7 * count
        assert report["cpu_hours"]["slow"] > report["cpu_hours"]["fast"] > report["four_arm_cpu_hours"]
        assert "sft" not in report["by_arm"]
    with pytest.raises(ValueError, match="seed count"):
        estimate(cfg, 4, rates)
