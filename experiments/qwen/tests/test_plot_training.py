"""Offline graph checks using generated fixtures only."""
import json
from xml.etree import ElementTree as ET

import pytest

from src.data import write_json
from tools import plot_training as chart


def record(root, arm, commit="a"*40):
    dest = root / arm
    dest.mkdir()
    events = dest / "events.jsonl"
    events.write_bytes(b"{}\n")
    log = dest / "train_metrics.jsonl"
    rows = [dict(step=i, loss=10+i%2, target_tokens=42*i, length_skips=0) for i in range(1,101)]
    raw = b"".join(json.dumps(x).encode()+b"\n" for x in rows)
    log.write_bytes(raw)
    check = dict(arm=arm, seed=101, config_sha="c"*64, commit=commit, code_tree_sha="d"*64,
                 terminal_copy_verified=True, last_backed_up_step=100, watcher_log_sha256=chart.file_sha(events),
                 copies=[{"metrics_sha256": chart.metrics_chain_digest(raw)}])
    measurement = dict(checkpoint_report=check, arm=arm, seed=101, scope="SINGLE_ARM_DEVELOPMENT_TRAINING",
        update_seconds=[80]*100, update_with_save_seconds={"median": 80}, metrics_file_sha256=chart.file_sha(log),
        token_skip_counter_sha256=chart.digest([(i*42,0) for i in range(1,101)]), updates=100, micro_forwards=1600,
        target_tokens=4200, length_skips=0, parameters={"additional_parameters": 25000}, base_sha="0"*64,
        process_seconds=8100, peak_reserved_bytes=10*2**30, peak_allocated_bytes=8*2**30, runtime_bytes=15*2**30)
    write_json(dest / "measurement.json", measurement)


def test_chart_input_counts_labels_and_intermediate_timings(tmp_path):
    with pytest.raises(ValueError):
        chart.traces(tmp_path)
    for i, arm in enumerate(chart.NORMAL_F3_ARMS):
        record(tmp_path, arm)
        svg = chart.training_figure(chart.traces(tmp_path))
        tree = ET.fromstring(svg)
        assert svg.count("135.00") == i+1 and "4,200 target tokens" in svg
        assert len(tree.findall("{http://www.w3.org/2000/svg}circle")) == 100*(i+1)
        assert all(chart.LABELS[a] in svg for a in chart.NORMAL_F3_ARMS[:i+1])
        assert str(i+1)+" of 5" in svg
    (tmp_path / "det/train_metrics.jsonl").write_bytes(b"{}\n")
    with pytest.raises(ValueError):
        chart.traces(tmp_path)


def test_no_omitted_condition_or_different_release(tmp_path):
    record(tmp_path, "swpl_ind")
    with pytest.raises(ValueError, match="consecutive"):
        chart.traces(tmp_path)
    record(tmp_path, "swpl_corr", "e"*40)
    with pytest.raises(ValueError, match="provenance"):
        chart.traces(tmp_path)
