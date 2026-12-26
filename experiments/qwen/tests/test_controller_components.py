"""R15 controller partitions have no overlap and can detect different initial weights."""
from copy import deepcopy

import pytest
import torch

from src.distribution import Controller, LowRank
from tools import controller_components as audit


def test_head_boundaries_and_separate_prompt_bias():
    s = Controller(3, 4, 5, d=4).state_dict()
    groups = audit.components("swpl_static", s)
    assert groups["prompt_matrix"].keys() == {"prompt.weight"}
    assert groups["prompt_bias"].keys() == {"prompt.bias"}
    for k in ("net.2.bias", "net.2.weight"):
        assert torch.equal(groups["marginal"][k], s[k][:10])
        assert torch.equal(groups["loadings"][k], s[k][10:])
    assert sum(t.numel() for g in groups.values() for t in g.values()) == sum(t.numel() for t in s.values())
    with pytest.raises(ValueError, match="head"):
        audit.components("det", s)
    with pytest.raises(ValueError, match="names"):
        audit.components("swpl_corr", {**s, "extra": torch.zeros(1)})
    with pytest.raises(ValueError, match="factors"):
        audit.components("lora", s)


@pytest.mark.parametrize("different", [False, True])
def test_common_head_identity_uses_initial_bytes_and_reconciles_totals(monkeypatch, different):
    corr = Controller(3, 4, 5, d=4).state_dict()
    ind = {k: v[:10].clone() if k.startswith("net.2") else v.clone() for k, v in corr.items()}
    if different:
        ind["net.2.bias"][5] = -0.0  # Numerically equal, different stored sign.
    weights = {"swpl_corr": corr, "swpl_ind": ind, "swpl_static": deepcopy(corr),
               "det": deepcopy(ind), "lora": LowRank(3, 4, 1).state_dict()}
    records, states = [], {}
    for arm, start in weights.items():
        end = deepcopy(start)
        end["a" if arm == "lora" else "prompt.bias"][0] += 1
        states[arm] = {0: dict(controller=start, data_sha="abc"), 100: dict(controller=end, data_sha="abc")}
        counts = audit.changes(start, end)
        check = dict(commit="0"*40, config_sha="1"*64, watcher_log_sha256="2"*64,
                     copies=[dict(change_from_initial=counts)])
        records.append((dict(arm=arm, checkpoint_report=check,
                             parameters=dict(trainable_parameters=counts["numel"])), []))
    monkeypatch.setattr(audit, "traces", lambda root: records)
    monkeypatch.setattr(audit, "snapshot", lambda root, row, step: states[row["arm"]][step])
    report = audit.compare(None)
    assert not report["shutdown_authorized"]
    arms = report["arms"]
    assert arms["swpl_corr"]["common_entries_vs_corr"] - arms["swpl_ind"]["common_entries_vs_corr"] == 68
    for arm in ("swpl_ind", "det"):
        assert arms[arm]["same_initial_bytes_vs_corr"] is (not different)
        assert "loadings" not in arms[arm]["updates_by_component"]
    assert arms["lora"]["same_initial_bytes_vs_corr"] is None
    assert arms["swpl_static"]["updates_by_component"]["prompt_matrix"]["changed"] == 0
    assert arms["swpl_static"]["updates_by_component"]["prompt_bias"]["changed"] == 1
    states["det"][100]["data_sha"] = "bad"
    with pytest.raises(ValueError, match="manifest"):
        audit.compare(None)
    records[0][0]["parameters"]["trainable_parameters"] += 1
    with pytest.raises(ValueError, match="reconcile"):
        audit.compare(None)


def test_missing_bundle_does_not_fall_back_to_measured_numbers(tmp_path):
    row = audit.traces(audit.STUDY)[0][0]
    with pytest.raises(ValueError, match="missing verified copy"):
        audit.snapshot(tmp_path, row, 0)
    row["checkpoint_report"]["copies"][0]["tag"] = "lora_101-after-000"
    with pytest.raises(ValueError, match="wrong training copy"):
        audit.snapshot(tmp_path, row, 0)


def test_component_report_matches_watcher_and_measurements():
    from tools.plot_training import ROOT, STUDY
    from src.data import digest, read_json

    report = read_json(STUDY / "components.json")
    pairs = audit.traces(STUDY)
    assert set(report["arms"]) == {r["arm"] for r, _ in pairs}
    assert report["data_sha"] == digest(read_json(ROOT / "manifest.json"))
    assert report["scope"] == "R15_CONTROLLER_COMPONENTS" and report["seed"] == 101
    assert report["steps"] == [0, 100] and report["shutdown_authorized"] is False
    for row, _ in pairs:
        arm, check = row["arm"], row["checkpoint_report"]
        data = report["arms"][arm]
        assert (report["training_commit"], report["config_sha"]) == (check["commit"], check["config_sha"])
        assert data["watcher_sha256"] == check["watcher_log_sha256"]
        assert data["initial_tensor_sha256"] == check["copies"][0]["controller_sha256"]
        assert data["terminal_tensor_sha256"] == check["copies"][-1]["controller_sha256"]
        total = check["copies"][-1]["change_from_initial"]
        parts = data["updates_by_component"]
        for name in ("changed", "numel"):
            assert sum(d[name] for d in parts.values()) == total[name]
        assert max(d["max_abs"] for d in parts.values()) == total["max_abs"]
        assert sum(d["numel"] * d["rms"]**2 for d in parts.values()) == pytest.approx(total["numel"] * total["rms"]**2)
        if arm == "lora":
            assert data["same_initial_bytes_vs_corr"] is None and data["common_entries_vs_corr"] == 0
            assert set(parts) == {"a", "b"}
        else:
            assert data["common_entries_vs_corr"] == row["parameters"]["trainable_parameters"]
            assert data["same_initial_bytes_vs_corr"] is True
            assert parts["marginal"]["numel"] == 170
            assert parts.get("loadings", {}).get("numel", 0) == (68 if arm in {"swpl_corr", "swpl_static"} else 0)
            if arm == "swpl_static":
                assert parts["prompt_matrix"]["changed"] == 0
