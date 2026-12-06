import json
import re
from pathlib import Path


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_qwen3_4b_configs_pin_repository_revision_and_target_matrix():
    names = (
        "f0.4b.json",
        "f0.fp32.4b.json",
        "f3.minimum.4b.json",
        "f3.minimum.fp32.4b.json",
        "f3.4b.json",
        "f3.fp32.4b.json",
    )
    revisions = set()
    for name in names:
        config = json.loads((CONFIG_DIR / name).read_text(encoding="utf-8"))
        assert config["model"]["id"] == "Qwen/Qwen3-4B"
        assert config["tokenizer"]["id"] == "Qwen/Qwen3-4B"
        assert re.fullmatch(r"[0-9a-f]{40}", config["model"]["revision"])
        assert config["tokenizer"]["revision"] == config["model"]["revision"]
        revisions.add(config["model"]["revision"])
        assert config["layer"] == 14
        assert config["shape"] == [2560, 9728]
        assert config["dtype"] == ("float32" if ".fp32." in name else "bfloat16")
    assert revisions == {"1cfa9a7208912126459214e8b04321603b3df60c"}


def test_original_qwen3_06b_configs_remain_unchanged():
    config = json.loads((CONFIG_DIR / "f3.minimum.json").read_text(encoding="utf-8"))
    assert config["model"]["id"] == "Qwen/Qwen3-0.6B"
    assert config["shape"] == [1024, 3072]
    assert config["steps"] == 10
