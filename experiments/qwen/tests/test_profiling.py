import json

import pytest
import torch

from src.profiling import (PROFILE_VARIANTS, controller_difference, controller_sha,
                           same_profile_hardware, validate_f1_artifacts)
from src.data import digest


def test_profile_variants_cover_chunk_sizes_and_reference_recompute():
    assert PROFILE_VARIANTS == (
        (32768, True), (65536, True), (131072, True), (65536, False)
    )


def test_controller_profile_helpers_are_stable_and_measure_changes():
    reference = {"weight": torch.tensor([1.0, 2.0], dtype=torch.float32),
                 "bias": torch.tensor([-1.0], dtype=torch.float32)}
    same = {key: value.clone() for key, value in reference.items()}
    changed = {"weight": torch.tensor([1.0, 2.5]), "bias": torch.tensor([-1.0])}

    assert controller_sha(reference) == controller_sha(same)
    assert controller_sha(reference) != controller_sha(changed)
    assert controller_difference(reference, same) == {"max_abs": 0.0, "rms": 0.0, "numel": 3}
    result = controller_difference(reference, changed)
    assert result["max_abs"] == 0.5
    assert result["rms"] == (0.25 / 3) ** 0.5
    assert result["numel"] == 3


def test_profile_requires_completed_matching_f1_smoke(tmp_path):
    config = {"stage": "smoke",
              "model": {"id": "Qwen/Qwen3-0.6B", "revision": "a" * 40},
              "tokenizer": {"id": "Qwen/Qwen3-0.6B", "revision": "a" * 40},
              "layer": 14, "shape": [1024, 3072], "dtype": "bfloat16",
              "alpha": 0.05, "copula_dim": 4, "chunk": 65536, "recompute": True,
              "initial_support_fraction": 0.25}
    environment = {"python": "3.12.3", "torch": "2.6.0+cu124", "cuda": "12.4",
                   "gpu": "RTX 4060", "vram_bytes": 8585216000,
                   "nvidia_smi": "RTX 4060, 621.01, 1000 MHz, 8000 MHz, 8192 MiB"}
    summary = {"zero_exact": True, "cache_greedy_equal": True, "base_sha": "b" * 64,
               "controller_gradient_finite": True, "base_frozen": True,
               "cache_logits": {"greedy_sequence_equal": True, "argmax_steps": 3},
               "stats": {"changed_fraction": 0.5, "delta_max": 0.04, "cap_abs": 0.05},
               "rounding_audit": {"max_realized_delta": 0.04, "cap_abs": 0.05}}
    artifacts = {"run.json": {"command": "smoke", "config_sha": digest(config),
                              "seed": 101, "git_commit": "commit", "code_tree_sha": "tree"},
                 "config.json": config, "status.json": {"state": "complete"},
                 "environment.json": environment, "summary.json": summary}
    for name, value in artifacts.items():
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")

    result = validate_f1_artifacts(tmp_path, config, "commit", "tree", 101)
    assert len(result["run_sha256"]) == 64
    assert len(result["summary_sha256"]) == 64
    same_profile_hardware(environment, dict(environment, nvidia_smi=
        "RTX 4060, 621.01, 2000 MHz, 8000 MHz, 8192 MiB"))

    with pytest.raises(ValueError, match="code provenance"):
        validate_f1_artifacts(tmp_path, config, "other", "tree", 101)
    changed = dict(environment, nvidia_smi="RTX 4060, 622.00, 2000 MHz, 8000 MHz, 8192 MiB")
    with pytest.raises(ValueError, match="driver"):
        same_profile_hardware(environment, changed)
