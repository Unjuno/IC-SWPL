"""Use synthetic controller bytes and a tiny causal Qwen model. No R15 inference here."""
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from safetensors.torch import save
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from tools import controller_release as r
from src.data import digest, read_json, write_json


def example():
    first = read_json(r.EVIDENCE / "seed_101/swpl_corr/measurement.json")
    cfg = r.run.read_config(r.CONFIG)
    rows = []
    for name in r.NORMAL_F3_ARMS:
        row = deepcopy(first)
        row["checkpoint_report"]["arm"] = row["arm"] = name
        row["checkpoint_report"]["copies"][-1]["arm"] = name
        row["handoff_sha256"] = "f"*64
        rows.append(row)
    props = dict(seed=r.SEED, code_tree_sha=first["checkpoint_report"]["code_tree_sha"],
                 config_sha=digest(cfg), base_sha=first["base_sha"])
    report = dict(**props, commit=r.TRAIN_COMMIT, scope="R15_NORMAL_TRAINING_RESOURCES", arms=rows,
                  archive_sha256="b"*64, budget_audit_sha256="c"*64, notebook_audit_sha256="d"*64,
                  archived_ledger_sha256="e"*64)
    transport = dict(verified=True, archive_sha256="f"*64, run=dict(**props, arm=r.ARM, git_commit=r.TRAIN_COMMIT))
    return cfg, report, transport


def test_no_release_from_one_arm_or_wrong_archive():
    cfg, report, transport = example()
    assert r.provenance(report, digest(report), transport, cfg)["seed"] == 101
    with pytest.raises(ValueError):
        r.provenance(report, "0"*64, transport, cfg)
    with pytest.raises(ValueError):
        r.provenance(report, digest(report), {**transport, "archive_sha256": "0"*64}, cfg)
    for change in (lambda rows: rows.pop(), lambda rows: rows[-1]["checkpoint_report"].update(terminal_copy_verified=False),
                   lambda rows: rows[-1]["checkpoint_report"]["copies"][-1].update(seed=102),
                   lambda rows: rows[-1]["checkpoint_report"].update(watcher_incidents=[{"event": "error"}])):
        bad = deepcopy(report)
        change(bad["arms"])
        with pytest.raises(ValueError):
            r.provenance(bad, digest(bad), transport, cfg)


def test_pack_minimal_controller_check_digest_and_corrupt_bytes(tmp_path, monkeypatch):
    cfg, report, transport = example()
    c, _ = r.run.checkpoint_validation_components(cfg, r.ARM)
    raw = save(c.state_dict())
    report["arms"][0]["controller_sha256"] = sha256(raw).hexdigest()
    source = tmp_path / "input.zip"
    with ZipFile(source, "w") as z:
        z.writestr("checkpoint/controller.safetensors", raw)
        z.writestr("checkpoint/config.json", r.json.dumps(cfg))
        z.writestr("data/dev.jsonl", "do not include")
    out = tmp_path / "controller"
    write_json(source.with_suffix(".manifest.json"), {"schema": 2})
    path = tmp_path / "training.json"
    write_json(path, report)
    monkeypatch.setattr(r, "verify_handoff", lambda *_: transport)
    monkeypatch.setattr(r.run, "require_clean_checkout", lambda: "2"*40)
    monkeypatch.setattr(r.run, "training_code_sha", lambda: r.LIBRARY)
    r.export(path, digest(report), source, out)
    assert {f.name for f in out.iterdir()} == {"controller.safetensors", "manifest.json"}
    stamp = digest(read_json(out / "manifest.json"))
    card, weights = r.open_controller(out, stamp)
    assert card["export_commit"] == "2"*40
    assert all(torch.equal(weights[k], value) for k, value in c.state_dict().items())
    with pytest.raises(FileExistsError):
        r.export(path, digest(report), source, out)
    with pytest.raises(ValueError):
        r.open_controller(out, "3"*64)
    (out / "controller.safetensors").write_bytes(raw[:-1])
    with pytest.raises(ValueError):
        r.open_controller(out, stamp)


def test_single_prompt_binds_one_real_matrix_for_every_forward_and_releases(monkeypatch):
    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 2

        def apply_chat_template(self, messages, **opts):
            assert opts["add_generation_prompt"] and not opts["enable_thinking"]
            return [1, 4, 7] if messages[0]["content"] == "small" else list(range(31))

        def decode(self, x, **kwargs):
            return " ".join(str(i) for i in x.tolist())

    torch.manual_seed(8)
    config = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=4, max_position_embeddings=32,
                         use_sliding_window=False, eos_token_id=None, pad_token_id=0)
    model = Qwen3ForCausalLM(config).eval().to(dtype=torch.bfloat16)
    cfg = dict(max_tokens=32, max_new_tokens=4, layer=0, shape=[16, 32], alpha=.05, copula_dim=4,
               chunk=128, lora_rank=2, recompute=True)
    h = r.run.Harness(cfg, model, Tokenizer(), torch.device("cpu"), r.ARM)
    base = r.run.model_hash(model)
    observed, func = [], h.effective

    def counted(prompt, generator):
        observed.append(generator.initial_seed())
        return func(prompt, generator)

    monkeypatch.setattr(h, "effective", counted)
    with pytest.raises(ValueError):
        r.generate(h, "too long")
    assert not observed
    record = r.generate(h, "small")
    assert len(observed) == record["binding_count"] == 1
    assert record["generation_forward_calls"] == record["projection_calls"] == 4
    assert 0 < record["weights"]["delta_max"] <= h.cap
    assert h.wrapper._effective is None and not h.wrapper._forward_pre_hooks
    assert base == r.run.model_hash(model) and len(record["effective_weight_sha256"]) == 64
    assert record["prompt_sha256"] == digest("small")
    with pytest.raises(ValueError):
        r.infer(SimpleNamespace(execute=False))
