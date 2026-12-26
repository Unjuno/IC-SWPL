import argparse
from contextlib import contextmanager
from copy import deepcopy
import math
from types import SimpleNamespace

import pytest
import torch

from src.data import digest, read_json
from tools import replay_likelihood as ll

SPEC = read_json(ll.DESIGN)
PLAN = read_json(ll.PLAN)


def test_likelihood_plan_and_aliases():
    assert digest(SPEC) == "e2e6a89c27c9f58df9b14c088ea21af310cbd682ea8641f88cb5de704b7dfc37"
    assert digest(PLAN) == SPEC["panel_sha256"]
    assert SPEC["draws_per_example"] == PLAN["draws_per_example"]
    assert len(PLAN["ordered_ids"])*sum(SPEC["draws_per_example"].values()) == SPEC["request_count"] == 640
    assert {ll.source(a) for a in ll.ARMS} == {"frozen", *ll.NORMAL_F3_ARMS}
    assert all(ll.source(a) == "swpl_corr" for a in ll.CONTROLS[1:])
    with pytest.raises(ValueError):
        ll.execute(argparse.Namespace(execute=False))


def test_shifted_causal_loss_breakdown_and_mask():
    logits = torch.tensor([[[99., 0.], [0., 0.], [0., 1.], [1., 0.], [99., 0.]]])
    labels = torch.tensor([[-100, -100, 1, 1, 1]])
    first = math.log(2.)
    second, eos = math.log1p(math.exp(-1)), math.log1p(math.exp(1))
    correct = (first+second+eos)/3
    x = ll.components(logits, labels, 2, correct)
    assert x["target_tokens"] == 3
    assert x["with_eos"] == pytest.approx(correct)
    assert x["first_token"] == pytest.approx(first)
    assert x["content"] == pytest.approx((first+second)/2)
    assert x["eos"] == pytest.approx(eos)
    with pytest.raises(ValueError):
        ll.components(logits, labels, 2, 0.0)
    labels[0, 0] = 1
    with pytest.raises(ValueError):
        ll.components(logits, labels, 2, correct)


def test_one_prior_bind_before_answer_no_generation():
    calls = []

    class T:
        eos_token_id = 2

        def apply_chat_template(self, messages, **opts):
            assert messages == [{"role": "user", "content": "Prompt only"}]
            assert opts["add_generation_prompt"] and opts["tokenize"] and not opts["enable_thinking"]
            return [0, 1]

        def encode(self, text, **opts):
            assert text == "answer" and calls == ["effective", "bind"]
            calls.append("target")
            return [1]

    def effective(p, rng):
        assert p.tolist() == [[0, 1]] and not calls
        assert rng.initial_seed() == ll.run.rng_for("cpu", 101, "swpl_corr", "dev1", 2, "eval").initial_seed()
        calls.append("effective")
        return torch.ones(2, 3, dtype=torch.bfloat16)

    @contextmanager
    def bind(weight):
        assert weight.shape == (2, 3)
        calls.append("bind")
        h.wrapper.bind_count += 1
        yield
        calls.append("exit")

    def forward(*, input_ids, labels, use_cache):
        assert labels.tolist() == [[-100, -100, 1, 2]] and not use_cache and calls[-1] == "target"
        calls.append("forward")
        return SimpleNamespace(logits=torch.zeros(1, 4, 3), loss=math.log(3.))

    h = SimpleNamespace(model=forward, bind=bind, wrapper=SimpleNamespace(bind_count=0), arm="swpl_corr",
                        effective=effective, device=torch.device("cpu"), tok=T())
    row = dict(id="dev1", task="arc", prompt="Prompt only", reference="answer")
    item = dict(id="dev1", task="arc", draw=2, prompt_tokens=2, length_failure=False,
                request_fits=True, answer_token_nll=None, answer_tokens=0)
    cfg = {"max_tokens": 512, "max_new_tokens": 128}
    result = ll.measure(h, row, item, cfg, 101)
    assert calls == ["effective", "bind", "target", "forward", "exit"]
    assert result["with_eos"] == pytest.approx(math.log(3.)) and len(result["effective_weight_sha256"]) == 64
    with pytest.raises(ValueError):
        ll.measure(h, row, {**item, "length_failure": True}, cfg, 101)


def test_item_and_token_weighting_and_integrity():
    rows = [{"id": i, "task": i.split(":")[0]} for i in PLAN["ordered_ids"]]
    records = []
    for a in ll.ARMS:
        for arm, t, key, draw in ll.keys(a, rows, SPEC["draws_per_example"]):
            n = 2 if t == "arc" else 4
            loss = (1 if n == 2 else 3) + (draw if arm == "swpl_corr" else 0)
            records.append(dict(arm=arm, task=t, id=key, draw=draw, target_tokens=n,
                                **{k: loss for k in ll.COMPONENTS}))
    s = ll.summarize(records, rows, SPEC)
    assert s["arms"]["frozen"]["macro"]["with_eos"] == 2
    assert s["arms"]["frozen"]["token_weighted_nll"] == pytest.approx(7/3)
    assert s["arms"]["swpl_corr"]["requests"] == 128
    assert all(r["macro"]["content"] == 1.5 for r in s["correlated_minus_control"].values())
    for bad in (records[:-1], [records[0], *records[:-1]], [*records[1:], records[0]]):
        with pytest.raises(ValueError):
            ll.summarize(bad, rows, SPEC)
    for change in (dict(eos=10), dict(content=float("nan")), dict(target_tokens=1)):
        broken = deepcopy(records)
        broken[-1].update(change)
        with pytest.raises(ValueError):
            ll.summarize(broken, rows, SPEC)


@torch.no_grad()
def test_tiny_qwen_answer_change_cannot_change_replayed_effective_weight():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    class TinyTokenizer:
        eos_token_id = 2

        def apply_chat_template(self, messages, **opts):
            assert messages[0]["content"] == "same prompt"
            return [1, 6, 3, 4]

        def encode(self, text, **opts):
            return [int(text)]

    torch.manual_seed(644)
    config = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=4, max_position_embeddings=32,
                         use_sliding_window=False, eos_token_id=2, pad_token_id=0)
    model = Qwen3ForCausalLM(config).eval().to(dtype=torch.bfloat16)
    cfg = dict(max_tokens=32, max_new_tokens=8, layer=0, shape=[16, 32], alpha=.05, copula_dim=4,
               chunk=128, lora_rank=2, recompute=True)
    tok = TinyTokenizer()
    base = ll.run.model_hash(model)
    row = dict(id="example", task="gsm8k", prompt="same prompt")
    item = dict(id="example", task="gsm8k", draw=0, prompt_tokens=4, length_failure=False,
                request_fits=True, answer_token_nll=None, answer_tokens=0)
    for arm in ll.ARMS:
        h = ll.run.Harness(cfg, model, tok, torch.device("cpu"), arm)
        if h.controller is not None:
            h.controller.eval()
        x, y = [ll.measure(h, dict(**row, reference=t), item, cfg, 101) for t in ("9", "15")]
        assert x["effective_weight_sha256"] == y["effective_weight_sha256"]
        assert (x["effective_weight_sha256"] is None) == (arm == "frozen")
        assert x["target_tokens"] == y["target_tokens"] == 2
        assert x["first_token"] != y["first_token"]
        if h.wrapper is not None:
            assert h.wrapper.bind_count == 2
            model.model.layers[0].mlp.down_proj = h.wrapper.base
        assert ll.run.model_hash(model) == base


def test_reports_with_unmatched_digests_rejected_before_loading_model(monkeypatch, tmp_path):
    train = dict(scope="R15_NORMAL_TRAINING_RESOURCES", seed=101, commit=SPEC["training_commit"],
                 config_sha="mismatched", code_tree_sha="b"*64, base_sha="a"*64,
                 notebook_audit_sha256="e"*64, archive_sha256="f"*64, arms=[])
    a = SimpleNamespace(baseline=tmp_path, methods=tmp_path, data=None, training_report=tmp_path/"r.json",
                        report_sha256=digest(train), scores_sha256="a"*64)
    ll.write_json(a.training_report, train)
    monkeypatch.setattr(ll, "report", lambda *args: {"requests": 640})
    monkeypatch.setattr(ll, "panel", lambda *args: (PLAN, []))
    with pytest.raises(ValueError, match="matched training"):
        ll.checked_sources(a, SPEC, {})
