"""The offline audit must catch response leakage and incorrect update-level counters."""
import pytest

from tools import replay_training_inputs as inputs


class TinyTokenizer:
    eos_token_id = 99

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert messages == [{"role": "user", "content": "question only"}]
        assert tokenize and add_generation_prompt and not enable_thinking
        return [1, 2, 3]

    def encode(self, answer, *, add_special_tokens):
        assert not add_special_tokens
        return [4, 5] if answer == "original" else [6]


def test_actual_mask_and_changed_reference(monkeypatch):
    row = {"prompt": "question only", "reference": "original", "id": "x", "task": "gsm8k"}
    observed = inputs.tokenize(TinyTokenizer(), row)
    assert observed == {"id": "x", "task": "gsm8k", "prompt_tokens": 3, "target_tokens": 3,
                        "prompt_ids_sha256": inputs.digest([1, 2, 3])}
    original = inputs.run.ids_for

    def leak(tok, row, device, training=False):
        data = original(tok, row, device, training)
        if training and row["reference"] != "original":
            data[0][0, 1] = data[1][0, -2]
        return data

    monkeypatch.setattr(inputs.run, "ids_for", leak)
    with pytest.raises(ValueError, match="entered the prompt"):
        inputs.tokenize(TinyTokenizer(), row)


def test_skip_reshuffle_and_loss_weight_are_reconstructed_separately():
    rows = [{"id": i, "task": "arc" if i % 2 == 0 else "gsm8k", "prompt_tokens": 2, "target_tokens": i+2}
            for i in range(4)]
    cfg = {"steps": 3, "grad_accum": 2, "max_tokens": 6}
    r = inputs.schedule(rows, cfg, 101)
    # The two permutations are [0,3,2,1] and [3,2,0,1]. Item 3 is too long.
    assert r["accepted_id_sequence_sha256"] == inputs.digest([0, 2, 1, 2, 0, 1])
    assert r["epochs_started"] == 2 and r["visited_rows"] == 8 and r["unique_ids"] == 3
    assert r["eos_tokens"] == r["presentations"] == 6 and r["length_skips"] == 2
    assert r["tasks"]["arc"]["target_length_counts"] == {"2": 2, "4": 2}
    assert r["eos_fraction_of_tokens"] == 6/18
    assert r["eos_fraction_of_loss_coefficients"] == pytest.approx((1/2 + 1/3 + 1/4) / 3)
    metrics = [{"step": i, "target_tokens": t, "length_skips": s}
               for i, (t, s) in enumerate([(6, 1), (13, 2), (18, 2)], 1)]
    inputs.check_trace(r, metrics, cfg)
    metrics[0]["target_tokens"] += 1
    with pytest.raises(ValueError, match="counters"):
        inputs.check_trace(r, metrics, cfg)
    with pytest.raises(ValueError, match="eligible"):
        inputs.schedule(rows, {**cfg, "max_tokens": 1}, 101)
    with pytest.raises(ValueError, match="distinct"):
        inputs.schedule(rows*2, cfg, 101)
