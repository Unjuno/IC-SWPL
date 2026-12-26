from types import SimpleNamespace

import pytest
import torch
from torch import nn

from src.distribution import BoundLinear
from tools.probe_local_batch import replay, separate_bindings, tokens_through_eos


def test_rejects_grad_mode_and_never_leaves_an_active_binding():
    original = BoundLinear(nn.Linear(3, 2, bias=False)).eval()
    mlp = SimpleNamespace(down_proj=original)
    weights = [torch.full((2, 3), float(j)) for j in (1, 3)]
    with pytest.raises(ValueError, match="inference"):
        with separate_bindings(mlp, weights):
            pass
    with torch.inference_mode():
        with pytest.raises(RuntimeError, match="deliberate"):
            with separate_bindings(mlp, weights) as separate:
                assert torch.equal(mlp.down_proj(torch.ones(2, 1, 3)),
                                   torch.tensor([[[3., 3.]], [[9., 9.]]]))
                assert all(p._effective is w for p, w in zip(separate.layers, weights))
                with pytest.raises(ValueError, match="dimension"):
                    mlp.down_proj(torch.ones(1, 1, 3))
                raise RuntimeError("deliberate")
    assert mlp.down_proj is original
    assert original._effective is None and all(p._effective is None for p in separate.layers)


def test_eos_is_trimmed_per_request_including_multiple_stop_ids():
    assert tokens_through_eos([4, 1, 2, 3], [1, 5]) == [4, 1]
    assert tokens_through_eos([4, 1], 3) == [4, 1]
    assert tokens_through_eos([4, 1, 0], 1) == [4, 1]


def test_tiny_qwen_replays_each_row_on_its_own_fixed_weight():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(3)
    config = Qwen3Config(vocab_size=48, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                         max_position_embeddings=32, use_sliding_window=False, eos_token_id=None,
                         pad_token_id=0, attention_dropout=0.0)
    model = Qwen3ForCausalLM(config).eval()
    mlp = model.model.layers[0].mlp
    original = BoundLinear(mlp.down_proj).eval()
    mlp.down_proj = original
    harness = SimpleNamespace(model=model, tok=SimpleNamespace(pad_token_id=0, eos_token_id=None),
                              device=torch.device("cpu"), cfg={"layer": 0}, bind=original.bind)
    weights = [torch.randn_like(original.base.weight) for _ in range(4)]
    prompts = [torch.tensor([[1, 3, 7, index + 5]]) for index in range(4)]
    with torch.inference_mode():
        serial, info = replay(harness, prompts, weights, 5, False)
        batch, other = replay(harness, prompts, weights, 5, True)
        assert batch == serial and info["token_digest"] == other["token_digest"]
        assert other["forward_calls"] == [5]
        inverse, _ = replay(harness, prompts[::-1], weights[::-1], 5, True)
        assert inverse == serial[::-1]
        with pytest.raises(ValueError, match="equal-length"):
            replay(harness, [prompts[0][:, :-1], prompts[1]], weights[:2], 5, True)
    assert mlp.down_proj is original and original._effective is None
