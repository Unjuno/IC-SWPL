import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from src.run import generate_timed, qwen_unpadded_attention_context


def test_qwen3_attention_backend_can_switch_per_profile_variant_and_preserves_outputs():
    torch.manual_seed(29)
    config=Qwen3Config(vocab_size=32,hidden_size=16,intermediate_size=32,
        num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,
        head_dim=4,max_position_embeddings=32,use_sliding_window=False,
        eos_token_id=2,pad_token_id=0)
    model=Qwen3ForCausalLM(config).eval()
    tokens=torch.tensor([[1,4,7,9],[2,5,8,11]])
    records={}
    for backend in ("eager","sdpa"):
        model.config._attn_implementation=backend
        assert model.model.layers[0].self_attn.config._attn_implementation==backend
        model.zero_grad(set_to_none=True)
        logits=model(input_ids=tokens,use_cache=False).logits
        loss=logits.float().square().mean()
        loss.backward()
        records[backend]=(logits.detach().clone(),
            {name:param.grad.detach().clone() for name,param in model.named_parameters()
             if param.grad is not None})
    eager_logits,eager_grads=records["eager"]
    sdpa_logits,sdpa_grads=records["sdpa"]
    assert torch.allclose(eager_logits,sdpa_logits,rtol=1e-5,atol=1e-6)
    assert eager_grads.keys()==sdpa_grads.keys()
    for name in eager_grads:
        assert torch.allclose(eager_grads[name],sdpa_grads[name],rtol=2e-5,atol=2e-6),name


def test_unpadded_qwen3_forward_matches_all_ones_attention_mask_omission():
    torch.manual_seed(31)
    config=Qwen3Config(vocab_size=32,hidden_size=16,intermediate_size=32,
        num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,
        head_dim=4,max_position_embeddings=32,use_sliding_window=False,
        eos_token_id=2,pad_token_id=0,attention_dropout=0.0)
    model=Qwen3ForCausalLM(config)
    examples=(torch.tensor([[1,4,7,9]]),torch.tensor([[2,5,8,11,13,15]]))
    for training in (True,False):
        model.train(training)
        for backend in ("eager","sdpa"):
            model.config._attn_implementation=backend
            for tokens in examples:
                mask=torch.ones_like(tokens)
                model.zero_grad(set_to_none=True)
                masked=model(input_ids=tokens,attention_mask=mask,labels=tokens,
                             use_cache=False)
                masked.loss.backward()
                masked_grads={name:param.grad.detach().clone() for name,param in model.named_parameters()
                              if param.grad is not None}
                model.zero_grad(set_to_none=True)
                unmasked=model(input_ids=tokens,labels=tokens,use_cache=False)
                unmasked.loss.backward()
                assert torch.allclose(masked.logits,unmasked.logits,rtol=1e-5,atol=1e-6)
                assert torch.allclose(masked.loss,unmasked.loss,rtol=1e-6,atol=1e-7)
                assert masked_grads.keys()=={name for name,param in model.named_parameters()
                                             if param.grad is not None}
                for name,param in model.named_parameters():
                    if param.grad is not None:
                        assert torch.allclose(masked_grads[name],param.grad,rtol=2e-5,atol=2e-6),name


def test_unpadded_qwen3_generation_omits_causal_mask_without_changing_tokens():
    torch.manual_seed(37)
    config=Qwen3Config(vocab_size=32,hidden_size=16,intermediate_size=32,
        num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,
        head_dim=4,max_position_embeddings=32,use_sliding_window=False,
        eos_token_id=None,pad_token_id=0,attention_dropout=0.0)
    model=Qwen3ForCausalLM(config).eval()
    prompt=torch.tensor([[1,4,7,9]])
    mask=torch.ones_like(prompt)

    class Tokenizer:
        pad_token_id=0
        eos_token_id=None

    for backend in ("eager","sdpa"):
        model.config._attn_implementation=backend
        observed=[]
        original=model.model._update_causal_mask

        def capture(attention_mask,*args,**kwargs):
            observed.append(attention_mask)
            return original(attention_mask,*args,**kwargs)

        model.model._update_causal_mask=capture
        prior=model.model.__dict__["_update_causal_mask"]
        regular=generate_timed(model,Tokenizer(),prompt,torch.device("cpu"),3,
                               attention_mask=mask)[0]
        assert observed and all(value is not None for value in observed)
        observed.clear()
        optimized=generate_timed(model,Tokenizer(),prompt,torch.device("cpu"),3,
                                 attention_mask=mask,assume_unpadded=True)[0]
        assert observed and all(value is None for value in observed)
        assert torch.equal(regular,optimized)
        assert model.model._update_causal_mask is prior
        delattr(model.model,"_update_causal_mask")


def test_unpadded_attention_context_restores_qwen_method_after_exception():
    class Core:
        def _update_causal_mask(self,attention_mask,input_tensor,cache_position,
                                past_key_values,output_attentions=False):
            return attention_mask

    class Model:
        model=Core()

    model=Model()
    core=model.model
    mask=object()
    assert core._update_causal_mask(mask,None,None,None) is mask
    with pytest.raises(RuntimeError,match="generation failed"):
        with qwen_unpadded_attention_context(model,True):
            assert core._update_causal_mask(mask,None,None,None) is None
            raise RuntimeError("generation failed")
    assert core._update_causal_mask(mask,None,None,None) is mask
