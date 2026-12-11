import json
import math
import time
import numpy as np
import pytest
import torch
from torch import nn
from src.distribution import (Controller, BoundLinear, bounded_cast, copula_uniform,
                              expected, knots_from_logits, quantile, _linear_quantiles, stats)
from src.data import (make_row, numeric, score, prepare_scorer, digest, sample_rows,
                      validate_split, write_json, read_json)
from src.analysis import (paired_bootstrap, paired_bootstrap_arrays, decision,
                          _student_t_quantile, summarize, repeat_deterministic_rows)
from src.calibrate import (_wilson, calibrate as run_calibration, simulate_pair,
                           simulate_shared_target_null_family)
from src import run as run_module
from src.run import (Harness, compare_generation_outputs, generate_timed, generate_wall_timed, ids_for,
                    move_training_tensors, prompt_condition, prompt_conditions, resource_end,
                    prepare_evaluation_precision, model_hash, resolved_evaluation_dtype,
                    resolved_evaluation_job_seconds,
                    pack_training_examples,
                    summarize_training_input_cache,
                    require_finite_update,
                    validate_generation_weight_trace,
                    write_eval_record, generate_wall_timed, summarize_evaluation_counts,
                    summarize_eval_request_times, update_nll_totals)


def test_training_input_cache_stats_read_condition_from_fourth_field():
    condition=torch.arange(6,dtype=torch.float32).reshape(2,3)
    cache=[(torch.ones(1),torch.ones(2),torch.ones(1),condition),
           (torch.ones(1),torch.ones(2),torch.ones(1),None)]
    assert summarize_training_input_cache(cache)==(1,condition.numel()*condition.element_size())
    with pytest.raises(ValueError,match="exactly four fields"):
        summarize_training_input_cache([(None,None,None,None,None)])


def test_weight_diagnostic_quantiles_match_torch_for_small_tensors():
    values=torch.tensor([0.0,4.0,1.0,3.0,2.0,9.0,7.0,8.0,5.0,6.0])
    actual=_linear_quantiles(values,(.5,.9,.99))
    expected=torch.quantile(values,torch.tensor([.5,.9,.99]))
    torch.testing.assert_close(actual,expected,rtol=0,atol=1e-6)
    record=stats(torch.ones(10),torch.ones(10)+values,0.1)
    assert record["abs_q50_q90_q99"]==pytest.approx(expected.tolist(),abs=1e-6)


def test_fp32_sensitivity_cast_preserves_training_and_records_evaluation_fingerprints():
    from types import SimpleNamespace
    model=nn.Linear(7,5).to(dtype=torch.bfloat16)
    original={name:value.detach().clone() for name,value in model.state_dict().items()}
    trained_sha=model_hash(model)
    train_identity,eval_identity=prepare_evaluation_precision(model,"bfloat16","float32")
    assert train_identity==trained_sha
    assert eval_identity==model_hash(model)
    assert eval_identity!=trained_sha
    assert all(value.dtype==torch.float32 for value in model.parameters())
    assert all(torch.equal(model.state_dict()[name].to(torch.bfloat16),value)
               for name,value in original.items())
    args=SimpleNamespace(command="eval",split="dev",arm="swpl_corr",device="cpu",
                         evaluation_dtype="float32")
    assert resolved_evaluation_dtype({"dtype":"bfloat16"},args)=="float32"
    bf16_args=SimpleNamespace(command="eval",split="dev",arm="swpl_corr",device="cpu",
                              evaluation_dtype="bfloat16",max_job_seconds=3600)
    assert resolved_evaluation_dtype({"dtype":"bfloat16"},bf16_args)=="bfloat16"
    assert resolved_evaluation_job_seconds({"dtype":"bfloat16","max_job_seconds":2700},
                                            bf16_args)==3600
    bf16_model=nn.Linear(7,5).to(dtype=torch.bfloat16)
    bf16_before=model_hash(bf16_model)
    train_identity,bf16_eval_identity=prepare_evaluation_precision(
        bf16_model,"bfloat16","bfloat16")
    assert train_identity==bf16_before==bf16_eval_identity
    assert all(value.dtype==torch.bfloat16 for value in bf16_model.parameters())
    assert resolved_evaluation_job_seconds({"dtype":"bfloat16","max_job_seconds":2700},
                                            SimpleNamespace(**vars(args),max_job_seconds=3600))==3600
    with pytest.raises(ValueError,match="CPU FP32 sensitivity"):
        resolved_evaluation_dtype({"dtype":"bfloat16"},SimpleNamespace(
            command="eval",split="test",arm="swpl_corr",device="cpu",evaluation_dtype="float32"))
    with pytest.raises(ValueError,match="extended job limit"):
        resolved_evaluation_job_seconds({"dtype":"bfloat16","max_job_seconds":2700},
            SimpleNamespace(command="eval",split="dev",arm="swpl_corr",device="cpu",
                            evaluation_dtype=None,max_job_seconds=3600))


def test_json_artifact_replace_is_atomic_and_keeps_previous_on_replace_failure(tmp_path,monkeypatch):
    path=tmp_path/"artifact.json"
    write_json(path,{"generation":1})
    import src.data as data
    def fail_replace(source,destination):
        raise OSError("simulated interruption before atomic replace")
    monkeypatch.setattr(data.os,"replace",fail_replace)
    with pytest.raises(OSError,match="simulated interruption"):
        write_json(path,{"generation":2})
    assert read_json(path)=={"generation":1}
    assert not path.with_name(path.name+".tmp").exists()


def test_knots_expected():
    logits = torch.tensor([[1., -1., 3., 0., -2., .5, .7, 2., 0., 1.]], dtype=torch.float64)
    q = knots_from_logits(logits, .05)
    assert torch.all(q.diff() >= 0) and q.min() >= -.05 and q.max() <= .05
    u = (torch.arange(8192, dtype=q.dtype) + .5) / 8192
    actual = quantile(q.expand(u.numel(), -1), u).mean()
    assert torch.allclose(actual, expected(q).squeeze(), atol=1e-12)
    assert torch.equal(quantile(q, torch.zeros(1, dtype=q.dtype)), q[:,0])
    assert torch.equal(quantile(q, torch.ones(1, dtype=q.dtype)), q[:,-1])


def test_quantile_grad():
    v = torch.randn(2,10,dtype=torch.float64,requires_grad=True)
    u = torch.tensor([.31,.67], dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda z: quantile(knots_from_logits(z,.1), u), (v,))


def test_copula_marginal_and_dependence():
    rng = torch.Generator().manual_seed(13)
    e, g = torch.randn(100000,2,generator=rng), torch.randn(100000,1,generator=rng)
    # each coordinate has variance 1; shared g gives sign-dependent correlation
    u = copula_uniform(e, torch.tensor([[4.],[-4.]]), g[:,None,:])
    assert torch.max((u.mean(0)-.5).abs()) < .005
    assert torch.max((u.var(0)-1/12).abs()) < .005
    assert torch.corrcoef(u.T)[0,1] < -.8


def test_chunk_and_gradient():
    torch.manual_seed(3)
    c = Controller(4,7,5,d=4,chunk=5)
    w = torch.randn(4,7)
    h = torch.randn(5)
    a = c.delta(w,h,.03,torch.Generator().manual_seed(9))
    c.chunk=28
    b = c.delta(w,h,.03,torch.Generator().manual_seed(9))
    assert torch.allclose(a,b,atol=1e-7)
    a.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in c.parameters())
    assert sum(p.grad.abs().sum() for p in c.parameters()) > 0


def test_chunk_recompute_variants_have_matching_artificial_model_updates():
    from src.profiling import controller_difference, COMPUTE_VARIANTS
    torch.manual_seed(77)
    base=torch.randn(12,16)
    condition=torch.randn(8)
    target=torch.randn(12,16)
    reference=None
    results={}
    for chunk,recompute in COMPUTE_VARIANTS:
        controller=Controller(12,16,8,d=4,chunk=chunk)
        if reference is None:
            reference={key:value.detach().clone() for key,value in controller.state_dict().items()}
        else:
            controller.load_state_dict(reference)
        optimizer=torch.optim.AdamW(controller.parameters(),lr=1e-4,weight_decay=0)
        effective=controller.effective(base,condition,.05,torch.Generator().manual_seed(99),
                                        recompute=recompute)
        loss=(effective-target).square().mean()
        loss.backward()
        gradients={name:param.grad.detach().clone() for name,param in controller.named_parameters()}
        optimizer.step()
        updated={key:value.detach().clone() for key,value in controller.state_dict().items()}
        results[(chunk,recompute)]={"loss":loss.item(),"gradients":gradients,"updated":updated}
    baseline=results[(65536,True)]
    for key,result in results.items():
        assert result["loss"]==pytest.approx(baseline["loss"],abs=2e-7,rel=2e-6), key
        gradient_diff=controller_difference(baseline["gradients"],result["gradients"])
        update_diff=controller_difference(baseline["updated"],result["updated"])
        assert gradient_diff["max_abs"]<2e-6, (key,gradient_diff)
        assert update_diff["max_abs"]<2e-6, (key,update_diff)


def test_cached_base_flat_matches_recomputed_values_and_invalidates_on_mutation():
    torch.manual_seed(271)
    reference=Controller(4,7,5,d=4,chunk=5)
    cached=Controller(4,7,5,d=4,chunk=5)
    cached.load_state_dict(reference.state_dict())
    base=torch.randn(4,7)
    condition=torch.randn(5)
    reference._base_flat_and_norm=lambda weight:(
        weight.detach().float().flatten(),
        weight.detach().float().flatten().square().mean().sqrt().clamp_min(1e-12))
    expected=reference.effective(base,condition,.05,torch.Generator().manual_seed(43))
    actual=cached.effective(base,condition,.05,torch.Generator().manual_seed(43))
    assert torch.equal(actual,expected)

    first_flat,first_norm=cached._base_flat_and_norm(base)
    again_flat,again_norm=cached._base_flat_and_norm(base)
    assert again_flat is first_flat and again_norm is first_norm
    old_key=cached._base_flat_cache_key
    with torch.no_grad():
        base.add_(.25)
    updated_flat,updated_norm=cached._base_flat_and_norm(base)
    assert cached._base_flat_cache_key!=old_key
    assert torch.equal(updated_flat,base.detach().float().flatten())
    assert torch.allclose(updated_norm,base.detach().float().square().mean().sqrt())


def test_bounded_cast_reuses_cached_fp32_reference_without_changing_output():
    base=torch.linspace(-.4,.4,28).reshape(4,7).to(torch.bfloat16)
    delta=torch.linspace(-.03,.03,28).reshape(4,7)
    expected=bounded_cast(base,delta,.02)
    actual=bounded_cast(base,delta,.02,reference=base.detach().float())
    assert torch.equal(actual,expected)
    with pytest.raises(ValueError,match="cached cast reference"):
        bounded_cast(base,delta,.02,reference=base.float().reshape(2,14))


def test_update_diagnostics_transfer_loss_and_gradient_as_host_values():
    from src.run import update_diagnostic_values
    losses=[torch.tensor(2.,requires_grad=True),torch.tensor(4.,requires_grad=True)]
    gradient_norm=torch.tensor(3.,requires_grad=True)
    assert update_diagnostic_values(losses,gradient_norm)==(3.,3.)
    assert all(value.grad is None for value in (*losses,gradient_norm))
    with pytest.raises(ValueError,match="no micro losses"):
        update_diagnostic_values([],gradient_norm)


def test_controller_uses_int32_coordinate_indices_without_value_or_gradient_change():
    torch.manual_seed(13)
    c = Controller(4,7,5,d=4,chunk=4)
    base = torch.randn(4,7)
    h = torch.randn(5)
    seen = []
    original = c._parameters_for

    def recording_parameters(prompt, indices, weights, cap):
        seen.append(indices.dtype)
        return original(prompt,indices,weights,cap)

    c._parameters_for = recording_parameters
    delta = c.delta(base,h,.03,torch.Generator().manual_seed(19))
    assert torch.isfinite(delta).all()
    assert seen and set(seen)=={torch.int32}

    flat = base.flatten()
    norm = flat.square().mean().sqrt().clamp_min(1e-12)
    indices64 = torch.arange(flat.numel(),dtype=torch.int64)
    weights64 = flat[indices64]/norm
    q64,b64 = original(c.prompt(h),indices64,weights64,.03)
    loss64 = q64.square().sum()+b64.square().sum()
    gradients64 = torch.autograd.grad(loss64,tuple(c.parameters()))

    indices32 = indices64.to(torch.int32)
    weights32 = flat[indices32.to(torch.long)]/norm
    q32,b32 = original(c.prompt(h),indices32,weights32,.03)
    loss32 = q32.square().sum()+b32.square().sum()
    gradients32 = torch.autograd.grad(loss32,tuple(c.parameters()))
    assert torch.equal(q64,q32) and torch.equal(b64,b32)
    assert all(torch.equal(a,b) for a,b in zip(gradients64,gradients32))


def test_rounding_and_binding():
    base = nn.Linear(7,4,bias=False).bfloat16()
    base.requires_grad_(False)
    old = base.weight.clone()
    wrapper = BoundLinear(base)
    assert "_effective" not in wrapper._parameters and "_effective" not in wrapper._buffers
    assert "_effective" not in wrapper.state_dict()
    x = torch.randn(2,7).bfloat16()
    eff = bounded_cast(base.weight, torch.full_like(base.weight.float(), .001), .001)
    assert (eff.float()-old.float()).abs().max() <= .001
    with wrapper.bind(eff):
        a, b = wrapper(x), wrapper(x)
        assert torch.equal(a,b)
    assert wrapper.bind_count == 1 and torch.equal(base.weight,old)
    assert torch.equal(wrapper(x),base(x))
    with pytest.raises(RuntimeError):
        with wrapper.bind(eff):
            raise RuntimeError("abort")
    assert wrapper._effective is None


def test_generation_keeps_one_effective_weight_across_all_forwards():
    base = nn.Linear(4, 3, bias=False)
    wrapper = BoundLinear(base)

    class TinyAutoregressiveModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = wrapper
            self.bound_ids = []
            self.mask_ids = []

        def forward(self, input_ids, attention_mask=None):
            self.bound_ids.append(id(self.proj._effective))
            self.mask_ids.append(id(attention_mask))
            return self.proj(torch.ones(1, 4))

        def generate(self, input_ids, attention_mask, max_new_tokens, **kwargs):
            for _ in range(max_new_tokens):
                self(input_ids=input_ids, attention_mask=attention_mask)
                input_ids = torch.cat((input_ids, torch.ones_like(input_ids[:, :1])), dim=1)
            return input_ids

    class TinyTokenizer:
        pad_token_id = 0
        eos_token_id = 1

    model = TinyAutoregressiveModel()
    prompt = torch.tensor([[2]], dtype=torch.long)
    prompt_mask=torch.ones_like(prompt)
    effective = base.weight.detach().clone()
    with wrapper.bind(effective):
        output, _, _, calls = generate_timed(
            model,TinyTokenizer(),prompt,torch.device("cpu"),4,detailed=True,
            attention_mask=prompt_mask)
        assert wrapper._effective is effective
    assert output.shape == (1, 5)
    assert calls == 4
    assert model.bound_ids == [id(effective)] * calls
    assert model.mask_ids == [id(prompt_mask)] * calls
    assert wrapper.bind_count == 1 and wrapper._effective is None
    assert not model._forward_pre_hooks and not model._forward_hooks


def test_generate_wall_timed_requests_forward_counts_for_evaluation_flops(monkeypatch):
    import src.run as run
    calls={}
    def fake_generate(model,tokenizer,prompt,device,max_new_tokens,**kwargs):
        calls.update(kwargs)
        return "tokens",0.25,0.75,4
    monkeypatch.setattr(run,"generate_timed",fake_generate)
    result=generate_wall_timed(object(),object(),object(),torch.device("cpu"),32)
    assert result[0]=="tokens"
    assert result[1]==pytest.approx(0,abs=0.1)
    assert result[2:]==(0.25,0.75,4)
    assert calls["detailed"] is True
    assert calls["synchronize_after"] is True


def test_generate_timed_records_cuda_events_and_synchronizes_once(monkeypatch):
    import src.run as run
    class Event:
        sequence=0
        def record(self):
            self.order=Event.sequence
            Event.sequence+=1
        def elapsed_time(self,other):
            return float(other.order-self.order)
    syncs=[]
    monkeypatch.setattr(torch.cuda,"Event",lambda **kwargs:Event())
    monkeypatch.setattr(run,"sync",lambda device:syncs.append(device.type))

    class Model(nn.Module):
        def forward(self,input_ids,attention_mask):
            return input_ids
        def generate(self,input_ids,attention_mask,max_new_tokens,**kwargs):
            for _ in range(max_new_tokens):
                self(input_ids=input_ids,attention_mask=attention_mask)
                input_ids=torch.cat((input_ids,torch.ones_like(input_ids[:,:1])),dim=1)
            return input_ids

    class Tokenizer:
        pad_token_id=0
        eos_token_id=1

    output,prefill,decode,calls=generate_timed(
        Model(),Tokenizer(),torch.tensor([[2]]),torch.device("cuda"),3,detailed=True)
    assert output.shape==(1,4) and calls==3
    assert prefill==pytest.approx(.001)
    assert decode==pytest.approx(.002)
    assert syncs==["cuda"]


def test_generate_timed_default_avoids_forward_hooks_and_cuda_events(monkeypatch):
    import src.run as run
    syncs=[]
    monkeypatch.setattr(run,"sync",lambda device:syncs.append(device.type))
    def unexpected_event(**kwargs):
        raise AssertionError("normal evaluation must not create per-forward CUDA events")
    monkeypatch.setattr(torch.cuda,"Event",unexpected_event)

    class Model(nn.Module):
        def forward(self,input_ids,attention_mask):
            return input_ids
        def generate(self,input_ids,attention_mask,max_new_tokens,**kwargs):
            for _ in range(max_new_tokens):
                self(input_ids=input_ids,attention_mask=attention_mask)
                input_ids=torch.cat((input_ids,torch.ones_like(input_ids[:,:1])),dim=1)
            return input_ids

    class Tokenizer:
        pad_token_id=0
        eos_token_id=1

    model=Model()
    output,prefill,decode,calls=generate_timed(
        model,Tokenizer(),torch.tensor([[2]]),torch.device("cuda"),3,synchronize_after=False)
    assert output.shape==(1,4) and calls is None
    assert prefill is None and decode is None
    assert syncs==[]
    assert not model._forward_pre_hooks and not model._forward_hooks


def test_generation_wall_timer_stops_after_device_synchronization(monkeypatch):
    import src.run as run
    events=[]
    clock=iter((10.0,20.0))
    monkeypatch.setattr(run.time,"perf_counter",lambda:next(clock))
    monkeypatch.setattr(run,"sync",lambda device:events.append("sync"))
    def timed(*args,**kwargs):
        assert kwargs["detailed"] is True
        assert kwargs["synchronize_after"] is True
        events.append("generation_enqueued")
        run.sync(args[3])
        return args[2],.1,.2,3
    monkeypatch.setattr(run,"generate_timed",timed)

    prompt=torch.tensor([[2]])
    _,elapsed,prefill,decode,calls=generate_wall_timed(
        object(),object(),prompt,torch.device("cuda"),1)
    assert events==["generation_enqueued","sync"]
    assert elapsed==10.0
    assert (prefill,decode,calls)==(.1,.2,3)


def test_eval_record_writer_uses_buffered_write_without_per_record_flush():
    class SpyStream:
        def __init__(self):
            self.parts=[]
            self.flush_calls=0
        def write(self,value):
            self.parts.append(value)
        def flush(self):
            self.flush_calls+=1

    stream=SpyStream()
    result={"id":"example-1","draw":0,"answer":"4","success":True}
    write_eval_record(stream,result)
    assert len(stream.parts)==1 and stream.parts[0].endswith("\n")
    assert json.loads(stream.parts[0])==result
    assert stream.flush_calls==0


def test_streamed_evaluation_summary_matches_row_based_summary():
    rows=[]
    task_success_counts={}
    for task,examples in (("gsm8k",((1,0,1),(0,0,1))),
                          ("arc",((1,1,0),))):
        task_success_counts[task]=[0,0]
        for index,outcomes in enumerate(examples):
            for draw,success in enumerate(outcomes):
                rows.append({"task":task,"id":f"{task}-{index}",
                             "draw":draw,"success":success})
            task_success_counts[task][0]+=sum(outcomes)
            task_success_counts[task][1]+=1
    streamed=summarize_evaluation_counts(task_success_counts,len(rows))
    reference=summarize(rows)
    assert streamed["macro_accuracy"]==pytest.approx(reference["macro_accuracy"])
    assert streamed["task_accuracy"]==pytest.approx(reference["task_accuracy"])
    assert streamed["examples"]==reference["examples"]
    assert streamed["draws"]==reference["draws"]


def test_streamed_evaluation_summary_rejects_empty_input():
    with pytest.raises(ValueError,match="empty evaluation"):
        summarize_evaluation_counts({},0)
    with pytest.raises(ValueError,match="invalid per-task"):
        summarize_evaluation_counts({"gsm8k":[-1,1]},1)
    with pytest.raises(ValueError,match="exceeds available"):
        summarize_evaluation_counts({"gsm8k":[2,1]},1)
    with pytest.raises(ValueError,match="invalid draw count"):
        summarize_evaluation_counts({"gsm8k":[0,2]},3)


def test_optional_nll_accounting_is_inert_when_disabled():
    assert update_nll_totals(False,None,0,0.,0,0)==(0.,0,0)
    assert update_nll_totals(True,None,0,0.,0,0)==(0.,0,1)
    assert update_nll_totals(True,2.5,4,1.,2,1)==(11.,6,1)


def test_generation_weight_trace_requires_one_bind_and_same_tensor_for_multiple_forwards():
    weight=torch.randn(3,4)
    assert validate_generation_weight_trace(1,[id(weight)]*3,weight)=={
        "bind_count_delta":1,"forward_calls":3,"unique_effective_weight_objects":1,
        "same_effective_weight_every_forward":True}
    with pytest.raises(RuntimeError,match="one fixed effective weight"):
        validate_generation_weight_trace(2,[id(weight)]*3,weight)
    with pytest.raises(RuntimeError,match="one fixed effective weight"):
        validate_generation_weight_trace(1,[id(weight),None,id(weight)],weight)
    with pytest.raises(RuntimeError,match="one fixed effective weight"):
        validate_generation_weight_trace(1,[id(weight)],weight)


def test_cached_generation_compares_raw_logits_and_reports_near_ties():
    from types import SimpleNamespace

    sequences = torch.tensor([[2, 3, 4]])
    cached = SimpleNamespace(sequences=sequences, logits=(
        torch.tensor([[3., 1., 0.]]), torch.tensor([[0., 2., 1.]])))
    uncached = SimpleNamespace(sequences=sequences.clone(), logits=(
        torch.tensor([[3.1, 1., 0.1]]), torch.tensor([[.1, 1.9, 1.]])))
    report = compare_generation_outputs(cached, uncached)
    assert report["greedy_sequence_equal"] and report["argmax_steps"] == 2
    assert report["logit_max_abs_diff"] == pytest.approx(.1)
    assert report["minimum_top1_margin"] == pytest.approx(.9)

    changed = SimpleNamespace(sequences=sequences.clone(), logits=(
        torch.tensor([[3., 1., 0.]]), torch.tensor([[0., 1., 2.]])))
    with pytest.raises(RuntimeError, match="greedy token differs"):
        compare_generation_outputs(cached, changed)
    missing = SimpleNamespace(sequences=sequences.clone(), logits=None)
    with pytest.raises(RuntimeError, match="logits are missing"):
        compare_generation_outputs(cached, missing)


def test_controller_effective_weight_cannot_observe_reference_field():
    from types import SimpleNamespace

    class TinyTokenizer:
        eos_token_id = 1

        def apply_chat_template(self, messages, **kwargs):
            assert messages[0]["role"] == "user"
            return [2, 3]

        def encode(self, text, **kwargs):
            return [4 if text == "4" else 5]

    class TinyQwen(nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = nn.Embedding(8, 5)
            self.config = SimpleNamespace(hidden_size=5)
            target = nn.Linear(7, 4, bias=False)
            target.requires_grad_(False)
            mlp = SimpleNamespace(down_proj=target)
            self.model = SimpleNamespace(layers=[SimpleNamespace(mlp=mlp)])

        def get_input_embeddings(self):
            return self.embeddings

    tok = TinyTokenizer()
    first = make_row("gsm8k", "train", 0, {"question": "2+2?", "answer": "work\n#### 4"})
    changed_answer = make_row("gsm8k", "train", 0,
                              {"question": "2+2?", "answer": "different work\n#### 9"})
    prompt_a, _, labels_a = ids_for(tok, first, torch.device("cpu"), training=True)
    prompt_b, _, labels_b = ids_for(tok, changed_answer, torch.device("cpu"), training=True)
    assert torch.equal(prompt_a, prompt_b)
    assert not torch.equal(labels_a, labels_b)

    cfg = {"layer": 0, "shape": [4, 7], "alpha": .1, "copula_dim": 1,
           "chunk": 4, "recompute": True, "initial_support_fraction": .25}
    harness = Harness(cfg, TinyQwen(), tok, torch.device("cpu"), "swpl_corr")
    weight_a = harness.effective(prompt_a, torch.Generator().manual_seed(31415))
    weight_b = harness.effective(prompt_b, torch.Generator().manual_seed(31415))
    cached_condition=prompt_condition(harness.model,prompt_a)
    weight_cached=harness.effective(prompt_b,torch.Generator().manual_seed(31415),
                                    condition=cached_condition)
    assert torch.equal(weight_a, weight_b)
    assert torch.equal(weight_a, weight_cached)
    with pytest.raises(ValueError,match="prompt condition shape, dtype, or device mismatch"):
        harness.effective(prompt_a,torch.Generator().manual_seed(31415),
                          condition=torch.zeros(5,dtype=torch.float64))
    assert harness.wrapper.bind_count == 0


def test_training_tensor_staging_preserves_cached_example():
    prompt=torch.tensor([[2,3]])
    full=torch.tensor([[2,3,4,1]])
    labels=torch.tensor([[-100,-100,4,1]])
    moved=move_training_tensors(prompt,full,labels,torch.device("cpu"))
    assert all(torch.equal(source,staged) for source,staged in zip(
        (prompt,full,labels),moved))


@pytest.mark.parametrize("finite_loss,gradient_norm,message",[
    (True,1.0,None),(False,1.0,"nonfinite loss"),
    (True,float("inf"),"nonfinite gradient norm"),
    (False,float("nan"),"nonfinite loss")])
def test_update_finiteness_combines_loss_and_gradient_status(finite_loss,gradient_norm,message):
    loss_ok=torch.tensor(finite_loss)
    norm=torch.tensor(gradient_norm)
    if message is None:
        assert require_finite_update(loss_ok,norm) is None
    else:
        with pytest.raises(RuntimeError,match=message):
            require_finite_update(loss_ok,norm)


def test_packed_training_examples_preserve_values_order_and_share_three_buffers():
    examples=[(torch.tensor([[1,2]]),torch.tensor([[1,2,3]]),torch.tensor([[-100,2,3]])),
              (torch.tensor([[4]]),torch.tensor([[4,5,6,7]]),torch.tensor([[-100,5,6,7]]))]
    packed,size,buffers=pack_training_examples(examples,torch.device("cpu"))
    assert len(packed)==2 and buffers==3
    assert size==sum(t.numel()*t.element_size() for example in examples for t in example)
    for source,staged in zip(examples,packed):
        assert all(torch.equal(a,b) for a,b in zip(source,staged))
    for column in range(3):
        assert packed[0][column].untyped_storage().data_ptr()==packed[1][column].untyped_storage().data_ptr()
    assert pack_training_examples([],torch.device("cpu"))==([],0,0)


def test_packed_training_inputs_preserve_loss_and_gradients_for_variable_lengths():
    examples=[(torch.tensor([[1,2]]),torch.tensor([[1,2,3]]),torch.tensor([[-100,-100,3]])),
              (torch.tensor([[4]]),torch.tensor([[4,5,6,7]]),torch.tensor([[-100,5,6,7]]))]
    packed,_,_=pack_training_examples(examples,torch.device("cpu"))
    torch.manual_seed(213)
    class TinyMaskedLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding=nn.Embedding(12,5)
            self.projection=nn.Linear(5,12)
        def forward(self,input_ids):
            return self.projection(self.embedding(input_ids))
    reference=TinyMaskedLM()
    candidate=TinyMaskedLM()
    candidate.load_state_dict(reference.state_dict())

    def objective(model,rows):
        losses=[]
        for _,full,labels in rows:
            logits=model(full)
            losses.append(torch.nn.functional.cross_entropy(
                logits[:,:-1].reshape(-1,12),labels[:,1:].reshape(-1),ignore_index=-100))
        return torch.stack(losses).mean()

    reference_loss=objective(reference,examples)
    candidate_loss=objective(candidate,packed)
    reference_loss.backward()
    candidate_loss.backward()
    assert torch.equal(reference_loss,candidate_loss)
    for expected,actual in zip(reference.parameters(),candidate.parameters()):
        assert torch.equal(expected.grad,actual.grad)


def test_batched_prompt_condition_cache_matches_single_prompt_and_preserves_order():
    class CountingEmbedding(nn.Embedding):
        def __init__(self):
            super().__init__(16,5)
            self.calls=0
        def forward(self,ids):
            self.calls+=1
            return super().forward(ids)
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding=CountingEmbedding()
        def get_input_embeddings(self):
            return self.embedding

    model=Model()
    prompts=[torch.tensor([[1,2,3]]),torch.tensor([[4]]),torch.tensor([[5,6]])]
    batched=prompt_conditions(model,prompts,torch.device("cpu"),batch_size=2)
    reference=[prompt_condition(model,prompt) for prompt in prompts]
    assert len(batched)==len(prompts)
    assert model.embedding.calls==2+len(prompts)
    for actual,expected in zip(batched,reference):
        assert actual.dtype==torch.float32 and actual.device.type=="cpu"
        assert torch.allclose(actual,expected,atol=1e-6,rtol=1e-6)
    with pytest.raises(ValueError,match="nonzero_length"):
        prompt_conditions(model,[torch.empty((1,0),dtype=torch.long)],torch.device("cpu"))


@pytest.mark.parametrize("embedding_dtype",[torch.float32,torch.bfloat16])
def test_batched_prompt_condition_cache_matches_mixed_lengths_in_embedding_precision(embedding_dtype):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding=nn.Embedding(32,7).to(dtype=embedding_dtype)
        def get_input_embeddings(self):
            return self.embedding

    torch.manual_seed(77)
    model=Model()
    prompts=[torch.tensor([[0,2,3,4]]),torch.tensor([[5]]),
             torch.tensor([[6,7,8]]),torch.tensor([[9,10]])]
    batched=prompt_conditions(model,prompts,torch.device("cpu"),batch_size=3)
    for actual,prompt in zip(batched,prompts):
        expected=prompt_condition(model,prompt)
        assert torch.equal(actual,expected)


def test_resource_metrics_preserve_training_timing_components(tmp_path):
    components={"setup_seconds_before_training_loop":3.0,
                "optimizer_update_seconds_total":1.5,
                "optimizer_update_checkpoint_seconds_samples":[1.1,1.3],
                "update_checkpoint_io_seconds_total":.25,
                "update_checkpoint_bytes_total":8192,
                "update_checkpoint_bytes_max":4096,
                "update_checkpoint_hash_read_bytes_avoided_total":8192,
                "optimizer_updates":2}
    resource_end(torch.device("cpu"),time.perf_counter(),tmp_path,components)
    metrics=read_json(tmp_path/"resource_metrics.json")
    assert metrics["timing_components"]==components
    assert metrics["peak_cuda_allocated_bytes"] is None


def test_resource_metrics_include_peak_process_rss(tmp_path,monkeypatch):
    memory={"source":"/proc/self/status","rss_bytes":4096,"peak_rss_bytes":8192}
    monkeypatch.setattr(run_module,"process_memory",lambda:memory)
    run_module.resource_end(torch.device("cpu"),time.perf_counter(),tmp_path)
    metrics=read_json(tmp_path/"resource_metrics.json")
    assert metrics["process_memory"]==memory
    assert metrics["peak_cuda_allocated_bytes"] is None


def test_host_memory_includes_process_rss_snapshot():
    snapshot=run_module.host_memory()
    assert "process" in snapshot
    assert set(snapshot["process"])=={"source","rss_bytes","peak_rss_bytes"}
    for key in ("rss_bytes","peak_rss_bytes"):
        value=snapshot["process"][key]
        assert value is None or (type(value) is int and value>=0)


def test_resource_metrics_reject_missing_or_invalid_per_update_samples(tmp_path):
    start=time.perf_counter()
    with pytest.raises(ValueError,match="timing samples are incomplete or invalid"):
        resource_end(torch.device("cpu"),start,tmp_path,
                     {"optimizer_updates":1,"optimizer_update_checkpoint_seconds_samples":[]})
    with pytest.raises(ValueError,match="timing samples are incomplete or invalid"):
        resource_end(torch.device("cpu"),start,tmp_path,
                     {"optimizer_updates":1,"optimizer_update_checkpoint_seconds_samples":[float("nan")]})


def test_prompt_reference_separation_and_score():
    x = make_row("gsm8k","train",0,{"question":"2+2?","answer":"reason\n#### 4"})
    y = make_row("gsm8k","train",0,{"question":"2+2?","answer":"reason\n#### 9"})
    assert x["prompt"] == y["prompt"] and x["prompt_hash"] == y["prompt_hash"]
    assert x["reference"] != y["reference"]
    assert score("gsm8k","4.00","4") and score("gsm8k","1,000","1000")
    assert score("gsm8k","Answer: 4","4") and score("gsm8k","#### 4","4")
    assert not score("gsm8k","4\n4","4")
    assert numeric("NaN") is None and numeric("1,00") is None
    assert score("arc"," A ","A",["A","B"])
    assert score("arc","D. cloudy and rainy","D",["A","B","C","D"])
    assert not score("arc","D. cloudy and rainy","A",["A","B","C","D"])
    assert not score("arc","A answer text","A",["A","B"])
    validate_split([x])
    with pytest.raises(ValueError):
        validate_split([x,x])


def test_prepared_scorer_matches_reference_scorer_for_repeated_draws():
    for task,reference,labels,answers in (
        ("gsm8k","1,000",[],["1000","1,000.00","Answer: 1000","#### 1,000","1,000\n1,000"]),
        ("arc","B",["A","B","C"],[" B ","b","C","B. explanation"]),
    ):
        prepared=prepare_scorer(task,reference,labels)
        assert [prepared(answer) for answer in answers]==[
            score(task,answer,reference,labels) for answer in answers]
    with pytest.raises(ValueError,match="unknown"):
        prepare_scorer("unknown","x")


def test_eval_request_timing_summary_reports_tail_and_rejects_invalid_samples():
    report=summarize_eval_request_times([1.0,2.0,3.0,4.0])
    assert report["count"]==4
    assert report["mean_seconds"]==2.5
    assert report["median_seconds"]==2.5
    assert report["p95_seconds"]==pytest.approx(np.quantile([1,2,3,4],.95))
    assert report["max_seconds"]==4
    with pytest.raises(ValueError,match="nonempty finite nonnegative"):
        summarize_eval_request_times([])
    with pytest.raises(ValueError,match="nonempty finite nonnegative"):
        summarize_eval_request_times([1,float("nan")])


def test_bootstrap_contract():
    a,b = {},{}
    for s in range(3):
        a[s]=[{"task":"t","id":str(i),"draw":r,"success":True} for i in range(3) for r in range(2)]
        b[s]=[{"task":"t","id":str(i),"draw":r,"success":False} for i in range(3) for r in range(2)]
    result=paired_bootstrap(a,b,repeats=100)
    assert result["effect"] == 1 and result["ci"] == [1,1]
    assert result["interval_method"] == "crossed variance-components Satterthwaite-t"
    components=result["variance_components_by_task"]["t"]
    assert components["status"] == "ESTIMATED"
    assert components["grand_mean_variance_components"]["mc"] == 0
    assert decision(result) == "PASS"
    assert decision(result,required_seeds=4) == "UNCERTAIN"
    with pytest.raises(ValueError,match="required_seeds"):
        decision(result,required_seeds=1)
    array_result = paired_bootstrap_arrays(
        np.ones((3, 1, 3, 2), dtype=np.uint8),
        np.zeros((3, 1, 3, 2), dtype=np.uint8), repeats=100, seed=741)
    assert array_result["effect"] == result["effect"]
    assert array_result["ci"] == result["ci"]


def test_bootstrap_rejects_mismatched_or_ragged_draws():
    a={0:[{"task":"t","id":"x","draw":r,"success":1} for r in range(2)]}
    b={0:[{"task":"t","id":"x","draw":0,"success":0}]}
    with pytest.raises(ValueError,match="different examples or draw counts"):
        paired_bootstrap(a,b,repeats=100)
    b[0].append({"task":"t","id":"x","draw":2,"success":0})
    with pytest.raises(ValueError,match="contiguous range"):
        paired_bootstrap(a,b,repeats=100)


def test_deterministic_baseline_is_paired_across_stochastic_target_draws():
    baseline=[{"task":"t","id":"x","draw":0,"success":False}]
    target=[{"task":"t","id":"x","draw":0,"success":True},
            {"task":"t","id":"x","draw":1,"success":False}]
    expanded=repeat_deterministic_rows(baseline,target)
    assert [row["draw"] for row in expanded]==[0,1]
    assert [row["success"] for row in expanded]==[False,False]
    report=paired_bootstrap({101:target},{101:expanded},repeats=100)
    assert report["effect"]==pytest.approx(.5)
    assert report["variance_components_by_task"]["t"]["status"]=="UNCERTAIN"
    with pytest.raises(ValueError,match="examples differ"):
        repeat_deterministic_rows(baseline,[{"task":"t","id":"y","draw":0,"success":1}])


def test_bootstrap_preserves_original_seed_labels():
    a={101:[{"task":"t","id":"x","draw":0,"success":1}],
       205:[{"task":"t","id":"x","draw":0,"success":0}]}
    b={101:[{"task":"t","id":"x","draw":0,"success":0}],
       205:[{"task":"t","id":"x","draw":0,"success":0}]}
    result=paired_bootstrap(a,b,repeats=100)
    assert set(result["seed_effects"]) == {"101", "205"}
    assert result["variance_components_by_task"]["t"]["status"] == "UNCERTAIN"


def test_crossed_variance_components_recover_seed_and_input_effects():
    rng=np.random.default_rng(71)
    seeds, examples, draws = 30, 40, 30
    seed_effect=rng.uniform(-.04,.04,size=seeds)
    input_effect=rng.uniform(-.06,.06,size=examples)
    target, baseline = {}, {}
    for s in range(seeds):
        target[s], baseline[s] = [], []
        for i in range(examples):
            yt=rng.binomial(1,.5+.05+seed_effect[s]+input_effect[i],size=draws)
            yb=rng.binomial(1,.5,size=draws)
            for d in range(draws):
                common={"task":"t","id":str(i),"draw":d}
                target[s].append({**common,"success":int(yt[d])})
                baseline[s].append({**common,"success":int(yb[d])})
    report=paired_bootstrap(target,baseline,repeats=100)
    vc=report["variance_components_by_task"]["t"]
    assert vc["status"] == "ESTIMATED"
    assert vc["nonnegative_variance_components"]["seed_variance"] > 0
    assert vc["nonnegative_variance_components"]["example_variance"] > 0
    assert vc["nonnegative_variance_components"]["mc_cell_mean_variance"] > 0


def test_calibration_dgp_contract():
    treated, control = simulate_pair(80, [80, 80], 100, .05, np.random.default_rng(5),
                                     effect_heterogeneity=True)
    assert [a.shape for a in treated] == [a.shape for a in control] == [(80, 80, 100), (80, 80, 100)]
    report = paired_bootstrap_arrays(treated, control, repeats=100)
    for task in report["variance_components_by_task"].values():
        components=task["nonnegative_variance_components"]
        assert abs(components["seed_variance"] - .04**2/3) < .6*(.04**2/3)
        assert abs(components["example_variance"] - .06**2/3) < .6*(.06**2/3)
        assert abs(components["mc_cell_mean_variance"] - (.5-.04**2/3-.06**2/3-.05**2)/100) < .15*.005
    # Examples are the same across seeds; their main effect is not noise in
    # the across-seed variance, though it remains a grand-mean variance term.
    expected_seed_noise = sum(
        (task["nonnegative_variance_components"]["seed_example_variance"]
         + task["nonnegative_variance_components"]["mc_cell_mean_variance"])
        / (len(treated) ** 2 * task["examples"])
        for task in report["variance_components_by_task"].values()
    )
    combined = report["combined_variance_components"]
    assert combined["seed_sampling_noise_removed"] == pytest.approx(expected_seed_noise)
    assert combined["grand_mean_variance_components"]["example"] > 0


def test_calibrator_can_select_single_null_scenario():
    result=run_calibration(seeds=3,examples=[4,3],draws=3,simulation_reps=1,
                           bootstrap_reps=100,effect_heterogeneity=True,
                           effects=(0,),confidences=(.95,),mc_modes=(False,))
    assert result["design"]["examples_per_task_seed"] == [4,3]
    assert len(result["scenarios"]) == 1
    assert result["scenarios"][0]["family_size"] == 1
    assert 0 <= result["scenarios"][0]["familywise_null_exclusion_rate"] <= 1


def test_calibrator_estimates_two_comparison_family_false_exclusion():
    result=run_calibration(seeds=3,examples=[4,3],draws=3,simulation_reps=2,
                           bootstrap_reps=100,effect_heterogeneity=True,
                           effects=(0,),confidences=(.95,),mc_modes=(False,),family_size=2)
    scenario=result["scenarios"][0]
    assert scenario["family_size"] == 2
    assert scenario["familywise_null_exclusion_rate"] >= scenario["ci_excludes_zero_rate"]
    assert scenario["familywise_null_exclusion_rate"] >= scenario["all_null_comparisons_exclude_zero_rate"]
    assert scenario["familywise_null_exclusion_mc_wilson95"] is not None


def test_calibrator_shared_target_family_reuses_proposal_outcomes():
    pairs=simulate_shared_target_null_family(
        4,[12,10],3,np.random.default_rng(918),effect_heterogeneity=True,
        task_effect_offset=.08)
    assert len(pairs)==2
    assert pairs[0][0] is pairs[1][0]
    assert pairs[0][1] is not pairs[1][1]
    result=run_calibration(seeds=4,examples=[12,10],draws=3,simulation_reps=20,
        bootstrap_reps=100,simulation_seed=919,effect_heterogeneity=True,
        task_effect_offset=.08,effects=(0,),confidences=(.975,),mc_modes=(False,),
        family_size=2,family_dependence="shared_target")
    scenario=result["scenarios"][0]
    assert scenario["family_dependence"]=="shared_target"
    assert 0<=scenario["shared_target_familywise_null_exclusion_rate"]<=1
    assert scenario["shared_target_familywise_null_exclusion_mc_wilson95"] is not None


def test_shared_target_calibration_requires_two_comparison_family():
    with pytest.raises(ValueError,match="simulation sizes"):
        run_calibration(seeds=2,examples=[3,3],draws=2,simulation_reps=2,
            bootstrap_reps=100,effects=(0,),confidences=(.975,),mc_modes=(False,),
            family_size=3,family_dependence="shared_target")


def test_calibrator_fwer_counts_any_null_rejection_not_only_joint_rejection(monkeypatch):
    import src.calibrate as calibrate_module

    reports = iter((
        {"ci": [.1, .2], "bootstrap_ci": [.1, .2], "effect": .15,
         "variance_components_by_task": {}},
        {"ci": [-.1, .2], "bootstrap_ci": [-.1, .2], "effect": .05,
         "variance_components_by_task": {}},
    ))
    monkeypatch.setattr(calibrate_module, "paired_bootstrap_arrays", lambda *a, **k: next(reports))
    result = calibrate_module.calibrate(seeds=3, examples=[4, 3], draws=3,
                                        simulation_reps=1, bootstrap_reps=100,
                                        effects=(0,), confidences=(.95,), mc_modes=(False,),
                                        family_size=2)
    scenario = result["scenarios"][0]
    assert scenario["familywise_null_exclusion_rate"] == 1.0
    assert scenario["all_null_comparisons_exclude_zero_rate"] == 0.0


def test_calibration_dgp_supports_opposite_task_effects():
    treated, control = simulate_pair(40, [250, 250], 64, .05, np.random.default_rng(101),
                                     effect_heterogeneity=True, task_effect_offset=.08)
    observed = [float((a.mean() - b.mean())) for a, b in zip(treated, control)]
    assert observed[0] == pytest.approx(.13, abs=.012)
    assert observed[1] == pytest.approx(-.03, abs=.012)
    result = run_calibration(seeds=3, examples=[4, 3], draws=3, simulation_reps=1,
                             bootstrap_reps=100, effects=(0,), confidences=(.95,),
                             mc_modes=(False,), task_effect_offset=.08)
    assert result["design"]["task_effect_offset"] == .08
    with pytest.raises(ValueError, match="task effect offset"):
        simulate_pair(2, [2, 2], 2, .05, np.random.default_rng(1), task_effect_offset=.6)


def test_student_t_quantile_reference_values():
    assert abs(_student_t_quantile(.975,19)-2.093024) < 1e-4
    assert abs(_student_t_quantile(.9875,19)-2.43344) < 1e-4


def test_unequal_task_array_and_row_bootstrap_match():
    treated, control = simulate_pair(3, [5, 4], 4, .05, np.random.default_rng(13))
    row_t, row_c = {}, {}
    for seed in range(3):
        row_t[seed], row_c[seed] = [], []
        for task, name in enumerate(("a", "b")):
            for example in range(treated[task].shape[1]):
                for draw in range(treated[task].shape[2]):
                    common = {"task": name, "id": str(example), "draw": draw}
                    row_t[seed].append({**common, "success": int(treated[task][seed, example, draw])})
                    row_c[seed].append({**common, "success": int(control[task][seed, example, draw])})
    arr = paired_bootstrap_arrays(treated, control, repeats=200, seed=29)
    rows = paired_bootstrap(row_t, row_c, repeats=200, seed=29)
    assert arr["effect"] == rows["effect"]
    assert arr["ci"] == rows["ci"]
    assert _wilson(100, 100)[0] < 1 and _wilson(100, 100)[1] == 1
