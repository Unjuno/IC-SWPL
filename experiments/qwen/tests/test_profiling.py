import ast
import inspect
import json
import textwrap

import pytest
import torch

from src.profiling import (ATTENTION_BACKENDS, COMPUTE_VARIANTS, PROFILE_SAMPLING_METHOD, PROFILE_SELECTION_RULE, PROFILE_VARIANTS, controller_difference, controller_sha,
                           profile_config_record, profile_order, sample_length_stratified_indices,
                           profile_selection_evidence, same_profile_hardware, summarize_profile_variants, validate_f1_artifacts,
                           validate_profile_decision)
from src.data import digest
from src.run import make_adamw
import src.run as run_module


def test_profile_variants_cover_compute_and_adamw_backend_candidates():
    assert COMPUTE_VARIANTS == (
        (65536, True), (32768, True), (131072, True), (65536, False)
    )
    assert ATTENTION_BACKENDS == ("sdpa", "eager")
    assert PROFILE_VARIANTS == tuple((chunk, recompute, backend, attention)
        for chunk, recompute in COMPUTE_VARIANTS for backend in ("default", "fused")
        for attention in ATTENTION_BACKENDS)


def test_committed_r7_t4_minimum_profile_and_decision_are_bound_and_valid():
    from pathlib import Path

    qwen_root = Path(__file__).resolve().parents[1]
    result_dir = qwen_root / "results" / "minimum_t4_emulated_r7"
    profile = json.loads((result_dir / "profile_results.json").read_text(encoding="utf-8"))
    decision = json.loads((qwen_root / "configs" /
                          "optimization_decision.minimum.t4-emulated.json").read_text(encoding="utf-8"))
    assert validate_profile_decision(profile, decision) == decision
    assert profile["status"] == "complete_with_failures"
    assert sum(item["successful_updates"] == 2 for item in profile["summary"]) == 12
    assert sum(not item["successful_updates"] for item in profile["summary"]) == 4
    assert profile["profile_inputs"]["official_test_read"] is False
    assert profile["profile_inputs"]["task_scores_computed"] is False
    assert decision["selected_chunk"] == 65536
    assert decision["selected_recompute"] is True


def test_cuda_profile_preparation_timer_is_assigned_before_first_read():
    # The profile command is CUDA-only, so protect this basic control-flow
    # invariant on CPU without loading Qwen or requiring a GPU.
    source=textwrap.dedent(inspect.getsource(run_module.profile_training))
    tree=ast.parse(source)
    stores=[node.lineno for node in ast.walk(tree)
            if isinstance(node,ast.Name) and node.id=="input_preparation_seconds"
            and isinstance(node.ctx,ast.Store)]
    loads=[node.lineno for node in ast.walk(tree)
           if isinstance(node,ast.Name) and node.id=="input_preparation_seconds"
           and isinstance(node.ctx,ast.Load)]
    assert stores and loads
    assert min(stores)<min(loads)


def test_cuda_profile_synchronizes_optimizer_before_timing_candidate():
    # CUDA optimizer.step() is asynchronous. The measured update must include
    # completion of its optimizer kernels, as the production trainer does.
    source=textwrap.dedent(inspect.getsource(run_module.profile_training))
    measurement=source.rsplit("started=time.perf_counter()",1)[1].split(
        'result={"chunk"',1)[0]
    assert measurement.index("optimizer.step()") < measurement.index("sync(device)")
    assert measurement.index("sync(device)") < measurement.index(
        "elapsed=time.perf_counter()-started")


def test_profile_schema_rejects_artifacts_with_the_old_mask_buffer_layout():
    with pytest.raises(ValueError,match="unsupported profile result schema"):
        validate_profile_decision({"schema":5},{})


def test_adamw_backend_factory_is_explicit_and_never_silently_falls_back():
    parameter=torch.nn.Parameter(torch.ones(2))
    default=make_adamw([parameter],lr=1e-3,weight_decay=0,backend="default")
    fused=make_adamw([parameter],lr=1e-3,weight_decay=0,backend="fused")
    assert default.defaults.get("fused") is not True
    assert fused.defaults["fused"] is True
    with pytest.raises(ValueError,match="unsupported AdamW backend"):
        make_adamw([parameter],lr=1e-3,weight_decay=0,backend="unknown")


def test_profile_order_centers_reference_and_reverses_candidates():
    first=profile_order(0)
    second=profile_order(1)
    reference=(65536,True,"default","sdpa")
    assert len(first)==len(second)==len(PROFILE_VARIANTS)
    assert first.index(reference)==7 and second.index(reference)==8
    assert first[:7]==list(reversed(second[9:]))
    assert first[8:]==list(reversed(second[:8]))
    assert sorted(first)==sorted(second)==sorted(PROFILE_VARIANTS)
    with pytest.raises(ValueError,match="repeat"):
        profile_order(2)


def test_profile_sample_stratifies_sequence_lengths_deterministically_without_replacement():
    lengths=list(range(1,33))
    first=sample_length_stratified_indices(lengths,4,101)
    second=sample_length_stratified_indices(lengths,4,101)
    selected_strata=sorted(index*4//len(lengths) for index in first)
    assert first==second
    assert len(set(first))==4
    assert selected_strata==[0,1,2,3]


@pytest.mark.parametrize("lengths,count,seed",[
    ([],1,101),([1],0,101),([1],2,101),([1,0],1,101),([1],1,True)])
def test_profile_sample_rejects_invalid_strata_inputs(lengths,count,seed):
    with pytest.raises(ValueError):
        sample_length_stratified_indices(lengths,count,seed)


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
              "optimizer_backend":"default","attention_backend":"sdpa",
              "initial_support_fraction": 0.25}
    environment = {"python": "3.12.3", "torch": "2.6.0+cu124", "cuda": "12.4",
                   "gpu": "RTX 4060", "vram_bytes": 8585216000,
                   "gpu_compute_capability": [8, 9],
                   "cuda_arch_list": ["sm_89"],
                   "nvidia_smi": "RTX 4060, 621.01, 1000 MHz, 8000 MHz, 8192 MiB"}
    summary = {"zero_exact": True, "cache_greedy_equal": True,
               "input_conditioning_changes": True,
               "input_condition_max_abs_diff": 0.125,
               "marginal_knots_max_abs_diff": 0.0001,
               "rounded_marginal_difference": {"changed_fraction": 0.01,
                    "max_abs_effective_weight_difference": 1/128},
               "generation_weight_fixed": True, "base_sha": "b" * 64,
               "controller_gradient_finite": True, "base_frozen": True,
               "generation_weight_trace": {mode:{"bind_count_delta":1,"forward_calls":3,
                   "unique_effective_weight_objects":1,"same_effective_weight_every_forward":True}
                   for mode in ("cached","uncached")},
               "cache_logits": {"greedy_sequence_equal": True, "argmax_steps": 3},
               "stats": {"changed_fraction": 0.5, "delta_max": 0.04, "cap_abs": 0.05},
               "rounding_audit": {"max_realized_delta": 0.04, "cap_abs": 0.05}}
    artifacts = {"run.json": {"command": "smoke", "config_sha": digest(config),
                              "seed": 101, "git_commit": "commit", "code_tree_sha": "tree"},
                 "config.json": config, "status.json": {"state": "complete"},
                 "environment.json": environment, "summary.json": summary}
    for name, value in artifacts.items():
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")

    recorded_profile_config=profile_config_record(config)
    assert recorded_profile_config["chunk"]==65536 and recorded_profile_config["recompute"] is True
    result = validate_f1_artifacts(tmp_path, recorded_profile_config, "commit", "tree", 101)
    assert len(result["run_sha256"]) == 64
    assert len(result["summary_sha256"]) == 64
    summary["marginal_knots_max_abs_diff"]=0.0
    (tmp_path/"summary.json").write_text(json.dumps(summary),encoding="utf-8")
    with pytest.raises(ValueError,match="input-dependent controller marginals"):
        validate_f1_artifacts(tmp_path,recorded_profile_config,"commit","tree",101)
    summary["marginal_knots_max_abs_diff"]=0.0001
    summary["rounded_marginal_difference"]["changed_fraction"]=0.0
    (tmp_path/"summary.json").write_text(json.dumps(summary),encoding="utf-8")
    with pytest.raises(ValueError,match="rounded effective-weight marginals"):
        validate_f1_artifacts(tmp_path,recorded_profile_config,"commit","tree",101)
    summary["rounded_marginal_difference"]["changed_fraction"]=0.01
    (tmp_path/"summary.json").write_text(json.dumps(summary),encoding="utf-8")
    summary["generation_weight_fixed"]=False
    (tmp_path/"summary.json").write_text(json.dumps(summary),encoding="utf-8")
    with pytest.raises(ValueError,match="required integration checks"):
        validate_f1_artifacts(tmp_path,recorded_profile_config,"commit","tree",101)
    summary["generation_weight_fixed"]=True
    summary["generation_weight_trace"]["cached"]["forward_calls"]=1
    (tmp_path/"summary.json").write_text(json.dumps(summary),encoding="utf-8")
    with pytest.raises(ValueError,match="cached generation lacks fixed-weight"):
        validate_f1_artifacts(tmp_path,recorded_profile_config,"commit","tree",101)
    summary["generation_weight_trace"]["cached"]["forward_calls"]=3
    (tmp_path/"summary.json").write_text(json.dumps(summary),encoding="utf-8")
    same_profile_hardware(environment, dict(environment, nvidia_smi=
        "RTX 4060, 621.01, 2000 MHz, 8000 MHz, 8192 MiB"))
    with pytest.raises(ValueError,match="packages"):
        same_profile_hardware(environment,dict(environment,packages={"transformers":"changed"}))
    with pytest.raises(ValueError,match="gpu_compute_capability"):
        same_profile_hardware(environment,dict(environment,gpu_compute_capability=[12,0]))
    with pytest.raises(ValueError,match="cuda_arch_list"):
        same_profile_hardware(environment,dict(environment,cuda_arch_list=["sm_120"]))

    with pytest.raises(ValueError, match="code provenance"):
        validate_f1_artifacts(tmp_path, config, "other", "tree", 101)
    with pytest.raises(ValueError, match="F1 smoke attention_backend differs"):
        validate_f1_artifacts(tmp_path,{**recorded_profile_config,"attention_backend":"eager"},"commit","tree",101)
    changed = dict(environment, nvidia_smi="RTX 4060, 622.00, 2000 MHz, 8000 MHz, 8192 MiB")
    with pytest.raises(ValueError, match="driver"):
        same_profile_hardware(environment, changed)


def test_profile_decision_requires_complete_bound_evidence():
    measured=[]
    for chunk,recompute,backend,attention in PROFILE_VARIANTS:
        for repeat in (0,1):
            measured.append({"chunk":chunk,"recompute":recompute,"optimizer_backend":backend,
                "attention_backend":attention,
                "repeat":repeat,"ok":True,
                "phase":"measured_update",
                "initial_controller_sha":f"{chunk:08x}"*8,
                "updated_controller_sha":f"{(chunk+1+repeat):08x}"*8,
                "elapsed_seconds":2.0,"peak_cuda_allocated_bytes":100,
                "peak_cuda_reserved_bytes":120,"gradient_norm":0.1,
                "loss_mean_diagnostic_only":1.0,"train_micro_forwards":4,
                "update_difference_from_reference":{"max_abs":0.0,"rms":0.0,"numel":100},
                **({"repeat_update_difference":{"max_abs":1e-7,"rms":1e-8,"numel":100}}
                   if repeat==1 else {})})
    result={"schema":6,"status":"complete","variants":measured,
            "profile_inputs":{"sampling_method":PROFILE_SAMPLING_METHOD,"total_vram_bytes":8_000_000_000,
                "measured_candidate_order":{
                str(repeat):[list(item) for item in profile_order(repeat)] for repeat in (0,1)},
                "prompt_condition_cache_examples":32,"prompt_condition_cache_bytes":131072,
                "prompt_condition_batch_size":8,"prompt_condition_lookup_batches":4,
                "device_staged_token_examples":32,"device_staged_token_bytes":196608,
                "device_token_buffer_count":3,"device_token_stage_seconds":0.02},
            "provenance":{"git_commit":"a"*40,"code_tree_sha":"b"*64,"training_code_sha":"c"*64,"config_sha":"d"*64,"seed":101},
            "profile_config":{"chunk":65536,"recompute":True,"grad_accum":4,"optimizer_backend":"default","attention_backend":"sdpa"}}
    result["summary"]=summarize_profile_variants(measured)
    decision={"selected_chunk":65536,"selected_recompute":True,"selected_optimizer_backend":"default","selected_attention_backend":"sdpa",
              "rationale":"reference was stable and left sufficient memory headroom",
              "profile_results_sha256":digest(result),"reviewed_commit":"a"*40,
              }
    decision.update(selection_rule=PROFILE_SELECTION_RULE,
        selection_evidence=profile_selection_evidence(result,decision),
        numerical_review={"status":"acceptable","rationale":"finite gradients and matched update differences"})
    assert validate_profile_decision(result,decision)==decision
    incomplete_config={**result,"profile_config":{
        key:value for key,value in result["profile_config"].items() if key!="recompute"}}
    with pytest.raises(ValueError,match="chunk/recompute settings"):
        validate_profile_decision(incomplete_config,decision)
    eager_decision={**decision,"selected_attention_backend":"eager",
        "rationale":"same compute candidate measured with eager attention"}
    eager_decision["selection_evidence"]=profile_selection_evidence(result,eager_decision)
    with pytest.raises(ValueError,match="beat reference repeat spread"):
        validate_profile_decision(result,eager_decision)
    with pytest.raises(ValueError,match="unsupported profile result schema"):
        validate_profile_decision({**result,"schema":1},decision)
    reference=result["summary"][0]
    assert reference["elapsed_seconds"]["samples"]==[2.0,2.0]
    assert reference["elapsed_seconds"]["range_over_median"]==0.0
    assert reference["peak_cuda_reserved_bytes_max"]==120
    assert "selected" not in reference
    tampered={**result,"summary":[dict(item) for item in result["summary"]]}
    tampered["summary"][0]["elapsed_seconds"]={**tampered["summary"][0]["elapsed_seconds"],"median":999.0}
    with pytest.raises(ValueError,match="summary does not match"):
        validate_profile_decision(tampered,decision)
    interrupted={**result,"variants":[dict(item) for item in measured]}
    interrupted["variants"][0]["phase"]="measurement_saved"
    interrupted["summary"]=summarize_profile_variants(interrupted["variants"])
    interrupted_decision={**decision,"profile_results_sha256":digest(interrupted)}
    with pytest.raises(ValueError,match="before controller hashing"):
        validate_profile_decision(interrupted,interrupted_decision)
    missing_order={**result,"profile_inputs":{}}
    missing_order["summary"]=summarize_profile_variants(missing_order["variants"])
    missing_decision={**decision,"profile_results_sha256":digest(missing_order)}
    with pytest.raises(ValueError,match="candidate-order"):
        validate_profile_decision(missing_order,missing_decision)
    missing_sampling={**result,"profile_inputs":{**result["profile_inputs"],"sampling_method":"uniform_v0"}}
    missing_sampling_decision={**decision,"profile_results_sha256":digest(missing_sampling)}
    with pytest.raises(ValueError,match="sampling method"):
        validate_profile_decision(missing_sampling,missing_sampling_decision)
    partial_cache={**result,"profile_inputs":{**result["profile_inputs"],
        "device_staged_token_examples":31}}
    partial_cache_decision={**decision,"profile_results_sha256":digest(partial_cache)}
    with pytest.raises(ValueError,match="not fully staged"):
        validate_profile_decision(partial_cache,partial_cache_decision)
    wrong_batch_count={**result,"profile_inputs":{**result["profile_inputs"],
        "prompt_condition_lookup_batches":3}}
    wrong_batch_decision={**decision,"profile_results_sha256":digest(wrong_batch_count)}
    with pytest.raises(ValueError,match="batch accounting"):
        validate_profile_decision(wrong_batch_count,wrong_batch_decision)
    truncated={**result,"variants":measured[:-1]}
    truncated["summary"]=summarize_profile_variants(truncated["variants"])
    with pytest.raises(ValueError,match="one outcome"):
        validate_profile_decision(truncated,decision)
    with pytest.raises(ValueError,match="bind"):
        validate_profile_decision(result,{**decision,"profile_results_sha256":"0"*64})
    with pytest.raises(ValueError,match="not measured"):
        validate_profile_decision(result,{**decision,"selected_chunk":32768,"selected_recompute":False})
    broken=[dict(x) for x in measured];broken[0]["elapsed_seconds"]=0
    broken_result={**result,"variants":broken}
    broken_result["summary"]=summarize_profile_variants(broken)
    with pytest.raises(ValueError,match="timing or memory"):
        validate_profile_decision(broken_result,decision)


def test_profile_can_exclude_failed_candidate_but_not_select_it():
    measured=[]
    for chunk,recompute,backend,attention in PROFILE_VARIANTS:
        for repeat in (0,1):
            if (chunk,recompute,backend,attention)==(131072,True,"fused","eager"):
                measured.append({"chunk":chunk,"recompute":recompute,"optimizer_backend":backend,
                "attention_backend":attention,
                    "repeat":repeat,
                    "ok":False,"phase":"measured_update","oom":True,
                    "error":"CUDA out of memory"})
                continue
            measured.append({"chunk":chunk,"recompute":recompute,"optimizer_backend":backend,
                "attention_backend":attention,
                "repeat":repeat,
                "ok":True,"phase":"measured_update",
                "initial_controller_sha":f"{chunk:08x}"*8,
                "updated_controller_sha":f"{chunk+1:08x}"*8,
                "elapsed_seconds":2.0,"peak_cuda_allocated_bytes":100,
                "peak_cuda_reserved_bytes":120,"gradient_norm":0.1,
                "loss_mean_diagnostic_only":1.0,"train_micro_forwards":4,
                "update_difference_from_reference":{"max_abs":0.0,"rms":0.0,"numel":100},
                **({"repeat_update_difference":{"max_abs":1e-7,"rms":1e-8,"numel":100}}
                   if repeat==1 else {})})
    result={"schema":6,"status":"complete_with_failures","variants":measured,
        "profile_inputs":{"sampling_method":PROFILE_SAMPLING_METHOD,"total_vram_bytes":8_000_000_000,
            "measured_candidate_order":{
            str(repeat):[list(item) for item in profile_order(repeat)] for repeat in (0,1)},
            "prompt_condition_cache_examples":32,"prompt_condition_cache_bytes":131072,
            "prompt_condition_batch_size":8,"prompt_condition_lookup_batches":4,
            "device_staged_token_examples":32,"device_staged_token_bytes":196608,
            "device_token_buffer_count":3,"device_token_stage_seconds":0.02},
        "provenance":{"git_commit":"a"*40,"code_tree_sha":"b"*64,"training_code_sha":"c"*64,"config_sha":"d"*64,"seed":101},
        "profile_config":{"chunk":65536,"recompute":True,"grad_accum":4,"optimizer_backend":"default","attention_backend":"sdpa"}}
    result["summary"]=summarize_profile_variants(measured)
    decision={"selected_chunk":65536,"selected_recompute":True,"selected_optimizer_backend":"default","selected_attention_backend":"sdpa",
        "rationale":"two successful paired updates; failed OOM candidate excluded",
        "profile_results_sha256":digest(result),"reviewed_commit":"a"*40,"decision_commit":"d"*40}
    decision.update(selection_rule=PROFILE_SELECTION_RULE,
        selection_evidence=profile_selection_evidence(result,decision),
        numerical_review={"status":"acceptable","rationale":"reference retained; failed candidate excluded"})
    assert validate_profile_decision(result,decision)==decision
    with pytest.raises(ValueError,match="two successful"):
        validate_profile_decision(result,{**decision,"selected_chunk":131072,
            "selected_optimizer_backend":"fused","selected_attention_backend":"eager"})


@pytest.mark.parametrize("failed_repeat", (0, 1))
def test_profile_can_retain_single_repeat_failure_for_unselected_candidate(failed_repeat):
    measured=[]
    for chunk,recompute,backend,attention in PROFILE_VARIANTS:
        for repeat in (0,1):
            if (chunk,recompute,backend,attention)==(131072,True,"fused","eager") and repeat==failed_repeat:
                measured.append({"chunk":chunk,"recompute":recompute,"optimizer_backend":backend,
                "attention_backend":attention,
                    "repeat":repeat,
                    "ok":False,"phase":"measured_update","oom":True,"error":"CUDA out of memory"})
                continue
            measured.append({"chunk":chunk,"recompute":recompute,"optimizer_backend":backend,
                "attention_backend":attention,
                "repeat":repeat,
                "ok":True,"phase":"measured_update",
                "initial_controller_sha":f"{chunk:08x}"*8,
                "updated_controller_sha":f"{chunk+repeat+1:08x}"*8,
                "elapsed_seconds":2.0,"peak_cuda_allocated_bytes":100,
                "peak_cuda_reserved_bytes":120,"gradient_norm":0.1,
                "loss_mean_diagnostic_only":1.0,"train_micro_forwards":4,
                "update_difference_from_reference":{"max_abs":0.0,"rms":0.0,"numel":100},
                **({"repeat_update_difference":{"max_abs":1e-7,"rms":1e-8,"numel":100}}
                   if repeat==1 and not ((chunk,recompute,backend,attention)==(131072,True,"fused","eager")
                                         and failed_repeat==0) else {})})
    result={"schema":6,"status":"complete_with_failures","variants":measured,
        "profile_inputs":{"sampling_method":PROFILE_SAMPLING_METHOD,"total_vram_bytes":8_000_000_000,
            "measured_candidate_order":{
            str(repeat):[list(item) for item in profile_order(repeat)] for repeat in (0,1)},
            "prompt_condition_cache_examples":32,"prompt_condition_cache_bytes":131072,
            "prompt_condition_batch_size":8,"prompt_condition_lookup_batches":4,
            "device_staged_token_examples":32,"device_staged_token_bytes":196608,
            "device_token_buffer_count":3,"device_token_stage_seconds":0.02},
        "provenance":{"git_commit":"a"*40,"code_tree_sha":"b"*64,
            "training_code_sha":"c"*64,"config_sha":"d"*64,"seed":101},
        "profile_config":{"chunk":65536,"recompute":True,"grad_accum":4,"optimizer_backend":"default","attention_backend":"sdpa"}}
    result["summary"]=summarize_profile_variants(measured)
    decision={"selected_chunk":65536,"selected_recompute":True,"selected_optimizer_backend":"default","selected_attention_backend":"sdpa",
        "rationale":"reference has two successful paired updates; single-repeat OOM is excluded",
        "profile_results_sha256":digest(result),"reviewed_commit":"a"*40}
    decision.update(selection_rule=PROFILE_SELECTION_RULE,
        selection_evidence=profile_selection_evidence(result,decision),
        numerical_review={"status":"acceptable","rationale":"reference retained; one-repeat failure excluded"})
    assert validate_profile_decision(result,decision)==decision
    with pytest.raises(ValueError,match="two successful"):
        validate_profile_decision(result,{**decision,"selected_chunk":131072,
            "selected_optimizer_backend":"fused","selected_attention_backend":"eager"})
