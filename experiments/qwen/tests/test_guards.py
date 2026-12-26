"""Offline tests: no model/tokenizer/data downloads, no training."""
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace
import pytest
from src.run import read_config, guard, plan_payload
from src.data import digest, manifest_key, make_row, write_json, write_jsonl, digest_bytes, read_json
from src.matrix import commands

CONFIG=Path(__file__).resolve().parents[1]/"configs"
APPROVAL_BUDGET={"approved_command_budget_seconds":9000,"approval_ledger":"runs/approval.json",
                "approval_job":"minimum_train",
                "approval_scope_started_unix_seconds":int(time.time())}


def test_qwen4b_cuda_weight_floor_fails_before_model_download(monkeypatch,tmp_path):
    import sys
    import src.run as run

    fake_cuda=SimpleNamespace(is_available=lambda:True,is_bf16_supported=lambda:True,
                              mem_get_info=lambda device:(8_000_000_000,8_585_216_000))
    fake_torch=SimpleNamespace(device=lambda name:SimpleNamespace(type="cuda"),
        bfloat16="bfloat16",float32="float32",cuda=fake_cuda)
    fake_model_loader=SimpleNamespace(from_pretrained=lambda *args,**kwargs:pytest.fail(
        "model weights must not be fetched when the raw-weight floor cannot fit"))
    fake_transformers=SimpleNamespace(AutoModelForCausalLM=fake_model_loader,
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args,**kwargs:pytest.fail(
            "tokenizer loading is after the model floor check")))
    monkeypatch.setitem(sys.modules,"torch",fake_torch)
    monkeypatch.setitem(sys.modules,"transformers",fake_transformers)
    cfg={"model":{"id":"Qwen/Qwen3-4B","revision":"pinned",
                   "local_checkpoint":None,"local_manifest_sha":None},
         "dtype":"bfloat16","attention_backend":"sdpa",
         "tokenizer":{"id":"Qwen/Qwen3-4B","revision":"pinned"}}

    with pytest.raises(RuntimeError,match="refusing model download/load"):
        run.load_model(cfg,"cuda","frozen",artifact_dir=tmp_path)

    failure=json.loads((tmp_path/"model_load_failure.json").read_text(encoding="utf-8"))
    assert failure["state"]=="failed"
    assert failure["phase"]=="weight_memory_preflight"
    assert failure["weight_memory_floor"]["free_vram_bytes"]==8_000_000_000
    assert failure["weight_memory_floor"]["total_vram_bytes"]==8_585_216_000


def test_qwen4b_cpu_evaluation_floor_uses_requested_precision_before_download(monkeypatch, tmp_path):
    import sys
    import src.run as run

    monkeypatch.setattr(run, "host_memory", lambda: {
        "available_bytes": 12_000_000_000, "total_bytes": 24_000_000_000})
    fake_torch = SimpleNamespace(device=lambda name: SimpleNamespace(type="cpu"),
                                 bfloat16="bfloat16", float32="float32")
    fake_loader = SimpleNamespace(from_pretrained=lambda *args, **kwargs: pytest.fail(
        "weights must not be fetched below the requested FP32 floor"))
    fake_transformers = SimpleNamespace(AutoModelForCausalLM=fake_loader,
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: pytest.fail(
            "tokenizer load follows the model memory check")))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    cfg = {"model": {"id": "Qwen/Qwen3-4B", "revision": "pinned",
                     "local_checkpoint": None, "local_manifest_sha": None},
           "dtype": "bfloat16", "attention_backend": "sdpa",
           "tokenizer": {"id": "Qwen/Qwen3-4B", "revision": "pinned"}}

    with pytest.raises(RuntimeError, match="refusing model download/load"):
        run.load_model(cfg, "cpu", "frozen", allow_cpu_bf16_staging=True,
                       artifact_dir=tmp_path, required_host_dtype="float32")

    failure = json.loads((tmp_path / "model_load_failure.json").read_text(encoding="utf-8"))
    assert failure["phase"] == "weight_memory_preflight"
    assert failure["weight_memory_floor"]["dtype"] == "float32"
    assert failure["weight_memory_floor"]["required_weight_bytes_floor"] == 16_120_000_000
    assert failure["weight_memory_floor"]["available_host_memory_bytes"] == 12_000_000_000


def test_qwen4b_cpu_floor_rejects_insufficient_windows_commit_even_with_free_ram(monkeypatch):
    import src.run as run

    monkeypatch.setattr(run, "host_memory", lambda: {
        "source": "Windows GlobalMemoryStatusEx",
        "available_bytes": 24_000_000_000,
        "total_bytes": 68_000_000_000,
        "available_commit_bytes": 15_000_000_000,
    })

    with pytest.raises(RuntimeError, match="available process commit.*refusing model download/load") as exc:
        run.require_host_weight_memory_floor("Qwen/Qwen3-4B", "float32")

    assert exc.value.memory_floor["required_weight_bytes_floor"] == 16_120_000_000
    assert exc.value.memory_floor["available_host_memory_bytes"] == 24_000_000_000
    assert exc.value.memory_floor["available_commit_bytes"] == 15_000_000_000
    assert exc.value.memory_floor["commit_floor_checked"] is True


def test_qwen4b_cpu_floor_requires_headroom_beyond_raw_fp32_weights(monkeypatch):
    import src.run as run

    monkeypatch.setattr(run, "host_memory", lambda: {
        "source": "Windows GlobalMemoryStatusEx",
        "available_bytes": 24_000_000_000,
        "total_bytes": 68_000_000_000,
        "available_commit_bytes": 16_500_000_000,
    })

    with pytest.raises(RuntimeError, match="including at least .* headroom") as exc:
        run.require_host_weight_memory_floor("Qwen/Qwen3-4B", "float32")

    floor = exc.value.memory_floor
    assert floor["required_weight_bytes_floor"] == 16_120_000_000
    assert floor["memory_headroom_bytes"] == 1_612_000_000
    assert floor["required_host_bytes_with_headroom"] == 17_732_000_000
    assert floor["available_commit_bytes"] < floor["required_host_bytes_with_headroom"]


def test_qwen4b_cpu_floor_records_target_dtype_without_claiming_fit(monkeypatch):
    import sys
    import src.run as run

    monkeypatch.setattr(run, "host_memory", lambda: {
        "available_bytes": 24_000_000_000, "total_bytes": 25_000_000_000,
        "available_commit_bytes": 20_000_000_000})
    fake_torch = SimpleNamespace(device=lambda name: SimpleNamespace(type="cpu"),
                                 bfloat16="bfloat16", float32="float32")
    class FakeModel:
        def __init__(self):
            self.config = SimpleNamespace(use_cache=True)
        def to(self, device): return self
        def requires_grad_(self, value): return self
        def eval(self): return self
        def get_input_embeddings(self): return SimpleNamespace(num_embeddings=10)
    class FakeTokenizer:
        eos_token_id = 1
        def __len__(self): return 10
    model = FakeModel()
    load_calls = []
    def load_model_fixture(*args, **kwargs):
        load_calls.append(kwargs)
        return model
    model_load = SimpleNamespace(from_pretrained=load_model_fixture)
    tokenizer_load = SimpleNamespace(from_pretrained=lambda *args, **kwargs: FakeTokenizer())
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForCausalLM=model_load, AutoTokenizer=tokenizer_load))
    cfg = {"model": {"id": "Qwen/Qwen3-4B", "revision": "pinned",
                     "local_checkpoint": None, "local_manifest_sha": None},
           "dtype": "bfloat16", "attention_backend": "sdpa",
           "tokenizer": {"id": "Qwen/Qwen3-4B", "revision": "pinned"}}

    run.load_model(cfg, "cpu", "frozen", allow_cpu_bf16_staging=True,
                   required_host_dtype="float32")

    assert load_calls[0]["torch_dtype"] == "bfloat16"
    assert model._ic_swpl_model_load_memory == {
        "parameter_count_upper_estimate": 4_030_000_000, "dtype": "float32",
        "required_weight_bytes_floor": 16_120_000_000,
        "required_host_bytes_with_headroom": 17_732_000_000,
        "memory_headroom_bytes": 1_612_000_000,
        "memory_headroom_fraction": 0.10,
        "available_host_memory_bytes": 24_000_000_000,
        "total_host_memory_bytes": 25_000_000_000,
        "available_commit_bytes": 20_000_000_000, "commit_floor_checked": True,
        "execution_fit_proven": False}


def test_qwen4b_cuda_loader_records_load_peak_separately(monkeypatch):
    import sys
    import src.run as run

    events=[]
    fake_cuda=SimpleNamespace(is_available=lambda:True,is_bf16_supported=lambda:True,
        mem_get_info=lambda device:(9_000_000_000,24_000_000_000),
        synchronize=lambda device:events.append("synchronize"),
        reset_peak_memory_stats=lambda device:events.append("reset_peak"),
        max_memory_allocated=lambda device:8_500_000_000,
        max_memory_reserved=lambda device:8_700_000_000,
        memory_allocated=lambda device:8_100_000_000,
        memory_reserved=lambda device:8_300_000_000)
    fake_torch=SimpleNamespace(device=lambda name:SimpleNamespace(type="cuda"),
        bfloat16="bfloat16",float32="float32",cuda=fake_cuda)
    class FakeModel:
        def __init__(self):
            self.config=SimpleNamespace(use_cache=True)
        def to(self,device): return self
        def requires_grad_(self,value): return self
        def eval(self): return self
        def get_input_embeddings(self): return SimpleNamespace(num_embeddings=10)
    model=FakeModel()
    # Python special methods are resolved on the type, so provide a tiny real tokenizer fixture.
    class FakeTokenizer:
        eos_token_id=1
        def __len__(self): return 10
    fake_transformers=SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *args,**kwargs:model),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args,**kwargs:FakeTokenizer()))
    monkeypatch.setitem(sys.modules,"torch",fake_torch)
    monkeypatch.setitem(sys.modules,"transformers",fake_transformers)
    cfg={"model":{"id":"Qwen/Qwen3-4B","revision":"pinned",
                   "local_checkpoint":None,"local_manifest_sha":None},
         "dtype":"bfloat16","attention_backend":"sdpa",
         "tokenizer":{"id":"Qwen/Qwen3-4B","revision":"pinned"}}

    run.load_model(cfg,"cuda","frozen")

    assert events.index("reset_peak")<events.index("synchronize",1)
    assert model._ic_swpl_model_load_memory=={
        "parameter_count_upper_estimate":4_030_000_000,"dtype":"bfloat16",
        "required_weight_bytes_floor":8_060_000_000,"free_vram_bytes":9_000_000_000,
        "total_vram_bytes":24_000_000_000,"execution_fit_proven":False,
        "peak_allocated_during_load_bytes":8_500_000_000,
        "peak_reserved_during_load_bytes":8_700_000_000,
        "allocated_after_load_bytes":8_100_000_000,
        "reserved_after_load_bytes":8_300_000_000}


def test_qwen4b_model_load_failure_persists_peak_and_error(monkeypatch,tmp_path):
    import sys
    import src.run as run

    fake_cuda=SimpleNamespace(is_available=lambda:True,is_bf16_supported=lambda:True,
        mem_get_info=lambda device:(9_000_000_000,24_000_000_000),
        synchronize=lambda device:None,reset_peak_memory_stats=lambda device:None,
        max_memory_allocated=lambda device:23_000_000_000,
        max_memory_reserved=lambda device:23_500_000_000,
        memory_allocated=lambda device:7_500_000_000,
        memory_reserved=lambda device:8_000_000_000)
    fake_torch=SimpleNamespace(device=lambda name:SimpleNamespace(type="cuda"),
        bfloat16="bfloat16",float32="float32",cuda=fake_cuda)
    def fail_load(*args,**kwargs):
        raise RuntimeError("CUDA out of memory during model placement")
    fake_transformers=SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=fail_load),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args,**kwargs:pytest.fail(
            "tokenizer load must not follow a failed model load")))
    monkeypatch.setitem(sys.modules,"torch",fake_torch)
    monkeypatch.setitem(sys.modules,"transformers",fake_transformers)
    cfg={"model":{"id":"Qwen/Qwen3-4B","revision":"pinned",
                   "local_checkpoint":None,"local_manifest_sha":None},
         "dtype":"bfloat16","attention_backend":"sdpa",
         "tokenizer":{"id":"Qwen/Qwen3-4B","revision":"pinned"}}

    with pytest.raises(RuntimeError,match="out of memory"):
        run.load_model(cfg,"cuda","frozen",artifact_dir=tmp_path)

    failure=json.loads((tmp_path/"model_load_failure.json").read_text(encoding="utf-8"))
    assert failure["phase"]=="model_weights_load"
    assert failure["cuda_memory_after_failure"]["peak_allocated_bytes"]==23_000_000_000
    assert failure["weight_memory_floor"]["execution_fit_proven"] is False


def test_model_load_diagnostic_write_failure_does_not_mask_original_error(monkeypatch,tmp_path):
    import sys
    import src.run as run

    fake_cuda=SimpleNamespace(is_available=lambda:True,is_bf16_supported=lambda:True,
        mem_get_info=lambda device:(9_000_000_000,24_000_000_000),
        synchronize=lambda device:None,reset_peak_memory_stats=lambda device:None,
        max_memory_allocated=lambda device:8_500_000_000,
        max_memory_reserved=lambda device:8_700_000_000,
        memory_allocated=lambda device:8_100_000_000,
        memory_reserved=lambda device:8_300_000_000)
    fake_torch=SimpleNamespace(device=lambda name:SimpleNamespace(type="cuda"),
        bfloat16="bfloat16",float32="float32",cuda=fake_cuda)
    def fail_load(*args,**kwargs):
        raise RuntimeError("original CUDA out of memory")
    fake_transformers=SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=fail_load),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args,**kwargs:None))
    def fail_diagnostic(*args,**kwargs):
        raise OSError("Drive disconnected")
    monkeypatch.setitem(sys.modules,"torch",fake_torch)
    monkeypatch.setitem(sys.modules,"transformers",fake_transformers)
    monkeypatch.setattr(run,"write_json",fail_diagnostic)
    cfg={"model":{"id":"Qwen/Qwen3-4B","revision":"pinned",
                   "local_checkpoint":None,"local_manifest_sha":None},
         "dtype":"bfloat16","attention_backend":"sdpa",
         "tokenizer":{"id":"Qwen/Qwen3-4B","revision":"pinned"}}

    with pytest.raises(RuntimeError,match="original CUDA out of memory") as caught:
        run.load_model(cfg,"cuda","frozen",artifact_dir=tmp_path)
    assert any("Drive disconnected" in note for note in getattr(caught.value,"__notes__",[]))


def test_resource_metrics_preserves_model_load_peak_as_separate_record(tmp_path):
    import src.run as run

    load_memory={"peak_allocated_during_load_bytes":8_500_000_000,
                 "allocated_after_load_bytes":8_100_000_000}
    checkpoint_load_memory={"peak_allocated_during_load_bytes":8_600_000_000}
    run.resource_end(SimpleNamespace(type="cpu"),time.perf_counter(),tmp_path,
                     model_load_memory=load_memory,
                     checkpoint_load_memory=checkpoint_load_memory)

    record=json.loads((tmp_path/"resource_metrics.json").read_text(encoding="utf-8"))
    assert record["model_load_memory"]==load_memory
    assert record["checkpoint_load_memory"]==checkpoint_load_memory
    assert record["peak_cuda_allocated_bytes"] is None
    assert record["peak_cuda_reserved_bytes"] is None


def test_cli_environment_records_cuda_compute_capability(monkeypatch):
    import importlib.metadata
    import sys
    import src.run as run

    props = SimpleNamespace(name="NVIDIA RTX PRO 6000 Blackwell", total_memory=96_000_000_000,
                            major=12, minor=0)
    fake_cuda = SimpleNamespace(is_available=lambda: True,
        get_device_properties=lambda device: props, is_bf16_supported=lambda: True,
        get_arch_list=lambda: ["sm_120"])
    fake_torch = SimpleNamespace(__version__="fixture", version=SimpleNamespace(cuda="13.0"),
                                  cuda=fake_cuda)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "fixture")
    monkeypatch.setattr(run.subprocess, "check_output", lambda *args, **kwargs: "fixture GPU")

    record = run.environment(SimpleNamespace(type="cuda"))

    assert record["gpu_compute_capability"] == [12, 0]
    assert record["cuda_arch_list"] == ["sm_120"]


def test_cli_environment_records_cpu_compute_and_thread_provenance():
    import torch
    import src.run as run
    record=run.environment(SimpleNamespace(type="cpu"))
    assert record["cpu_capability"]==torch.backends.cpu.get_cpu_capability()
    assert record["torch_num_threads"]==torch.get_num_threads()
    assert record["torch_num_interop_threads"]==torch.get_num_interop_threads()
    assert record["mkldnn_available"]==torch.backends.mkldnn.is_available()
    assert record["mkldnn_enabled"]==torch.backends.mkldnn.enabled
    assert isinstance(record["torch_parallel_info"],str) and "ATen/Parallel" in record["torch_parallel_info"]


def timing_source(tmp_path,c):
    common=("alpha","copula_dim","initial_support_fraction","chunk","recompute",
            "max_tokens","max_new_tokens","draws","compute_nll","eval_shards",
            "eval_shards_per_process")
    report={"schema":3,"scope":"development timing only; reads run artifacts, not model/data/test files",
        "review":{"required":True,"add_runtime_and_storage_margin":True,
                  "not_an_approval_or_provider_quote":True},
        "sources":{"training":[{"run_dir":"train-fixture"}],"evaluation":[{"run_dir":"eval-fixture"}]},
        "minimum_evaluation_generation_requests_per_source":100,
        "measurements":{"training_update_samples_min_per_source":100,
            "training_update_sample_max_seconds":.009,"evaluation_request_p95_max_seconds":.0008,
            "evaluation_loop_mean_max_seconds":.0009,"training_job_overhead_max_seconds":.8,
            "evaluation_process_overhead_max_seconds":.7},
        "budget_candidates_without_safety_margin":{"train_step_seconds":.009,
            "eval_draw_seconds":.0009,"job_overhead_seconds":.8},
        "model_config_identity":{"model_id":c["model"]["id"],"model_revision":c["model"]["revision"],
            "tokenizer_id":c["tokenizer"]["id"],"tokenizer_revision":c["tokenizer"]["revision"],
            **{key:c.get(key) for key in ("dtype","attention_backend","layer","shape","alpha",
                "copula_dim","initial_support_fraction","chunk","recompute")}},
        "timing_config_identities":{"training":{key:c.get(key) for key in common+(
            "grad_accum","optimizer_backend","lr","weight_decay","grad_clip")},
            "evaluation":{key:c.get(key) for key in common}}}
    report["report_sha256_scope"]="canonical report JSON before adding report_sha256"
    report["report_sha256"]=digest(report)
    path=tmp_path/"timing_report.json"
    write_json(path,report)
    return {"path":str(path),"report_sha256":report["report_sha256"]}


def write_matrix_profile_evidence(tmp_path,config,manifest):
    from src.run import training_code_sha, training_data_sha
    from src.profiling import (PROFILE_VARIANTS, PROFILE_SELECTION_RULE,
        profile_config_record, profile_order, profile_selection_evidence,
        summarize_profile_variants)
    profile_config={**config,"chunk":65536,"recompute":True,
                    "optimizer_backend":"default","attention_backend":"sdpa"}
    measured=[]
    for chunk,recompute,backend,attention in PROFILE_VARIANTS:
        for repeat in (0,1):
            elapsed=.5 if (chunk,recompute,backend,attention)==(32768,True,"default","sdpa") else 1.
            item={"chunk":chunk,"recompute":recompute,"optimizer_backend":backend,
                "attention_backend":attention,"repeat":repeat,"ok":True,
                "phase":"measured_update","initial_controller_sha":"1"*64,
                "updated_controller_sha":"2"*64,"elapsed_seconds":elapsed,
                "peak_cuda_allocated_bytes":100,"peak_cuda_reserved_bytes":120,
                "gradient_norm":.1,"loss_mean_diagnostic_only":1.,
                "train_micro_forwards":config["grad_accum"],
                "update_difference_from_reference":{"max_abs":0.,"rms":0.}}
            if repeat==1:
                item["repeat_update_difference"]={"max_abs":1e-7,"rms":1e-8}
            measured.append(item)
    profile={"schema":6,"status":"complete","variants":measured,
        "provenance":{"git_commit":"a"*40,"code_tree_sha":"b"*64,
            "training_code_sha":training_code_sha(),"config_sha":digest(profile_config),"seed":101},
        "profile_config":profile_config_record(profile_config),
        "profile_inputs":{"sampling_method":"length_stratified_full_sequence_v1",
            "total_vram_bytes":8_000_000_000,
            "training_data_sha":training_data_sha(manifest),
            "data_manifest_sha":digest(manifest),
            "prompt_condition_cache_examples":32,"prompt_condition_cache_bytes":131072,
            "prompt_condition_batch_size":8,"prompt_condition_lookup_batches":4,
            "device_staged_token_examples":32,"device_staged_token_bytes":196608,
            "device_token_buffer_count":3,"device_token_stage_seconds":.02,
            "measured_candidate_order":{str(repeat):[list(item) for item in profile_order(repeat)]
                                         for repeat in (0,1)}}}
    profile["summary"]=summarize_profile_variants(measured)
    decision={"selected_chunk":32768,"selected_recompute":True,
        "selected_optimizer_backend":"default","selected_attention_backend":"sdpa",
        "rationale":"synthetic test fixture only","reviewed_commit":"a"*40,
        "profile_results_sha256":digest(profile),"selection_rule":PROFILE_SELECTION_RULE,
        "numerical_review":{"status":"acceptable","rationale":"fixture"}}
    decision["selection_evidence"]=profile_selection_evidence(profile,decision)
    profile_path=tmp_path/"profile"/"profile_results.json"
    profile_path.parent.mkdir(parents=True)
    write_json(profile_path,profile)
    write_json(profile_path.parent/"environment.json",{"vram_bytes":8_000_000_000})
    decision_path=tmp_path/"optimization_decision.json"
    write_json(decision_path,decision)
    return profile_path,decision_path


def test_config_and_matrix(tmp_path):
    c=read_config(CONFIG/"f3.minimum.json")
    c["chunk"]=32768
    data_dir=tmp_path/"data";data_dir.mkdir()
    manifest={"source":{"fixture":"matrix-profile"},"files":{"train":"f"*64}}
    write_json(data_dir/"manifest.json",manifest)
    profile_path,decision_path=write_matrix_profile_evidence(tmp_path,c,manifest)
    cmd=list(commands(c,"configs/f3.json",str(data_dir),"runs/f3","cuda",arms=["swpl_corr","swpl_corr_ind_eval","frozen"],seeds=[101],phase="train",profile_results=str(profile_path),optimization_decision=str(decision_path),approval_reference="approval-fixture",approved_total_runtime_seconds=14400,**APPROVAL_BUDGET))
    assert len(cmd)==1
    assert "src.checkpoint_watch" in cmd[0]
    assert "src.run" in cmd[0] and "train" in cmd[0]
    assert all("--execute" in x for x in cmd)
    assert "--approval-reference" in cmd[0] and "approval-fixture" in cmd[0]
    assert "--approved-total-runtime-seconds" in cmd[0] and "14400" in cmd[0]
    assert "--approved-command-budget-seconds" in cmd[0] and "9000" in cmd[0]
    assert cmd[0][cmd[0].index("--approval-ledger")+1]=="runs/approval.json"
    assert cmd[0][cmd[0].index("--approval-job")+1]=="minimum_train"
    assert cmd[0][cmd[0].index("--approval-scope-started-unix-seconds")+1]==str(APPROVAL_BUDGET["approval_scope_started_unix_seconds"])
    with pytest.raises(ValueError,match="approved runtime ceiling"):
        list(commands(c,"cfg",str(data_dir),"out","cuda",arms=["swpl_corr"],seeds=[101],phase="train",
            profile_results=str(profile_path),optimization_decision=str(decision_path),approval_reference="approval-fixture",
            approved_total_runtime_seconds=2699,**APPROVAL_BUDGET))
    with pytest.raises(ValueError):
        list(commands(c,"c","d","o","cuda",seeds=[999]))
    train_only=list(commands(c,"cfg",str(data_dir),"out","cuda",arms=["swpl_corr","swpl_corr_ind_eval","frozen"],seeds=[101],phase="train",profile_results=str(profile_path),optimization_decision=str(decision_path),approval_reference="approval-fixture",approved_total_runtime_seconds=14400,**APPROVAL_BUDGET))
    with pytest.raises(ValueError,match="exact seed-101 minimum"):
        list(commands(c,"cfg","data","out","cuda",arms=["swpl_corr","swpl_corr_ind_eval","frozen"],seeds=[101],phase="eval"))
    checkpoint=tmp_path/"handoff"/"checkpoint"
    checkpoint.mkdir(parents=True)
    (checkpoint/"checkpoint.json").write_text("{}",encoding="utf-8")
    (checkpoint/"controller.safetensors").write_bytes(b"fixture")
    eval_only=list(commands(c,"cfg","data","out","cuda",phase="eval",
        approval_reference="local-eval-fixture",approved_total_runtime_seconds=13500,
        approved_command_budget_seconds=10800,approval_ledger="runs/local-eval-approval.json",
        approval_job="dev_eval_frozen",approval_scope_started_unix_seconds=int(time.time()),
        controller_checkpoint=str(checkpoint)))
    assert len(train_only)==1 and "src.checkpoint_watch" in train_only[0]
    assert "minimum_train" in train_only[0]
    assert "--profile-results" in train_only[0] and str(profile_path) in train_only[0]
    assert "--approval-reference" in train_only[0]
    with pytest.raises(ValueError,match="existing profile results and optimization decision"):
        list(commands(c,"cfg",str(data_dir),"out","cuda",arms=["swpl_corr"],seeds=[101],
            phase="train",profile_results=tmp_path/"missing-profile.json",
            optimization_decision=decision_path,approval_reference="approval-fixture",
            approved_total_runtime_seconds=14400,**APPROVAL_BUDGET))
    assert [x[3] for x in eval_only]==["eval"]*4
    assert [x[x.index("--approval-job")+1] for x in eval_only]==[
        "dev_eval_frozen","dev_eval_swpl_corr","dev_eval_swpl_corr_ind_eval","dev_eval_swpl_corr_mean_eval"]
    assert all(x[x.index("--approval-scope-kind")+1]=="local_minimum_dev_eval" for x in eval_only)
    assert all(x[x.index("--checkpoint")+1]==str(checkpoint) for x in eval_only[1:])
    with pytest.raises(ValueError,match="phase"):
        list(commands(c,"cfg","data","out","cuda",phase="unknown"))
    import src.matrix as matrix
    from unittest.mock import patch
    with patch("sys.argv",["matrix","--config",str(CONFIG/"f3.json"),"--data","d","--out","o","--phase","train"]):
        with pytest.raises(ValueError,match="training commands require reviewed profile"):
            list(matrix.commands(c,"cfg","d","o","cuda",phase="train"))
    with patch("sys.argv",["matrix","--config",str(CONFIG/"f3.json"),"--data","d","--out","o","--phase","train"]):
        with pytest.raises(SystemExit) as exc:
            matrix.main()
        assert exc.value.code==2
    with pytest.raises(SystemExit):
        with patch("sys.argv",["matrix","--config",str(CONFIG/"f3.json"),"--data","d","--out","o","--phase","train","--profile-results","p"]):
            matrix.main()


def test_normal_f3_matrix_emits_bounded_per_seed_jobs(tmp_path):
    from src.approval_budget import NORMAL_F3_ARMS
    c=read_config(CONFIG/"f3.4b.json")
    c["chunk"]=32768
    data_dir=tmp_path/"normal-data";data_dir.mkdir()
    manifest={"source":{"fixture":"normal-f3-matrix"},"files":{"train":"e"*64}}
    write_json(data_dir/"manifest.json",manifest)
    profile_path,decision_path=write_matrix_profile_evidence(tmp_path,c,manifest)
    generated=list(commands(c,"configs/f3.optimized.json",str(data_dir),"runs/f3","cuda",
        seeds=[101],phase="train",profile_results=str(profile_path),
        optimization_decision=str(decision_path),approval_reference="normal-seed-101",
        approved_total_runtime_seconds=45_000,approved_command_budget_seconds=36_000,
        approval_ledger="runs/normal-101.json",approval_job="normal_f3_train",
        approval_scope_started_unix_seconds=1_800_000_000,
        approval_scope_kind="normal_f3_seed_101",python_executable="/venv-cuda/bin/python"))
    assert len(generated)==len(NORMAL_F3_ARMS)==5
    assert [cmd[cmd.index("--approval-job")+1] for cmd in generated]==[
        f"normal_f3_train_{arm}_101" for arm in NORMAL_F3_ARMS]
    assert all(cmd[cmd.index("--approval-scope-kind")+1]=="normal_f3_seed_101"
               and "src.checkpoint_watch" in cmd for cmd in generated)
    assert all(cmd[0]=="/venv-cuda/bin/python"
               and cmd[cmd.index("--")+1]=="/venv-cuda/bin/python" for cmd in generated)
    with pytest.raises(ValueError,match="exactly one seed"):
        list(commands(c,"configs/f3.optimized.json",str(data_dir),"runs/f3","cuda",
            seeds=[101,102],phase="train",profile_results=str(profile_path),
            optimization_decision=str(decision_path),approval_reference="normal-seed-101",
            approved_total_runtime_seconds=45_000,approved_command_budget_seconds=36_000,
            approval_ledger="runs/normal-101.json",approval_job="normal_f3_train",
            approval_scope_started_unix_seconds=1_800_000_000,
            approval_scope_kind="normal_f3_seed_101"))


def test_t4_normal_matrix_time_limits_do_not_change_trial_design(tmp_path):
    from src.approval_budget import NORMAL_F3_ARMS
    from src.run import normal_f3_config_match
    original=read_config(CONFIG/"f3.4b.json")
    c={**original, "chunk":32768, "max_job_seconds":9900}
    assert normal_f3_config_match(c, allow_profiled_settings=True)
    assert not normal_f3_config_match(c)
    for key,value in (("steps",99),("grad_accum",8),("max_job_seconds",9901),("alpha",.1)):
        assert not normal_f3_config_match({**c,key:value}, allow_profiled_settings=True)
    data_dir=tmp_path/"normal-data"
    data_dir.mkdir()
    manifest={"source":{"fixture":"T4 matrix"},"files":{"train":"e"*64}}
    write_json(data_dir/"manifest.json",manifest)
    profile,decision=write_matrix_profile_evidence(tmp_path,c,manifest)
    env=dict(gpu="Tesla T4",gpu_compute_capability=[7,5],device="cuda",bf16_supported=True)
    write_json(profile.parent/"environment.json",env)
    def generate(**kwargs):
        options=dict(seeds=[101],phase="train",profile_results=str(profile),
            optimization_decision=str(decision),approval_reference="fixture-t4-101",
            approved_total_runtime_seconds=58_500,approved_command_budget_seconds=49_500,
            approval_ledger="runs/normal-t4-101.json",approval_job="normal_f3_train",
            approval_scope_started_unix_seconds=1_800_000_000,approval_scope_kind="normal_f3_seed_t4_101")
        return list(commands(c,"cfg",str(data_dir),"runs/f3","cuda",**{**options,**kwargs}))
    generated=generate()
    assert [cmd[cmd.index("--approval-job")+1] for cmd in generated]==[
        f"normal_f3_t4_train_{arm}_101" for arm in NORMAL_F3_ARMS]
    assert all(float(cmd[cmd.index("--deadline-seconds")+1])==9900 for cmd in generated)
    for overrides in (dict(approval_scope_kind="normal_f3_seed_101"),
                      dict(approved_total_runtime_seconds=45_000),
                      dict(approved_command_budget_seconds=36_000)):
        with pytest.raises(ValueError):
            generate(**overrides)
    for key,value in (("gpu","NVIDIA L4"),("gpu_compute_capability",[8,9]),
                      ("device","cpu"),("bf16_supported",False)):
        write_json(profile.parent/"environment.json",{**env,key:value})
        with pytest.raises(ValueError,match="T4 hardware"):
            generate()


def test_normal_local_eval_matrix_binds_each_arm_to_its_checkpoint_and_deadline(tmp_path):
    from src.approval_budget import NORMAL_F3_ARMS, NORMAL_LOCAL_EVAL_METHOD_ARMS
    c=read_config(CONFIG/"f3.4b.json")
    checkpoint_map={}
    for arm in NORMAL_F3_ARMS:
        path=tmp_path/"handoffs"/arm/"checkpoint"; path.mkdir(parents=True)
        (path/"checkpoint.json").write_text("{}",encoding="utf-8")
        (path/"controller.safetensors").write_bytes(b"fixture")
        checkpoint_map[arm]=str(path)
    job_seconds=3600
    arms=list(NORMAL_LOCAL_EVAL_METHOD_ARMS)
    generated=list(commands(c,"configs/f3.optimized.json","data","runs/local-normal/seed-101","cpu",
        arms=arms,seeds=[101],phase="eval",approval_reference="local-normal-eval",
        approved_total_runtime_seconds=28_800,approved_command_budget_seconds=25_200,
        approval_ledger="runs/local-normal-eval.json",approval_job="normal_dev_eval_swpl_corr_101",
        approval_scope_started_unix_seconds=int(time.time()),controller_checkpoints=checkpoint_map,
        evaluation_dtype="float32",evaluation_job_seconds=job_seconds,
        approval_scope_kind="local_normal_dev_eval_seed_101",local_setup_allowance_seconds=2700))
    assert len(generated)==len(arms)==7
    assert [cmd[cmd.index("--approval-job")+1] for cmd in generated]==[
        f"normal_dev_eval_{arm}_101" for arm in arms]
    assert all(cmd[cmd.index("--approval-scope-kind")+1]=="local_normal_dev_eval_seed_101"
        and cmd[cmd.index("--evaluation-dtype")+1]=="float32"
        and cmd[cmd.index("--max-job-seconds")+1]==str(job_seconds)
        and cmd[cmd.index("--device")+1]=="cpu" for cmd in generated)
    for cmd,arm in zip(generated,arms):
        source="swpl_corr" if arm in {"swpl_corr_ind_eval","swpl_corr_mean_eval"} else arm
        assert cmd[cmd.index("--checkpoint")+1]==checkpoint_map[source]
    with pytest.raises(ValueError,match="normal local evaluation requires"):
        list(commands(c,"cfg","data","out","cpu",arms=arms,seeds=[102],phase="eval",
            approval_reference="local-normal-eval",approved_total_runtime_seconds=28_800,
            approved_command_budget_seconds=25_200,approval_ledger="ledger",
            approval_job="normal_dev_eval_swpl_corr_101",
            approval_scope_started_unix_seconds=int(time.time()),controller_checkpoints=checkpoint_map,
            evaluation_dtype="float32",evaluation_job_seconds=job_seconds,
            approval_scope_kind="local_normal_dev_eval_seed_101",local_setup_allowance_seconds=2700))


def test_normal_local_eval_baseline_scope_emits_one_fixed_model_job(tmp_path):
    from src.approval_budget import NORMAL_LOCAL_EVAL_ARMS
    c=read_config(CONFIG/"f3.4b.json")
    generated=list(commands(c,"configs/f3.optimized.json","data","runs/local-normal/baseline","cpu",
        arms=["frozen"],seeds=[101],phase="eval",approval_reference="normal-baseline-review",
        approved_total_runtime_seconds=6300,approved_command_budget_seconds=2700,
        approval_ledger="runs/normal-baseline.json",approval_job="normal_dev_eval_frozen_101",
        approval_scope_started_unix_seconds=int(time.time()),evaluation_dtype="float32",
        evaluation_job_seconds=2700,approval_scope_kind="local_normal_dev_eval_baseline",
        local_setup_allowance_seconds=2700))
    assert len(generated)==1
    assert generated[0][generated[0].index("--arm")+1]=="frozen"
    assert "--checkpoint" not in generated[0]
    assert generated[0][generated[0].index("--approval-scope-kind")+1]=="local_normal_dev_eval_baseline"


def test_normal_local_eval_matrix_cli_parses_checkpoint_mapping(tmp_path,monkeypatch,capsys):
    import shlex
    import sys
    from src.approval_budget import NORMAL_F3_ARMS, NORMAL_LOCAL_EVAL_METHOD_ARMS
    checkpoint_map={}
    for arm in NORMAL_F3_ARMS:
        path=tmp_path/arm; path.mkdir()
        (path/"checkpoint.json").write_text("{}",encoding="utf-8")
        (path/"controller.safetensors").write_bytes(b"fixture")
        checkpoint_map[arm]=path
    argv=["src.matrix","--config",str(CONFIG/"f3.4b.json"),"--data",str(tmp_path/"data"),
        "--out",str(tmp_path/"eval"),"--phase","eval","--arms",*NORMAL_LOCAL_EVAL_METHOD_ARMS,
        "--seeds","101","--device","cpu","--evaluation-dtype","float32",
        "--evaluation-job-seconds","3600","--approval-reference","local-review",
        "--approved-total-runtime-seconds","28800","--approved-command-budget-seconds","25200",
        "--approval-ledger",str(tmp_path/"ledger.json"),"--approval-job","normal_dev_eval_swpl_corr_101",
        "--approval-scope-kind","local_normal_dev_eval_seed_101",
        "--approval-scope-started-unix-seconds",str(int(time.time())),
        "--local-setup-allowance-seconds","2700"]
    for arm,path in checkpoint_map.items(): argv += ["--controller-checkpoint-map",f"{arm}={path}"]
    monkeypatch.setattr(sys,"argv",argv)
    from src import matrix
    matrix.main()
    commands_out=[shlex.split(line) for line in capsys.readouterr().out.splitlines()
                  if line and not line.startswith("#")]
    assert len(commands_out)==len(NORMAL_LOCAL_EVAL_METHOD_ARMS)


def test_local_eval_matrix_requires_existing_handoff_checkpoint(tmp_path):
    c=read_config(CONFIG/"f3.minimum.json")
    args=dict(arms=["frozen","swpl_corr","swpl_corr_ind_eval","swpl_corr_mean_eval"],
        seeds=[101],phase="eval",approval_job="dev_eval_frozen",
        approval_reference="review-1",approved_total_runtime_seconds=13500,
        approved_command_budget_seconds=10800,approval_ledger=tmp_path/"ledger.json",
        approval_scope_started_unix_seconds=int(time.time()),
        controller_checkpoint=tmp_path/"missing")
    with pytest.raises(ValueError,match="existing verified handoff checkpoint"):
        list(commands(c,"cfg","data","out","cuda",**args))


def test_no_execution_by_default():
    c=read_config(CONFIG/"f3.json")
    scope_started=int(time.time())
    with pytest.raises(SystemExit):
        guard(c,SimpleNamespace(execute=False))
    with pytest.raises(ValueError):
        guard(c,SimpleNamespace(execute=True,split="test"))
    with pytest.raises(ValueError):
        guard(c,SimpleNamespace(execute=True,seed=999))
    with pytest.raises(ValueError,match="researcher approval reference"):
        guard(c,SimpleNamespace(execute=True,command="train",approval_reference="",
            approved_total_runtime_seconds=3000,seed=101,arm="swpl_corr"))
    with pytest.raises(ValueError,match="researcher approval reference"):
        guard(c,SimpleNamespace(execute=True,command="eval",split="dev",seed=101,
            arm="frozen",device="cuda",approval_reference=None))
    with pytest.raises(ValueError,match="below this command's cooperative deadline"):
        guard(c,SimpleNamespace(execute=True,command="train",approval_reference="approval",
            approved_total_runtime_seconds=1000,approved_command_budget_seconds=900,
            approval_scope_started_unix_seconds=scope_started,
            approval_ledger="ledger.json",approval_job="minimum_train",seed=101,arm="swpl_corr"))
    with pytest.raises(ValueError,match="cumulative command budget"):
        guard(c,SimpleNamespace(execute=True,command="train",approval_reference="approval",
            approved_total_runtime_seconds=14400,approved_command_budget_seconds=2699,
            approval_scope_started_unix_seconds=scope_started,
            approval_ledger="ledger.json",approval_job="minimum_train",seed=101,arm="swpl_corr"))
    with pytest.raises(ValueError,match="persistent approval ledger"):
        guard(c,SimpleNamespace(execute=True,command="train",approval_reference="approval",
            approved_total_runtime_seconds=14400,approved_command_budget_seconds=9000,
            approval_scope_started_unix_seconds=scope_started,
            approval_ledger=None,approval_job="minimum_train",seed=101,arm="swpl_corr"))


def test_scope_deadline_triggers_before_shutdown_reserve():
    from src.guardrails import check_deadline
    with pytest.raises(TimeoutError,match="approved total runtime reached its shutdown reserve"):
        check_deadline(SimpleNamespace(_scope_deadline_unix_seconds=time.time()-1))


def test_compute_nll_is_an_explicit_boolean_evaluation_option(tmp_path):
    source=CONFIG/"f3.minimum.json"
    raw=json.loads(source.read_text(encoding="utf-8"))
    assert raw["compute_nll"] is False
    raw["compute_nll"]="false"
    path=tmp_path/"invalid-nll.json"
    path.write_text(json.dumps(raw),encoding="utf-8")
    with pytest.raises(ValueError,match="compute_nll must be boolean"):
        read_config(path)


def test_training_requires_profile_evidence_and_matching_settings(tmp_path,monkeypatch):
    import src.run as run
    from src.profiling import (PROFILE_SELECTION_RULE, PROFILE_VARIANTS, profile_order,
        profile_selection_evidence, summarize_profile_variants)
    c=read_config(CONFIG/"f3.minimum.json")
    data_dir=tmp_path/"training-data";data_dir.mkdir()
    data_manifest={"source":{"fixture":"profile-gate"},"files":{"train":"f"*64}}
    write_json(data_dir/"manifest.json",data_manifest)
    measured=[]
    for chunk,recompute,backend,attention in PROFILE_VARIANTS:
        for repeat in (0,1):
            measured.append({"chunk":chunk,"recompute":recompute,"optimizer_backend":backend,
                "attention_backend":attention,
                "repeat":repeat,"ok":True,
                "phase":"measured_update",
                "initial_controller_sha":f"{chunk:08x}"*8,
                "updated_controller_sha":f"{(chunk+1):08x}"*8,
                "elapsed_seconds":(0.8 if chunk==32768 or attention=="eager" else 1.0),"peak_cuda_allocated_bytes":100,
                "peak_cuda_reserved_bytes":120,"gradient_norm":0.1,
                "loss_mean_diagnostic_only":1.0,"train_micro_forwards":c["grad_accum"],
                "update_difference_from_reference":{"max_abs":0.0,"rms":0.0,"numel":100},
                **({"repeat_update_difference":{"max_abs":1e-7,"rms":1e-8,"numel":100}}
                   if repeat==1 else {})})
    profiled_keys=("model","tokenizer","layer","shape","dtype","alpha","copula_dim",
                   "initial_support_fraction","chunk","recompute","lr","weight_decay","grad_clip","grad_accum","max_tokens",
                   "optimizer_backend","attention_backend")
    profile={"schema":6,"status":"complete","variants":measured,
             "profile_inputs":{"sampling_method":"length_stratified_full_sequence_v1",
                 "total_vram_bytes":8_000_000_000,
                 "data_manifest_sha":digest(data_manifest),
                 "training_data_sha":run.training_data_sha(data_manifest),
                 "measured_candidate_order":{
                 str(repeat):[list(item) for item in profile_order(repeat)] for repeat in (0,1)},
                 "prompt_condition_cache_examples":32,"prompt_condition_cache_bytes":131072,
                 "prompt_condition_batch_size":8,"prompt_condition_lookup_batches":4,
                 "device_staged_token_examples":32,"device_staged_token_bytes":196608,
                 "device_token_buffer_count":3,"device_token_stage_seconds":0.02},
             "provenance":{"git_commit":"a"*40,"code_tree_sha":"b"*64,"training_code_sha":"c"*64,"config_sha":digest(c),"seed":101},
             "profile_config":{key:c[key] for key in profiled_keys}}
    profile["summary"]=summarize_profile_variants(measured)
    decision={"selected_chunk":32768,"selected_recompute":True,"selected_optimizer_backend":"default",
              "selected_attention_backend":"sdpa",
              "rationale":"measured stable reference",
              "profile_results_sha256":digest(profile),"reviewed_commit":"a"*40}
    decision.update(selection_rule=PROFILE_SELECTION_RULE,
        selection_evidence=profile_selection_evidence(profile,decision),
        numerical_review={"status":"acceptable","rationale":"fixture has finite gradients and stable updates"})
    profile_file=tmp_path/"profile.json"; decision_file=tmp_path/"decision.json"
    write_json(profile_file,profile); write_json(decision_file,decision)
    profile_environment={"python":"3.12.3","platform":"Linux-test","torch":"2.6.0+cu124",
        "cuda":"12.4","device":"cuda","gpu":"Test GPU","vram_bytes":8_000_000_000,
        "bf16_supported":True,"packages":{"torch":"2.6.0+cu124","transformers":"4.52.4"},
        "nvidia_smi":"Test GPU, 621.01, 1000 MHz, 8000 MHz, 8000 MiB"}
    write_json(tmp_path/"environment.json",profile_environment)
    monkeypatch.setattr(run,"git_head",lambda:"d"*40)
    monkeypatch.setattr(run,"training_code_sha",lambda:"c"*64)
    monkeypatch.setattr(run,"environment",lambda device:profile_environment)
    args=SimpleNamespace(execute=True,command="train",seed=101,arm="swpl_corr",
        profile_results=str(profile_file),optimization_decision=str(decision_file),
        approval_reference="approval-fixture",approved_total_runtime_seconds=14400,
        **APPROVAL_BUDGET,
        resume_from=None,split=None,data=str(data_dir),plan=None,confirm_plan_sha=None,device="cuda")
    with pytest.raises(ValueError,match="does not use"):
        run.guard(c,args)
    c["chunk"]=32768;c["recompute"]=True
    profile["provenance"]["config_sha"]=digest(c);profile["summary"]=summarize_profile_variants(measured);write_json(profile_file,profile)
    decision["profile_results_sha256"]=digest(profile);write_json(decision_file,decision)
    monkeypatch.setattr(run,"training_code_sha",lambda:"e"*64)
    with pytest.raises(ValueError,match="implementation or dependency lock changed"):
        run.guard(c,args)
    monkeypatch.setattr(run,"training_code_sha",lambda:"c"*64)
    current_with_dev_test={**data_manifest,"files":{"train":"f"*64,"dev":"a"*64,"test":"b"*64}}
    write_json(data_dir/"manifest.json",current_with_dev_test)
    run.guard(c,args)
    c["optimizer_backend"]="fused"
    with pytest.raises(ValueError,match="does not use the reviewed profile selection"):
        run.guard(c,args)
    c["optimizer_backend"]="default"
    c["attention_backend"]="eager"
    with pytest.raises(ValueError,match="does not use the reviewed profile selection"):
        run.guard(c,args)
    decision["selected_attention_backend"]="eager"
    decision["selection_evidence"]=profile_selection_evidence(profile,decision)
    write_json(decision_file,decision)
    run.guard(c,args)
    decision["selected_attention_backend"]="sdpa"
    write_json(decision_file,decision)
    c["attention_backend"]="sdpa"
    write_json(data_dir/"manifest.json",{**data_manifest,"files":{"train":"e"*64}})
    with pytest.raises(ValueError,match="profiled training data differs from current train split"):
        run.guard(c,args)
    write_json(data_dir/"manifest.json",data_manifest)
    monkeypatch.setattr(run,"environment",lambda device:{**profile_environment,"gpu":"Different GPU"})
    with pytest.raises(ValueError,match="runtime gpu differs"):
        run.guard(c,args)
    monkeypatch.setattr(run,"environment",lambda device:profile_environment)
    monkeypatch.setattr(run,"git_head",lambda:"a"*40)
    with pytest.raises(ValueError,match="must be committed after the profile run"):
        run.guard(c,args)
    bad=SimpleNamespace(**vars(args));bad.profile_results=None
    with pytest.raises(ValueError,match="requires reviewed"):
        run.guard(c,bad)


def test_training_run_copies_and_binds_optimization_evidence(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import src.run as run
    profile={"provenance":{"git_commit":"a"*40},"variants":[]}
    decision={"profile_results_sha256":digest(profile),"selected_chunk":32768,
              "selected_recompute":True,"selected_optimizer_backend":"default",
              "selected_attention_backend":"sdpa"}
    profile_path=tmp_path/"profile.json";decision_path=tmp_path/"decision.json"
    write_json(profile_path,profile);write_json(decision_path,decision)
    args=SimpleNamespace(command="train",out=str(tmp_path/"run"),arm="swpl_corr",seed=101,
        split=None,confirm_plan_sha=None,checkpoint=None,shard_index=0,data=None,
        resume_from=str(tmp_path/"source_run"),
        profile_results=str(profile_path),optimization_decision=str(decision_path),
        approval_reference="approval-fixture",approved_total_runtime_seconds=14400,
        **APPROVAL_BUDGET, _approval_ledger_entry_id="fixture-entry")
    monkeypatch.setattr(run,"git_head",lambda:"b"*40)
    monkeypatch.setattr(run,"code_tree_sha",lambda:"c"*64)
    out=run.initialize_run(args,read_config(CONFIG/"f3.json"))
    record=run.read_json(out/"run.json")
    assert run.read_json(out/"optimization_profile.json")==profile
    assert run.read_json(out/"optimization_decision.json")==decision
    assert record["resume_from"]==str(tmp_path/"source_run")
    assert record["execution_approval"]=={"reference":"approval-fixture",
        "approved_total_runtime_seconds":14400,"approved_command_budget_seconds":9000,
        "scope_kind":"development",
        "scope_started_unix_seconds":APPROVAL_BUDGET["approval_scope_started_unix_seconds"],
        "approval_job":"minimum_train",
        "ledger_path":str(Path("runs/approval.json").resolve()),
        "ledger_entry_id":"fixture-entry"}
    assert record["optimization"]=={"profile_sha256":digest(profile),
        "decision_sha256":digest(decision),"profile_commit":"a"*40,
        "selected_chunk":32768,"selected_recompute":True,
        "selected_optimizer_backend":"default","selected_attention_backend":"sdpa"}


def test_execute_requires_clean_committed_checkout(monkeypatch):
    import src.run as run
    monkeypatch.setattr(run.subprocess, "check_output", lambda *a, **k: " M experiments/qwen/configs/f3.json\n")
    with pytest.raises(RuntimeError, match="dirty checkout"):
        run.require_clean_checkout()
    monkeypatch.setattr(run.subprocess, "check_output", lambda *a, **k: "")
    monkeypatch.setattr(run, "git_head", lambda: "a" * 40)
    assert run.require_clean_checkout() == "a" * 40


def test_code_tree_hash_prunes_large_generated_directories(tmp_path,monkeypatch):
    import src.run as run

    (tmp_path/"src").mkdir()
    (tmp_path/"src"/"model.py").write_text("source",encoding="utf-8")
    for name in (".venv-cuda",".resolver-cache","runs","__pycache__",".pytest_cache"):
        directory=tmp_path/name
        directory.mkdir()
        (directory/"large.lock").write_text("generated",encoding="utf-8")
    (tmp_path/"notes.txt").write_text("not part of code hash",encoding="utf-8")
    walked=[]
    original_walk=run.os.walk
    def record_walk(root,topdown=True):
        for current,dirs,names in original_walk(root,topdown=topdown):
            walked.append(Path(current).relative_to(tmp_path).as_posix())
            yield current,dirs,names
    monkeypatch.setattr(run.os,"walk",record_walk)
    assert [path.relative_to(tmp_path).as_posix() for path in run.code_tree_files(tmp_path)]==["src/model.py"]
    assert walked==[".","src"]


def test_code_tree_sha_normalizes_windows_paths_and_line_endings(tmp_path,monkeypatch):
    import src.run as run
    from src.data import digest

    source=tmp_path/"src"
    source.mkdir()
    fake_run=source/"run.py"
    fake_run.write_bytes(b"# fixture\r\n")
    nested=tmp_path/"src"/"nested"
    nested.mkdir()
    code=nested/"model.py"
    code.write_bytes(b"value = 1\n")
    monkeypatch.setattr(run,"__file__",str(fake_run))
    expected=digest({"src/run.py":hashlib.sha256(b"# fixture\n").hexdigest(),
                     "src/nested/model.py":hashlib.sha256(b"value = 1\n").hexdigest()})
    assert run.code_tree_sha()==expected


def test_confirm_guard(tmp_path,monkeypatch):
    import src.run as run
    c=read_config(CONFIG/"f5.template.json")
    assert c["minimum_decision_seeds"] == 20
    c["train_per_task"]=1
    c["dev_per_task"]=1
    c["confirmation_budget"]={"timing_source":None,"runtime_margin_fraction":.1,
             "runtime_margin_rationale":"fixture-only margin","test_examples":2491,
             "test_examples_by_task":{"gsm8k":1319,"arc":1172},
             "train_step_seconds":.01,"eval_draw_seconds":.001,"job_overhead_seconds":1,"max_hours":100}
    c["confirmation_budget"]["timing_source"]=timing_source(tmp_path,c)
    monkeypatch.setattr(run,"git_head",lambda:"a"*40)
    monkeypatch.setattr(run,"code_tree_sha",lambda:"b"*64)
    for i,s in enumerate(("train","dev")):
        rows=[make_row("gsm8k","train",i,{"question":str(i),"answer":"#### 1"}),
              make_row("arc","train",i,{"question":str(i),"choices":{"label":["A","B"],"text":["x","y"]},"answerKey":"A"})]
        write_jsonl(tmp_path/f"{s}.jsonl",rows)
    m={"source":manifest_key(c),"files":{s:digest_bytes((tmp_path/f"{s}.jsonl").read_bytes()) for s in ("train","dev")}}
    write_json(tmp_path/"manifest.json",m)
    plan=plan_payload(c,tmp_path)
    assert plan["endpoint"] == "bare_arc_label_or_normalized_gsm8k_number_v1"
    assert plan["invalid_or_overlength_score"] == 0
    assert plan["contrasts"] == {"swpl_corr_minus_frozen": .95, "swpl_corr_minus_same_controller_ind": .975,
                                  "swpl_corr_minus_same_controller_mean": .975}
    assert plan["minimum_decision_seeds"] == c["minimum_decision_seeds"]
    f=tmp_path/"plan.json"
    write_json(f,plan)
    approval=tmp_path/"approval.json"
    from datetime import datetime,timezone
    write_json(approval,{"schema":1,"status":"approved","approval_reference":"researcher-review-1",
        "plan_sha256":digest(plan),"approved_at_utc":datetime.now(timezone.utc).isoformat()})
    args=SimpleNamespace(execute=True,data=tmp_path,plan=f,confirm_plan_sha=digest(plan),split="test",
                         confirmation_approval=approval)
    guard(c,args)
    assert args._confirmation_approval["plan_sha256"]==digest(plan)
    assert args._confirmation_approval["approval_reference"]=="researcher-review-1"
    c["alpha"]=.01
    with pytest.raises(ValueError):
        guard(c,args)
    c["alpha"]=.05
    (tmp_path/"train.jsonl").write_text("tampered")
    with pytest.raises(ValueError):
        guard(c,args)


def test_confirmation_requires_prespecified_minimum_decision_seeds(tmp_path):
    from src.data import write_json
    c=json.loads((CONFIG/"f5.template.json").read_text(encoding="utf-8"))
    c["seeds"]=[1001,1002]
    c["minimum_decision_seeds"]=20
    path=tmp_path/"confirm.json"
    write_json(path,c)
    with pytest.raises(ValueError,match="minimum_decision_seeds"):
        read_config(path)



def test_test_data_cli_requires_confirmation_plan_before_prepare(tmp_path,monkeypatch):
    import sys
    import src.run as run

    c=read_config(CONFIG/"f5.template.json")
    c["seeds"]=[1001,1002]
    c["minimum_decision_seeds"]=2
    c["train_per_task"]=1
    c["dev_per_task"]=1
    c["steps"]=1
    c["grad_accum"]=1
    c["eval_shards"]=1
    c["confirmation_budget"]={"timing_source":None,"runtime_margin_fraction":.1,
        "runtime_margin_rationale":"fixture-only margin",
        "test_examples":2,"test_examples_by_task":{"gsm8k":1,"arc":1},
        "train_step_seconds":.01,"eval_draw_seconds":.01,
        "job_overhead_seconds":1,"max_hours":10}
    c["confirmation_budget"]["timing_source"]=timing_source(tmp_path,c)
    config_path=tmp_path/"confirm.json"
    write_json(config_path,c)
    data=tmp_path/"data"
    data.mkdir()
    for split in ("train","dev"):
        rows=[make_row("gsm8k",split,0,{"question":f"{split} arithmetic","answer":"#### 1"}),
              make_row("arc",split,0,{"question":f"{split} science",
                  "choices":{"label":["A","B"],"text":["x","y"]},"answerKey":"A"})]
        write_jsonl(data/f"{split}.jsonl",rows)
    write_json(data/"manifest.json",{"source":manifest_key(c),
        "files":{split:digest_bytes((data/f"{split}.jsonl").read_bytes()) for split in ("train","dev")}})
    called=[]
    monkeypatch.setattr(run,"require_clean_checkout",lambda:"a"*40)
    monkeypatch.setattr(run,"git_head",lambda:"a"*40)
    monkeypatch.setattr(run,"code_tree_sha",lambda:"b"*64)
    monkeypatch.setattr(run,"prepare",lambda *args:called.append(args))
    monkeypatch.setattr(sys,"argv",["qwen-run","data","--config",str(config_path),
        "--data",str(data),"--split","test","--execute"])
    with pytest.raises(ValueError,match="confirmation plan/hash mismatch"):
        run.main()
    assert called==[]
    assert not (data/"test.jsonl").exists()


def test_matrix_uses_shard_paths():
    c=read_config(CONFIG/"f3.json")
    c.update(eval_shards=3,eval_shards_per_process=2)
    with pytest.raises(ValueError,match="exact seed-101 minimum"):
        list(commands(c,"cfg","data","out","cuda",arms=["swpl_corr","swpl_corr_ind_eval"],seeds=[101],phase="eval"))


def test_confirmation_matrix_requires_approval_attestation():
    c=read_config(CONFIG/"f5.template.json")
    with pytest.raises(ValueError,match="researcher approval file"):
        list(commands(c,"cfg","data","out","cuda",plan="plan.json",plan_sha="a"*64,
                      arms=["frozen"],seeds=[1001],phase="eval"))
    generated=list(commands(c,"cfg","data","out","cuda",plan="plan.json",plan_sha="a"*64,
        confirmation_approval="approval.json",arms=["frozen"],seeds=[1001],phase="eval"))
    assert len(generated)==c["eval_shards"]
    assert all("--confirmation-approval" in command and "approval.json" in command for command in generated)


def test_dev_eval_shards_fail_closed():
    import src.run as run
    c=read_config(CONFIG/"f3.json")
    args=SimpleNamespace(execute=True,command="eval-shards",split="dev")
    with pytest.raises(ValueError,match="not covered by an approved local scope"):
        run.guard(c,args)


def test_normal_local_eval_guard_accepts_only_cpu_fp32_normal_scope(tmp_path):
    from src.approval_budget import NORMAL_LOCAL_EVAL_ARMS
    c=read_config(CONFIG/"f3.4b.json")
    checkpoint=tmp_path/"checkpoint"; checkpoint.mkdir()
    args=SimpleNamespace(execute=True,command="eval",split="dev",approval_reference="normal-local-review",
        approved_total_runtime_seconds=32_400,approved_command_budget_seconds=28_800,
        approval_ledger=str(tmp_path/"ledger.json"),approval_job="normal_dev_eval_swpl_corr_101",
        approval_scope_kind="local_normal_dev_eval_seed_101",
        approval_scope_started_unix_seconds=int(time.time()),max_job_seconds=3600,
        seed=101,arm="swpl_corr",device="cpu",evaluation_dtype="float32",
        checkpoint=str(checkpoint),shard_index=0)
    assert [arm for arm in c["arms"] if arm!="sft"]==list(NORMAL_LOCAL_EVAL_ARMS)
    guard(c,args)
    args.device="cuda"
    with pytest.raises(ValueError,match="CPU FP32 sensitivity"):
        guard(c,args)


def test_minimum_dev_eval_guard_accepts_only_the_four_approved_arm_stages():
    c=read_config(CONFIG/"f3.minimum.json")
    stage_arms=(("dev_eval_frozen","frozen"),
                ("dev_eval_swpl_corr","swpl_corr"),
                ("dev_eval_swpl_corr_ind_eval","swpl_corr_ind_eval"),
                ("dev_eval_swpl_corr_mean_eval","swpl_corr_mean_eval"))
    for stage,arm in stage_arms:
        args=SimpleNamespace(execute=True,command="eval",split="dev",seed=101,arm=arm,
            device="cuda",approval_reference="local-eval-approval",
            approved_total_runtime_seconds=13_500,approved_command_budget_seconds=10_800,
            approval_ledger="approval.json",approval_scope_started_unix_seconds=int(time.time()),
            approval_scope_kind="local_minimum_dev_eval",approval_job=stage,shard_index=0)
        guard(c,args)
    invalid=SimpleNamespace(**vars(args))
    invalid.device="cpu"
    with pytest.raises(ValueError,match="does not match this approved job stage"):
        guard(c,invalid)


def test_cpu_fp32_sensitivity_guard_requires_explicit_extended_deadline():
    c=read_config(CONFIG/"f3.minimum.4b.json")
    args=SimpleNamespace(execute=True,command="eval",split="dev",seed=101,arm="frozen",shard_index=0,
        device="cpu",evaluation_dtype="float32",max_job_seconds=3600,
        approval_reference="cpu-sensitivity-review",approved_total_runtime_seconds=17100,
        approved_command_budget_seconds=14400,approval_ledger="approval.json",
        approval_scope_started_unix_seconds=int(time.time()),
        approval_scope_kind="local_minimum_dev_eval",approval_job="dev_eval_frozen")
    guard(c,args)
    args.max_job_seconds=2699
    with pytest.raises(ValueError,match="extended job limit"):
        guard(c,args)


def test_cpu_bf16_minimum_eval_requires_its_separate_scope():
    c=read_config(CONFIG/"f3.minimum.4b.json")
    args=SimpleNamespace(execute=True,command="eval",split="dev",seed=101,arm="frozen",shard_index=0,
        device="cpu",evaluation_dtype="bfloat16",max_job_seconds=2700,
        approval_reference="cpu-bf16-review",approved_total_runtime_seconds=13_500,
        approved_command_budget_seconds=10_800,approval_ledger="approval.json",
        approval_scope_started_unix_seconds=int(time.time()),
        approval_scope_kind="local_minimum_dev_eval_bf16",approval_job="dev_eval_frozen")
    guard(c,args)
    args.approval_scope_kind="local_minimum_dev_eval"
    with pytest.raises(ValueError,match="does not match this approved job stage"):
        guard(c,args)


def test_minimum_bf16_matrix_emits_precision_bound_cpu_jobs(tmp_path):
    c=read_config(CONFIG/"f3.minimum.4b.json")
    checkpoint=tmp_path/"checkpoint"; checkpoint.mkdir()
    (checkpoint/"checkpoint.json").write_text("{}",encoding="utf-8")
    (checkpoint/"controller.safetensors").write_bytes(b"fixture")
    generated=list(commands(c,"config.json","data","runs/local-bf16","cpu",
        arms=["frozen","swpl_corr","swpl_corr_ind_eval","swpl_corr_mean_eval"],seeds=[101],
        phase="eval",approval_reference="minimum-cpu-bf16",
        approved_total_runtime_seconds=13_500,approved_command_budget_seconds=10_800,
        approval_ledger="runs/local-bf16.json",approval_job="dev_eval_frozen",
        approval_scope_started_unix_seconds=int(time.time()),
        controller_checkpoint=str(checkpoint),evaluation_dtype="bfloat16",
        evaluation_job_seconds=2700,approval_scope_kind="local_minimum_dev_eval_bf16"))
    assert len(generated)==4
    assert all(cmd[cmd.index("--device")+1]=="cpu"
        and cmd[cmd.index("--evaluation-dtype")+1]=="bfloat16"
        and cmd[cmd.index("--max-job-seconds")+1]=="2700" for cmd in generated)


def test_normal_local_bf16_eval_guard_preserves_checkpointed_bf16_mode(tmp_path):
    from src.approval_budget import NORMAL_LOCAL_EVAL_ARMS
    c=read_config(CONFIG/"f3.4b.json")
    checkpoint=tmp_path/"checkpoint"; checkpoint.mkdir()
    args=SimpleNamespace(execute=True,command="eval",split="dev",
        approval_reference="normal-local-bf16-review",approved_total_runtime_seconds=32_400,
        approved_command_budget_seconds=28_800,approval_ledger=str(tmp_path/"ledger.json"),
        approval_job="normal_bf16_dev_eval_swpl_corr_101",
        approval_scope_kind="local_normal_dev_eval_bf16_seed_101",
        approval_scope_started_unix_seconds=int(time.time()),max_job_seconds=3600,
        seed=101,arm="swpl_corr",device="cpu",evaluation_dtype="bfloat16",
        checkpoint=str(checkpoint),shard_index=0)
    assert [arm for arm in c["arms"] if arm!="sft"]==list(NORMAL_LOCAL_EVAL_ARMS)
    guard(c,args)
    args.evaluation_dtype="float32"
    with pytest.raises(ValueError,match="does not match this approved job stage"):
        guard(c,args)


def test_normal_local_bf16_matrix_emits_dtype_bound_seed_jobs(tmp_path):
    from src.approval_budget import NORMAL_F3_ARMS, NORMAL_LOCAL_EVAL_METHOD_ARMS
    c=read_config(CONFIG/"f3.4b.json")
    checkpoint_map={}
    for arm in NORMAL_F3_ARMS:
        path=tmp_path/arm; path.mkdir()
        (path/"checkpoint.json").write_text("{}",encoding="utf-8")
        (path/"controller.safetensors").write_bytes(b"fixture")
        checkpoint_map[arm]=str(path)
    seconds=3600
    generated=list(commands(c,"config.json","data","runs/local-normal-bf16","cpu",
        arms=list(NORMAL_LOCAL_EVAL_METHOD_ARMS),seeds=[101],phase="eval",
        approval_reference="normal-bf16-review",approved_total_runtime_seconds=32_400,
        approved_command_budget_seconds=25_200,approval_ledger="runs/normal-bf16.json",
        approval_job="normal_bf16_dev_eval_swpl_corr_101",
        approval_scope_started_unix_seconds=int(time.time()),controller_checkpoints=checkpoint_map,
        evaluation_dtype="bfloat16",evaluation_job_seconds=seconds,
        approval_scope_kind="local_normal_dev_eval_bf16_seed_101",
        local_setup_allowance_seconds=2700))
    assert len(generated)==len(NORMAL_LOCAL_EVAL_METHOD_ARMS)
    assert [cmd[cmd.index("--approval-job")+1] for cmd in generated]==[
        f"normal_bf16_dev_eval_{arm}_101" for arm in NORMAL_LOCAL_EVAL_METHOD_ARMS]
    assert all(cmd[cmd.index("--evaluation-dtype")+1]=="bfloat16"
        and cmd[cmd.index("--max-job-seconds")+1]==str(seconds) for cmd in generated)


def test_local_cpu_runtime_probe_guard_is_one_hour_bounded_and_data_free(monkeypatch):
    from src.approval_budget import (CPU_RUNTIME_PROBE_DEADLINE_SECONDS,
        CPU_RUNTIME_PROBE_JOB, CPU_RUNTIME_PROBE_SCOPE)
    c=read_config(CONFIG/"f3.4b.json")
    import torch
    monkeypatch.setattr(torch, "get_num_threads", lambda: 16)
    args=SimpleNamespace(execute=True,command="runtime-probe",device="cpu",seed=101,
        approval_reference="local-cpu-runtime-probe",approved_total_runtime_seconds=3600,
        approved_command_budget_seconds=1800,approval_ledger="probe-ledger.json",
        approval_scope_started_unix_seconds=int(time.time()),
        approval_scope_kind=CPU_RUNTIME_PROBE_SCOPE,approval_job=CPU_RUNTIME_PROBE_JOB,
        max_job_seconds=CPU_RUNTIME_PROBE_DEADLINE_SECONDS,
        thread_counts=[1,4,8,16],prompt_target_tokens=128,
        max_new_tokens=32,warmup_repeats=1,measurement_repeats=2)
    guard(c,args)
    args.max_job_seconds=1800
    with pytest.raises(ValueError,match="does not match this approved job stage"):
        guard(c,args)
    args.max_job_seconds=CPU_RUNTIME_PROBE_DEADLINE_SECONDS
    args.max_new_tokens=512
    with pytest.raises(ValueError,match="does not match this approved job stage"):
        guard(c,args)


def test_runtime_probe_writes_timing_only_artifact_with_thread_candidates(tmp_path,monkeypatch):
    import torch
    import src.run as run
    from src.guardrails import Deadline
    model=torch.nn.Linear(3,2,bias=False)
    class Tokenizer:
        def apply_chat_template(self,messages,**kwargs):
            return list(range(128))
    monkeypatch.setattr(run,"load_model",lambda *args,**kwargs:
        (model,Tokenizer(),torch.device("cpu")))
    monkeypatch.setattr(run,"generate_timed",lambda model,tok,prompt,device,max_new_tokens,
        detailed=False,**kwargs:(torch.cat((prompt,torch.tensor([[4,5]])),dim=1),
            .01,.02,3) if detailed else (torch.cat((prompt,torch.tensor([[4,5]])),dim=1),None,None,None))
    monkeypatch.setattr(torch,"set_num_threads",lambda count:None)
    args=SimpleNamespace(thread_counts=[1,4,8,16],prompt_target_tokens=128,max_new_tokens=32,
        warmup_repeats=1,measurement_repeats=2,_deadline=Deadline(60))
    out=tmp_path/"probe"; out.mkdir()
    run.runtime_probe(args,read_config(CONFIG/"f3.4b.json"),out)
    result=read_json(out/"runtime_probe.json")
    assert result["state"]=="complete"
    assert result["schema"]==2
    assert result["development_data_accessed"] is False
    assert result["answer_scoring_performed"] is False
    assert [row["torch_num_threads"] for row in result["candidate_results"]]==[1,4,8,16]
    assert all(row["state"]=="complete" for row in result["candidate_results"])
    assert all(len(row["samples"])==2 for row in result["candidate_results"])
    assert result["model_weights_unchanged"] is True
    assert (out/"resource_metrics.json").is_file()


def test_runtime_probe_preserves_completed_sample_when_deadline_expires(tmp_path,monkeypatch):
    import torch
    import src.run as run
    model=torch.nn.Linear(3,2,bias=False)
    class Tokenizer:
        def apply_chat_template(self,messages,**kwargs):
            return list(range(128))
    monkeypatch.setattr(run,"load_model",lambda *args,**kwargs:
        (model,Tokenizer(),torch.device("cpu")))
    monkeypatch.setattr(run,"generate_timed",lambda model,tok,prompt,device,max_new_tokens,
        detailed=False,**kwargs:(torch.cat((prompt,torch.tensor([[4,5]])),dim=1),
            .01,.02,3) if detailed else (torch.cat((prompt,torch.tensor([[4,5]])),dim=1),None,None,None))
    monkeypatch.setattr(torch,"set_num_threads",lambda count:None)
    deadline_checks=0
    def expire_after_first_sample(args):
        nonlocal deadline_checks
        deadline_checks+=1
        if deadline_checks==3:
            raise TimeoutError("probe deadline")
    monkeypatch.setattr(run,"check_deadline",expire_after_first_sample)
    args=SimpleNamespace(thread_counts=[1,4],prompt_target_tokens=128,max_new_tokens=32,
        warmup_repeats=1,measurement_repeats=2,_deadline=None)
    out=tmp_path/"probe"; out.mkdir()
    with pytest.raises(TimeoutError,match="probe deadline"):
        run.runtime_probe(args,read_config(CONFIG/"f3.4b.json"),out)
    result=read_json(out/"runtime_probe.json")
    assert result["schema"]==2
    assert result["state"]=="failed"
    assert result["failure"]=={"type":"TimeoutError","message":"probe deadline"}
    assert len(result["candidate_results"])==1
    candidate=result["candidate_results"][0]
    assert candidate["state"]=="running"
    assert candidate["torch_num_threads"]==1
    assert len(candidate["samples"])==1
    assert candidate["samples"][0]["repeat"]==0
    assert (out/"resource_metrics.json").is_file()


def confirmation_4b_fixture(tmp_path):
    """A fresh candidate timing/approval fixture. No Colab calls or official rows."""
    from datetime import datetime, timezone
    from src.planning import PRIMARY
    from src.timing_audit import _environment_identity_from_record
    from src.confirmation_4b import ledger_path
    from src.approval_budget import CONFIRM_JOB, CONFIRM_SCOPE

    c = read_config(CONFIG / "f3.4b.json")
    c.update(stage="confirm", seeds=[1001, 1002], arms=PRIMARY.copy(), minimum_decision_seeds=2,
             steps=100, draws=2, max_job_seconds=9900, chunk=32768)
    manifest = {"source": manifest_key(c), "files": {}}
    for split in ("train", "dev"):
        rows = []
        for i in range(c[split+"_per_task"]):
            q = f"synthetic {split} {i}"
            rows.extend([make_row("gsm8k", split, i, {"question": q, "answer": "#### 2"}),
                         make_row("arc", split, i, {"question": q, "choices": {"label": ["A", "B"],
                                  "text": ["x", "y"]}, "answerKey": "B"})])
        file = tmp_path / f"{split}.jsonl"
        write_jsonl(file, rows)
        manifest["files"][split] = digest_bytes(file.read_bytes())
    write_json(tmp_path/"manifest.json", manifest)
    profile, decision = write_matrix_profile_evidence(tmp_path, c, manifest)
    env = {"device": "cuda", "gpu": "Tesla T4", "vram_bytes": 8_000_000_000, "bf16_supported": True,
           "gpu_compute_capability": [7, 5], "nvidia_smi": "Tesla T4, fixture-driver, 100, 100, 8000",
           "torch": "fixture", "packages": {"transformers": "fixture"}}
    write_json(profile.parent/"environment.json", env)
    gpu = _environment_identity_from_record(env, "training")
    cpu = {"device": "cpu", "torch_num_threads": 4, "torch_parallel_info_sha256": "6"*64}
    timing = timing_source(tmp_path, c)
    path = Path(timing["path"])
    report = read_json(path)
    del report["report_sha256"]
    report["environments"] = {"training": gpu, "evaluation": cpu}
    report["timing_config_identities"]["evaluation"]["evaluation_dtype"] = "bfloat16"
    report["report_sha256"] = digest(report)
    write_json(path, report)
    timing["report_sha256"] = report["report_sha256"]
    colab = dict(device="Tesla T4", precision="bfloat16_emulated", development_profile_seed=101,
                 profile_sha256=digest(read_json(profile)), decision_sha256=digest(read_json(decision)),
                 training_environment_sha256=digest(gpu), scope_seconds_per_seed=16200,
                 max_gpu_seconds=32400, max_cu_per_hour=1.32, max_cu=11.88)
    c["confirmation_budget"] = dict(timing_source=timing, runtime_margin_fraction=.1,
        runtime_margin_rationale="synthetic fixture only", test_examples=20,
        test_examples_by_task={"gsm8k":10,"arc":10}, train_step_seconds=.01, eval_draw_seconds=.001,
        job_overhead_seconds=1, max_hours=10, evaluation_device="cpu", evaluation_environment_sha256=digest(cpu),
        colab=colab)
    cfg = tmp_path / "fixture.json"
    write_json(cfg, c)
    plan = plan_payload(c, tmp_path)
    assert plan["budget_estimate"]["colab"] == colab
    assert plan["budget_estimate"]["serial_hours_including_overhead"] > 9
    sha = digest(plan)
    write_json(tmp_path / "plan.json", plan)
    approval = dict(schema=1, status="approved", approval_reference="unit-test-only",
                    plan_sha256=sha, approved_at_utc=datetime.now(timezone.utc).isoformat())
    sidecar = tmp_path / "fixture-attestation.json"
    write_json(sidecar, approval)
    dest = tmp_path / "output"
    folder = dest / "train/swpl_corr_1001"
    kw = dict(config=str(cfg), data=str(tmp_path), out=str(dest), device="cuda", phase="train",
              plan=str(tmp_path/"plan.json"), plan_sha=sha, arms=["swpl_corr"], seeds=[1001],
              profile_results=str(profile), optimization_decision=str(decision),
              approval_reference="unit-test-only", approved_total_runtime_seconds=16200,
              approved_command_budget_seconds=9900, approval_ledger=str(ledger_path(folder,1001,sha)),
              approval_job=CONFIRM_JOB, approval_scope_started_unix_seconds=int(time.time()),
              confirmation_approval=str(sidecar), approval_scope_kind=CONFIRM_SCOPE)
    return c, kw, env


def test_4b_confirmation_matrix_to_guard_includes_one_watched_job(tmp_path, monkeypatch):
    from src import run
    c, kw, env = confirmation_4b_fixture(tmp_path)
    monkeypatch.setattr(run, "environment", lambda device: env)
    command, = list(commands(c, **kw))
    assert command[1:3] == ["-m", "src.checkpoint_watch"]
    from src.checkpoint_watch import _deadline_seconds
    assert _deadline_seconds(command[command.index("--deadline-seconds")+1]) == 9900
    args = command[command.index("--")+1:]
    assert args[1:4] == ["-m", "src.run", "train"]
    assert "--execute" in args and args[-1] == kw["confirmation_approval"]

    class GuardVerified(Exception):
        pass

    # Parse the actual generated command. Stop before reservation or any model work.
    def inspect_only(config, parsed):
        guard(config, parsed)
        assert parsed._confirmation_approval["plan_sha256"] == kw["plan_sha"]
        assert parsed.command == "train" and parsed.seed == 1001 and parsed.arm == "swpl_corr"
        raise GuardVerified

    import sys
    with monkeypatch.context() as scoped:
        scoped.setattr(sys, "argv", [args[2], *args[3:]])
        scoped.setattr(run, "require_clean_checkout", run.git_head)
        scoped.setattr(run, "guard", inspect_only)
        with pytest.raises(GuardVerified):
            run.main()
    values = dict(kw)
    values["out"] = args[args.index("--out")+1]
    values["confirm_plan_sha"] = values.pop("plan_sha")
    values.update(execute=True, seed=1001, arm="swpl_corr", command="train", resume_from=None)
    run.guard(c, SimpleNamespace(**values))
    assert not (tmp_path / "test.jsonl").exists()
    assert not Path(kw["approval_ledger"]).exists() and not Path(kw["out"]).exists()
    for change in (dict(approval_reference="other"), dict(approval_ledger=str(tmp_path / "other")),
                   dict(approval_scope_kind="development"), dict(seed=101), dict(arm="lora"),
                   dict(confirmation_approval=None), dict(confirm_plan_sha="f"*64), dict(resume_from="other")):
        with pytest.raises(ValueError):
            run.guard(c, SimpleNamespace(**{**values, **change}))
    for change in (dict(approval_reference="other"), dict(phase="all"), dict(seeds=[1001,1002]),
                   dict(arms=["swpl_ind"]), dict(approved_total_runtime_seconds=16201),
                   dict(confirmation_approval=None), dict(plan_sha="f"*64)):
        with pytest.raises(ValueError):
            list(commands(c, **{**kw, **change}))
    env["vram_bytes"] += 1
    with pytest.raises(ValueError, match="vram_bytes"):
        run.guard(c, SimpleNamespace(**values))


def test_confirmation_stage_review_does_not_reserve_until_watched_launch(tmp_path, monkeypatch):
    from tools import confirmation_stage as stage
    c, kw, _ = confirmation_4b_fixture(tmp_path)
    req = dict(config=kw["config"], data=kw["data"], seed=1001, out=kw["out"],
               plan=kw["plan"], plan_sha256=kw["plan_sha"], approval=kw["confirmation_approval"],
               profile=kw["profile_results"], decision=kw["optimization_decision"],
               scope_started_unix_seconds=kw["approval_scope_started_unix_seconds"])
    monkeypatch.setattr(stage.run, "require_clean_checkout", stage.run.git_head)
    p = stage.prepared(req)
    assert not p["ledger"].exists() and not p["dest"].exists()
    assert p["command"][1:3] == ["-m", "src.checkpoint_watch"]
    assert p["approval"]["approval_reference"] == "unit-test-only"
    assert p["command"] == list(commands(c, **kw))[0]
    with pytest.raises(ValueError, match="plan/hash"):
        stage.prepared({**req, "plan_sha256": "e"*64})
    with pytest.raises(ValueError, match="scope clock"):
        stage.prepared({**req, "scope_started_unix_seconds": 1})
    calls = []
    monkeypatch.setattr(stage.subprocess, "run", lambda *a, **k: calls.append((a, k)))
    observation = dict(cu_per_hour=1.32, remaining_cu=9, observed_unix_seconds=int(time.time()))
    with pytest.raises(ValueError, match="observation"):
        stage.train(p, {**observation, "remaining_cu": 1})
    assert not calls and not p["ledger"].exists()
    stage.train(p, observation)
    assert p["ledger"].is_file() and not p["dest"].exists()
    assert calls == [((p["command"],), dict(cwd=stage.Q, check=True))]
    with pytest.raises(FileExistsError):
        stage.train(p, observation)
    assert len(calls) == 1
