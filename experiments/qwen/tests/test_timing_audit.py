import json

import pytest

from src.data import digest, write_json
from src.timing_audit import audit_timing_sources, _timing_config_identity, _environment_identity_from_record


def test_eval_nll_setting_is_part_of_timing_identity():
    without={"compute_nll":False}
    with_nll={"compute_nll":True}
    assert _timing_config_identity(without,"evaluation") != _timing_config_identity(with_nll,"evaluation")


def environment(gpu="Fixture GPU",torch_version="2.6.0+cu124",driver="555.55"):
    return {"python":"3.12.3","platform":"Linux-test","torch":torch_version,
            "cuda":"12.4","device":"cuda:0","gpu":gpu,
            "vram_bytes":8_000_000_000,"gpu_compute_capability":[8,9],"cuda_arch_list":["sm_89"],"bf16_supported":True,
            "packages":{"transformers":"4.52.4"},
            "nvidia_smi":f"{gpu}, {driver}, 1000 MHz, 1000 MHz, 8000 MiB"}


def test_compute_capability_is_part_of_hardware_timing_identity():
    record=environment()
    changed={**record,"gpu_compute_capability":[12,0]}
    assert _environment_identity_from_record(record,"source") != \
           _environment_identity_from_record(changed,"source")


def config(eval_shards=1):
    return {"stage":"dev","model":{"id":"Qwen/Qwen3-0.6B","revision":"model-rev"},
            "tokenizer":{"id":"Qwen/Qwen3-0.6B","revision":"tokenizer-rev"},
            "dtype":"bfloat16","attention_backend":"sdpa","layer":14,
            "shape":[1024,3072],"arms":["swpl_corr"],"seeds":[101],
            "eval_shards":eval_shards}


def create_run(folder,command,split=None,eval_shards=1):
    folder.mkdir(parents=True)
    cfg=config(eval_shards)
    write_json(folder/"config.json",cfg)
    write_json(folder/"status.json",{"state":"complete"})
    write_json(folder/"run.json",{"command":command,"arm":"swpl_corr","seed":101,
        "split":split,"shard_index":0,"config_sha":digest(cfg),"git_commit":"a"*40,
        "code_tree_sha":"b"*64,
        "evaluation_dtype":cfg["dtype"] if command=="eval" else None})
    write_json(folder/"environment.json",environment())
    return cfg


def write_eval_measurements(folder,request_seconds,loop_seconds,generated=None):
    import numpy as np
    generated=[True]*len(request_seconds) if generated is None else generated
    rows=[]
    for index,(elapsed,was_generated) in enumerate(zip(request_seconds,generated)):
        rows.append({"id":str(index),"draw":0,"evaluation_request_seconds":elapsed,
            "length_failure":not was_generated,"request_fits":was_generated,"prompt_tokens":32,
            "generation_forward_calls":5 if was_generated else 0,
            "generation_seconds":elapsed/2 if was_generated else None})
    (folder/"eval_items.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows),encoding="utf-8")
    values=np.asarray(request_seconds,dtype=float)
    selected=values[np.asarray(generated,dtype=bool)]
    def timing(values):
        return {"count":int(values.size),"mean_seconds":float(values.mean()),
            "median_seconds":float(np.median(values)),"p95_seconds":float(np.quantile(values,.95)),
            "max_seconds":float(values.max())}
    summary={"draws":len(request_seconds),"length_failures":int(len(request_seconds)-len(selected)),
        "evaluation_dtype":"bfloat16","evaluation_base_sha":"e"*64,
        "generation_request_count":int(selected.size),"evaluation_setup_seconds":10,
        "evaluation_request_timing":timing(values),"generation_request_timing":timing(selected),
        "evaluation_loop_seconds":loop_seconds,
        "evaluation_loop_mean_seconds_per_request":loop_seconds/len(request_seconds),
        "evaluation_loop_mean_seconds_per_generation_request":loop_seconds/len(selected)}
    write_json(folder/"summary.json",summary)
    return summary


def test_audit_uses_development_measurements_and_hashes_sources(tmp_path):
    train=tmp_path/"train";create_run(train,"train")
    samples=[1.0+i/100 for i in range(100)]
    write_json(train/"resource_metrics.json",{"timing_components":{
        "optimizer_update_checkpoint_seconds_samples":samples,"optimizer_updates":100,
        "setup_seconds_before_training_loop":5,"final_artifact_save_seconds":1}})

    eval_root=tmp_path/"evaluation"
    evaluation=eval_root/"swpl_corr_101";cfg=create_run(evaluation,"eval","dev")
    eval_run=json.loads((evaluation/"run.json").read_text(encoding="utf-8"))
    eval_run.update(eval_batch_id="batch-1",shard_index=0,eval_shards=1)
    eval_run["config_sha"]=digest(cfg)
    (evaluation/"run.json").write_text(json.dumps(eval_run),encoding="utf-8")
    request_seconds=[1.0+3.0*index/99 for index in range(100)]
    loop_seconds=250.0
    summary=write_eval_measurements(evaluation,request_seconds,loop_seconds)
    summary["host_memory_before_model_load"]={"available_bytes":6_000_000_000,
        "process":{"rss_bytes":1_000_000_000,"peak_rss_bytes":1_100_000_000}}
    write_json(evaluation/"summary.json",summary)
    write_json(evaluation/"resource_metrics.json",{"elapsed_seconds":250.1,
        "process_memory":{"source":"/proc/self/status","rss_bytes":1_500_000_000,
                          "peak_rss_bytes":8_500_000_000}})
    write_json(evaluation/"status.json",{"state":"complete"})
    # Training is measured on Colab; evaluation is measured on the local CUDA system.
    local_environment=environment("Local RTX", "2.6.0+cu124", "560.10")
    write_json(evaluation/"environment.json",local_environment)
    batch_root=eval_root/"_batches";batch_root.mkdir()
    write_json(batch_root/"batch-1.json",{"status":"complete","batch_id":"batch-1",
        "arm":"swpl_corr","seed":101,"split":"dev","shard_indices":[0],
        "completed_shards":[0],"config_sha":digest(cfg),"git_commit":"a"*40,
        "code_tree_sha":"b"*64,"environment":local_environment,
        "evaluation_dtype":"bfloat16","evaluation_base_sha":"e"*64,
        "preparation_seconds":13,"elapsed_seconds":253,"process_elapsed_seconds":300})
    report=audit_timing_sources([train],[evaluation],min_generation_requests=100)
    assert report["schema"]==3

    candidates=report["budget_candidates_without_safety_margin"]
    assert candidates["train_step_seconds"]==pytest.approx(1.99)
    assert candidates["eval_draw_seconds"]==pytest.approx(3.85)
    assert candidates["training_job_overhead_seconds"]==6
    assert candidates["evaluation_job_overhead_seconds"]==pytest.approx(49.9)
    assert candidates["job_overhead_seconds"]==pytest.approx(49.9)
    assert report["measurements"]["training_update_samples"]==100
    assert report["measurements"]["training_update_samples_min_per_source"]==100
    assert report["environments"]["training"]["gpu"]=="Fixture GPU"
    assert report["environments"]["evaluation"]["gpu"]=="Local RTX"
    assert "may use different environments" in report["environment_note"]
    assert report["measurements"]["evaluation_batch_preparation_max_seconds"]==13
    assert report["measurements"]["evaluation_batch_elapsed_max_seconds"]==253
    assert report["measurements"]["evaluation_process_peak_rss_max_bytes"]==8_500_000_000
    assert report["measurements"]["evaluation_process_peak_rss_source_count"]==1
    assert report["measurements"]["evaluation_system_available_ram_before_model_load_min_bytes"]==6_000_000_000
    memory=report["resource_measurements"]["evaluation_sources"][0]
    assert memory["process_rss_before_model_load_bytes"]==1_000_000_000
    assert memory["process_memory_source"]=="/proc/self/status"
    assert report["budget_candidates_without_safety_margin"]["eval_draw_seconds"]==pytest.approx(3.85)
    assert report["measurements"]["evaluation_process_overhead_max_seconds"]==pytest.approx(49.9)
    assert report["review"]["required"] is True
    assert len(report["sources"]["evaluation"][0]["artifacts"]["eval_items.jsonl"]["sha256"])==64
    assert len(report["sources"]["evaluation"][0]["batch_manifest"]["sha256"])==64


def test_audit_rejects_confirmation_evaluation_runs(tmp_path):
    train=tmp_path/"train";create_run(train,"train")
    write_json(train/"resource_metrics.json",{"timing_components":{
        "optimizer_update_checkpoint_seconds_samples":[1.]*100,"optimizer_updates":100,
        "setup_seconds_before_training_loop":1,"final_artifact_save_seconds":1}})
    evaluation=tmp_path/"evaluation";create_run(evaluation,"eval","test")
    with pytest.raises(ValueError,match="must use the dev split"):
        audit_timing_sources([train],[evaluation])


def test_audit_rejects_small_training_samples(tmp_path):
    train=tmp_path/"train";create_run(train,"train")
    write_json(train/"resource_metrics.json",{"timing_components":{
        "optimizer_update_checkpoint_seconds_samples":[1.]*10,"optimizer_updates":10,
        "setup_seconds_before_training_loop":1,"final_artifact_save_seconds":1}})
    evaluation=tmp_path/"evaluation";create_run(evaluation,"eval","dev")
    with pytest.raises(ValueError,match="fewer than 100 updates"):
        audit_timing_sources([train],[evaluation])


def test_audit_rejects_mixed_environments_within_evaluation_sources(tmp_path):
    train=tmp_path/"train";create_run(train,"train")
    write_json(train/"resource_metrics.json",{"timing_components":{
        "optimizer_update_checkpoint_seconds_samples":[1.]*100,"optimizer_updates":100,
        "setup_seconds_before_training_loop":1,"final_artifact_save_seconds":1}})
    eval_runs=[]
    for index in range(2):
        evaluation=tmp_path/f"evaluation_{index}";create_run(evaluation,"eval","dev")
        write_json(evaluation/"status.json",{"state":"complete","process_elapsed_seconds":360.})
        samples=[1.0+3.0*index/99 for index in range(100)]
        write_eval_measurements(evaluation,samples,350.)
        write_json(evaluation/"resource_metrics.json",{"elapsed_seconds":350.1})
        if index:
            write_json(evaluation/"environment.json",environment("Other local GPU"))
        eval_runs.append(evaluation)
    with pytest.raises(ValueError,match="evaluation timing sources use different"):
        audit_timing_sources([train],eval_runs,min_generation_requests=100)


def test_budget_uses_generated_requests_and_does_not_average_in_length_failures(tmp_path):
    train=tmp_path/"train";create_run(train,"train")
    write_json(train/"resource_metrics.json",{"timing_components":{
        "optimizer_update_checkpoint_seconds_samples":[1.]*100,"optimizer_updates":100,
        "setup_seconds_before_training_loop":1,"final_artifact_save_seconds":1}})
    evaluation=tmp_path/"evaluation";create_run(evaluation,"eval","dev")
    request_seconds=[10.]*100+[.01]*2000
    loop_seconds=1020.
    write_eval_measurements(evaluation,request_seconds,loop_seconds,
                            generated=[True]*100+[False]*2000)
    write_json(evaluation/"resource_metrics.json",{"elapsed_seconds":1020.1})
    write_json(evaluation/"status.json",{"state":"complete","process_elapsed_seconds":1100.2})

    report=audit_timing_sources([train],[evaluation])

    assert report["measurements"]["evaluation_draws"]==2100
    assert report["measurements"]["evaluation_generation_requests"]==100
    assert report["measurements"]["evaluation_length_failures"]==2000
    assert report["measurements"]["evaluation_request_p95_max_seconds"]==10.
    assert report["measurements"]["evaluation_loop_mean_max_seconds"]==10.2
    assert report["budget_candidates_without_safety_margin"]["eval_draw_seconds"]==10.2


def test_timing_audit_requires_minimum_generated_request_sample(tmp_path):
    train=tmp_path/"train";create_run(train,"train")
    write_json(train/"resource_metrics.json",{"timing_components":{
        "optimizer_update_checkpoint_seconds_samples":[1.]*100,"optimizer_updates":100,
        "setup_seconds_before_training_loop":1,"final_artifact_save_seconds":1}})
    evaluation=tmp_path/"evaluation";create_run(evaluation,"eval","dev")
    write_eval_measurements(evaluation,[1.]*99,100.)
    write_json(evaluation/"resource_metrics.json",{"elapsed_seconds":100.1})
    write_json(evaluation/"status.json",{"state":"complete","process_elapsed_seconds":110.2})

    with pytest.raises(ValueError,match="fewer than 100 generated requests"):
        audit_timing_sources([train],[evaluation])


def test_cpu_timing_identity_uses_thread_and_library_evidence(tmp_path):
    from pathlib import Path
    from src.data import read_json
    from src.timing_audit import _eval_sample
    base = Path(__file__).resolve().parents[1] / "results/normal_t4_emulated_r15/panel32/baseline/panel/frozen_101"
    cpu = read_json(base / "environment.json")
    with pytest.raises(ValueError, match="CUDA"):
        _environment_identity_from_record(cpu, "training")
    item = _environment_identity_from_record(cpu, "local", allow_cpu=True)
    assert item["device"] == "cpu" and item["torch_num_threads"] == 4
    assert item["cpu_capability"] == cpu["cpu_capability"]
    for patch in ({"torch_num_threads": 0}, {"torch_num_interop_threads": True}, {"gpu": "fake"},
                  {"cpu_capability": ""}, {"mkldnn_enabled": None}, {"torch_parallel_info": ""}):
        with pytest.raises(ValueError, match="CPU"):
            _environment_identity_from_record({**cpu, **patch}, "local", allow_cpu=True)
    with pytest.raises(ValueError, match="fewer than 100 generated"):
        _eval_sample(base, 100)

    train = tmp_path / "train"
    create_run(train, "train")
    write_json(train/"resource_metrics.json", {"timing_components": {
        "optimizer_update_checkpoint_seconds_samples": [1.] * 100, "optimizer_updates": 100,
        "setup_seconds_before_training_loop": 1, "final_artifact_save_seconds": 1}})
    runs = []
    for i in range(2):
        path = tmp_path/f"local{i}"
        create_run(path, "eval", "dev")
        write_json(path/"status.json", {"state": "complete", "process_elapsed_seconds": 360.})
        write_eval_measurements(path, [2.] * 100, 350.)
        write_json(path/"resource_metrics.json", {"elapsed_seconds": 350.1})
        write_json(path/"run.json", {**read_json(path/"run.json"), "device": "cpu"})
        write_json(path/"environment.json", {**cpu, "torch_num_threads": 4 + i})
        runs.append(path)
    report = audit_timing_sources([train], runs[:1])
    assert report["environments"]["evaluation"] == item
    with pytest.raises(ValueError, match="different .*environments"):
        audit_timing_sources([train], runs)
    write_json(path/"run.json", {**read_json(path/"run.json"), "device": "cuda"})
    with pytest.raises(ValueError, match="device"):
        audit_timing_sources([train], [path])
    write_json(train/"environment.json", cpu)
    with pytest.raises(ValueError, match="CUDA"):
        audit_timing_sources([train], runs[:1])
