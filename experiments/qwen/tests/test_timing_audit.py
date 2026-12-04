import json

import pytest

from src.data import digest, write_json
from src.timing_audit import audit_timing_sources


def environment(gpu="Fixture GPU",torch_version="2.6.0+cu124",driver="555.55"):
    return {"python":"3.12.3","platform":"Linux-test","torch":torch_version,
            "cuda":"12.4","device":"cuda:0","gpu":gpu,
            "vram_bytes":8_000_000_000,"bf16_supported":True,
            "packages":{"transformers":"4.52.4"},
            "nvidia_smi":f"{gpu}, {driver}, 1000 MHz, 1000 MHz, 8000 MiB"}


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
        "code_tree_sha":"b"*64})
    write_json(folder/"environment.json",environment())
    return cfg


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
    request_seconds=[1.,2.,3.,4.]
    items=evaluation/"eval_items.jsonl"
    items.write_text("".join(json.dumps({"evaluation_request_seconds":value})+"\n"
                                    for value in request_seconds),encoding="utf-8")
    loop_seconds=14.0
    write_json(evaluation/"summary.json",{"draws":4,"evaluation_setup_seconds":10,
        "evaluation_request_timing":{"count":4,"mean_seconds":2.5,"median_seconds":2.5,
            "p95_seconds":3.85,"max_seconds":4.},
        "evaluation_loop_seconds":loop_seconds,
        "evaluation_loop_mean_seconds_per_request":loop_seconds/4})
    write_json(evaluation/"resource_metrics.json",{"elapsed_seconds":14.1})
    write_json(evaluation/"status.json",{"state":"complete"})
    # Training is measured on Colab; evaluation is measured on the local CUDA system.
    local_environment=environment("Local RTX", "2.6.0+cu124", "560.10")
    write_json(evaluation/"environment.json",local_environment)
    batch_root=eval_root/"_batches";batch_root.mkdir()
    write_json(batch_root/"batch-1.json",{"status":"complete","batch_id":"batch-1",
        "arm":"swpl_corr","seed":101,"split":"dev","shard_indices":[0],
        "completed_shards":[0],"config_sha":digest(cfg),"git_commit":"a"*40,
        "code_tree_sha":"b"*64,"environment":local_environment,
        "preparation_seconds":13,"elapsed_seconds":17,"process_elapsed_seconds":30})
    report=audit_timing_sources([train],[evaluation])

    candidates=report["budget_candidates_without_safety_margin"]
    assert candidates["train_step_seconds"]==pytest.approx(1.99)
    assert candidates["eval_draw_seconds"]==pytest.approx(3.85)
    assert candidates["training_job_overhead_seconds"]==6
    assert candidates["evaluation_job_overhead_seconds"]==pytest.approx(15.9)
    assert candidates["job_overhead_seconds"]==pytest.approx(15.9)
    assert report["measurements"]["training_update_samples"]==100
    assert report["environments"]["training"]["gpu"]=="Fixture GPU"
    assert report["environments"]["evaluation"]["gpu"]=="Local RTX"
    assert "may use different environments" in report["environment_note"]
    assert report["measurements"]["evaluation_batch_preparation_max_seconds"]==13
    assert report["measurements"]["evaluation_batch_elapsed_max_seconds"]==17
    assert report["measurements"]["evaluation_process_overhead_max_seconds"]==pytest.approx(15.9)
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
        write_json(evaluation/"status.json",{"state":"complete","process_elapsed_seconds":15.})
        samples=[1.,2.,3.,4.]
        (evaluation/"eval_items.jsonl").write_text("".join(
            json.dumps({"evaluation_request_seconds":value})+"\n" for value in samples),encoding="utf-8")
        write_json(evaluation/"summary.json",{"draws":4,"evaluation_setup_seconds":10,
            "evaluation_request_timing":{"count":4,"mean_seconds":2.5,"median_seconds":2.5,
                "p95_seconds":3.85,"max_seconds":4.},"evaluation_loop_seconds":14.,
            "evaluation_loop_mean_seconds_per_request":3.5})
        write_json(evaluation/"resource_metrics.json",{"elapsed_seconds":14.1})
        if index:
            write_json(evaluation/"environment.json",environment("Other local GPU"))
        eval_runs.append(evaluation)
    with pytest.raises(ValueError,match="evaluation timing sources use different"):
        audit_timing_sources([train],eval_runs)
