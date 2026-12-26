"""Build review-only timing candidates from completed development run artifacts."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np

from .data import digest, read_json, write_json

MIN_GENERATION_REQUESTS = 100


def file_sha(path):
    value=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            value.update(block)
    return value.hexdigest()


def finite_nonnegative(value,name):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


def _environment_identity_from_record(env,label, *, allow_cpu=False):
    packages=env.get("packages",{})
    identity={key:env.get(key) for key in
              ("python","platform","torch","cuda","device","gpu","vram_bytes",
               "gpu_compute_capability","cuda_arch_list","bf16_supported")}
    identity["transformers"]=packages.get("transformers")
    identity["driver_version"]=None
    if allow_cpu and identity["device"] == "cpu":
        keys = ("cpu_capability", "torch_num_threads", "torch_num_interop_threads",
                "mkldnn_available", "mkldnn_enabled")
        identity.update({key: env.get(key) for key in keys})
        parallel = env.get("torch_parallel_info")
        if (any(not isinstance(identity.get(k), str) or not identity[k].strip()
                for k in ("platform", "python", "torch", "transformers", "cpu_capability"))
                or any(type(identity[k]) is not int or identity[k] <= 0
                       for k in ("torch_num_threads", "torch_num_interop_threads"))
                or any(type(identity[k]) is not bool for k in ("mkldnn_available", "mkldnn_enabled"))
                or identity["gpu"] or identity["vram_bytes"] or not isinstance(parallel, str) or not parallel.strip()):
            raise ValueError(f"incomplete or conflicting CPU environment: {label}")
        identity["torch_parallel_info_sha256"] = digest(parallel)
        return identity
    nvidia=env.get("nvidia_smi")
    if isinstance(nvidia,str):
        fields=[field.strip() for field in nvidia.split(",")]
        identity["driver_version"]=fields[1] if len(fields)>1 else None
    if not isinstance(identity["device"],str) or not identity["device"].startswith("cuda") or not identity["gpu"]:
        raise ValueError(f"timing evidence is not from a recorded CUDA GPU: {label}")
    if not identity["driver_version"] or not identity["transformers"]:
        raise ValueError(f"timing evidence lacks driver or Transformers version: {label}")
    return identity


def _environment_identity(path, *, allow_cpu=False):
    return _environment_identity_from_record(read_json(path),path,allow_cpu=allow_cpu)


def _base_run(run_dir,expected_command):
    folder=Path(run_dir)
    run_path=folder/"run.json"
    config_path=folder/"config.json"
    status_path=folder/"status.json"
    for path in (run_path,config_path,status_path):
        if not path.is_file():
            raise ValueError(f"missing run artifact: {path}")
    run=read_json(run_path)
    cfg=read_json(config_path)
    status=read_json(status_path)
    if status.get("state")!="complete" or run.get("command")!=expected_command:
        raise ValueError(f"expected a completed {expected_command} run: {folder}")
    if cfg.get("stage")!="dev" or run.get("config_sha")!=digest(cfg):
        raise ValueError(f"timing evidence must be a valid development run: {folder}")
    if (run.get("arm") not in cfg.get("arms",[]) or run.get("seed") not in cfg.get("seeds",[])):
        raise ValueError(f"run arm/seed falls outside its development config: {folder}")
    if not run.get("git_commit") or not run.get("code_tree_sha"):
        raise ValueError(f"run provenance is incomplete: {folder}")
    environment_path=folder/"environment.json"
    if not environment_path.is_file():
        raise ValueError(f"missing environment record: {environment_path}")
    identity = _environment_identity(environment_path, allow_cpu=expected_command=="eval")
    if (identity["device"]=="cpu" or run.get("device")=="cpu") and run.get("device")!=identity["device"]:
        raise ValueError(f"run device differs from recorded environment: {folder}")
    return folder,run,cfg,identity


def _source_record(folder,files):
    return {"run_dir":str(folder.resolve()),"artifacts":{
        name:{"path":str((folder/name).resolve()),"sha256":file_sha(folder/name)} for name in files}}


def _train_sample(run_dir,min_updates):
    folder,run,cfg,env=_base_run(run_dir,"train")
    if run.get("arm")!="swpl_corr":
        raise ValueError(f"training timing source must use the primary swpl_corr arm: {folder}")
    metrics_path=folder/"resource_metrics.json"
    metrics=read_json(metrics_path)
    timing=metrics.get("timing_components",{})
    samples=timing.get("optimizer_update_checkpoint_seconds_samples")
    updates=timing.get("optimizer_updates")
    if type(updates)is not int or not isinstance(samples,list) or len(samples)!=updates:
        raise ValueError(f"training update timing samples are incomplete: {folder}")
    if updates<min_updates:
        raise ValueError(f"training timing source has fewer than {min_updates} updates: {folder}")
    clean=[finite_nonnegative(value,"optimizer update time") for value in samples]
    if any(value==0 for value in clean):
        raise ValueError(f"training update timing contains zero: {folder}")
    setup=finite_nonnegative(timing.get("setup_seconds_before_training_loop"),"training setup time")
    final_save=finite_nonnegative(timing.get("final_artifact_save_seconds"),
                                  "training final artifact save time")
    return {"samples":clean,"setup_seconds":setup,"updates":updates,"environment":env,
            "final_artifact_save_seconds":final_save,
            "model_config_identity":_model_config_identity(cfg),
            "timing_config_identity":_timing_config_identity(cfg,"training"),
            "commit":run["git_commit"],
            "code_tree_sha":run["code_tree_sha"],
            "source":_source_record(folder,["run.json","config.json","status.json",
                                             "environment.json","resource_metrics.json"])}


def _model_config_identity(cfg):
    model=cfg.get("model",{})
    tokenizer=cfg.get("tokenizer",{})
    return {"model_id":model.get("id"),"model_revision":model.get("revision"),
            "tokenizer_id":tokenizer.get("id"),"tokenizer_revision":tokenizer.get("revision"),
            "dtype":cfg.get("dtype"),"attention_backend":cfg.get("attention_backend"),
            "layer":cfg.get("layer"),"shape":cfg.get("shape"),
            "alpha":cfg.get("alpha"),"copula_dim":cfg.get("copula_dim"),
            "initial_support_fraction":cfg.get("initial_support_fraction"),
            "chunk":cfg.get("chunk"),"recompute":cfg.get("recompute")}


def _timing_config_identity(cfg,kind):
    keys=("alpha","copula_dim","initial_support_fraction","chunk","recompute",
          "max_tokens","max_new_tokens","draws","compute_nll",
          "eval_shards","eval_shards_per_process")
    if kind=="training":
        keys+=("grad_accum","optimizer_backend","lr","weight_decay","grad_clip")
    return {key:cfg.get(key) for key in keys}


def _require_one_environment(items,label):
    first=items[0]["environment"]
    if any(item["environment"]!=first for item in items[1:]):
        raise ValueError(f"{label} timing sources use different GPU/runtime environments")
    return first


def _optional_bytes(value,name):
    if value is None:
        return None
    if type(value)is not int or value<0:
        raise ValueError(f"{name} must be a nonnegative integer byte count or null")
    return value


def _evaluation_memory_measurements(folder,summary,metrics):
    before=summary.get("host_memory_before_model_load")
    if before is not None and not isinstance(before,dict):
        raise ValueError(f"evaluation preload memory snapshot is invalid: {folder}")
    before=before or {}
    before_process=before.get("process") or {}
    if not isinstance(before_process,dict):
        raise ValueError(f"evaluation preload process memory snapshot is invalid: {folder}")
    measured=metrics.get("process_memory") or {}
    if not isinstance(measured,dict):
        raise ValueError(f"evaluation process memory measurement is invalid: {folder}")
    return {"system_available_ram_before_model_load_bytes":_optional_bytes(
                before.get("available_bytes"),"available RAM before model load"),
            "process_rss_before_model_load_bytes":_optional_bytes(
                before_process.get("rss_bytes"),"process RSS before model load"),
            "process_peak_rss_bytes":_optional_bytes(
                measured.get("peak_rss_bytes"),"process peak RSS"),
            "process_memory_source":measured.get("source")}


def _eval_sample(run_dir,min_generation_requests):
    folder,run,cfg,env=_base_run(run_dir,"eval")
    if run.get("split")!="dev":
        raise ValueError(f"evaluation timing source must use the dev split: {folder}")
    summary_path=folder/"summary.json"
    items_path=folder/"eval_items.jsonl"
    metrics_path=folder/"resource_metrics.json"
    summary=read_json(summary_path)
    metrics=read_json(metrics_path)
    default_evaluation_dtype=cfg.get("sft_dtype") if run.get("arm")=="sft" else cfg.get("dtype")
    evaluation_dtype=run.get("evaluation_dtype",default_evaluation_dtype)
    summary_evaluation_dtype=summary.get("evaluation_dtype",default_evaluation_dtype)
    evaluation_base_sha=summary.get("evaluation_base_sha",summary.get("base_sha"))
    if (evaluation_dtype not in {"float32","bfloat16"}
            or summary_evaluation_dtype!=evaluation_dtype
            or not isinstance(evaluation_base_sha,str)
            or len(evaluation_base_sha)!=64):
        raise ValueError(f"evaluation precision/base provenance is incomplete: {folder}")
    if cfg.get("stage")=="confirm" and evaluation_dtype!=default_evaluation_dtype:
        raise ValueError(f"confirmation evaluation precision differs from its fixed config: {folder}")
    status=read_json(folder/"status.json")
    batch_path=None
    batch_preparation_seconds=0.0
    batch_elapsed_seconds=0.0
    batch_process_elapsed_seconds=0.0
    batch_child_sources=[]
    if run.get("eval_batch_id"):
        batch_path=folder.parent/"_batches"/f"{run['eval_batch_id']}.json"
        if not batch_path.is_file():
            raise ValueError(f"missing evaluation batch manifest: {batch_path}")
        batch=read_json(batch_path)
        if (batch.get("status")!="complete" or batch.get("batch_id")!=run["eval_batch_id"]
                or batch.get("arm")!=run.get("arm") or batch.get("seed")!=run.get("seed")
                or batch.get("split")!="dev" or run.get("shard_index") not in batch.get("shard_indices",[])
                or run.get("shard_index") not in batch.get("completed_shards",[])
                or batch.get("config_sha")!=run.get("config_sha")
                or batch.get("git_commit")!=run.get("git_commit")
                or batch.get("code_tree_sha")!=run.get("code_tree_sha")
                or batch.get("evaluation_dtype",evaluation_dtype)!=evaluation_dtype
                or batch.get("evaluation_base_sha",summary.get("evaluation_base_sha",
                                                                summary.get("base_sha")))!=evaluation_base_sha):
            raise ValueError(f"evaluation batch manifest does not match its completed dev shard: {batch_path}")
        batch_environment=_environment_identity_from_record(batch.get("environment",{}),batch_path,allow_cpu=True)
        if batch_environment!=env:
            raise ValueError(f"evaluation batch/shard environments differ: {batch_path}")
        batch_preparation_seconds=finite_nonnegative(
            batch.get("preparation_seconds"),"evaluation batch preparation time")
        batch_elapsed_seconds=finite_nonnegative(batch.get("elapsed_seconds"),"evaluation batch elapsed time")
        if batch_elapsed_seconds+1e-9<batch_preparation_seconds:
            raise ValueError(f"evaluation batch elapsed time is shorter than preparation: {batch_path}")
        batch_process_elapsed_seconds=finite_nonnegative(
            batch.get("process_elapsed_seconds"),"evaluation batch process time")
        indices=batch.get("shard_indices",[])
        if (not isinstance(indices,list) or not indices or any(type(index)is not int for index in indices)
                or len(set(indices))!=len(indices)
                or set(indices)!=set(batch.get("completed_shards",[]))):
            raise ValueError(f"evaluation batch manifest has incomplete shard status: {batch_path}")
        child_loop_seconds=0.0
        for index in indices:
            name=(f"{run['arm']}_{run['seed']}" if cfg.get("eval_shards",1)==1
                  else f"{run['arm']}_{run['seed']}_shard{index:03d}")
            child=folder.parent/name
            for filename in ("run.json","status.json","resource_metrics.json"):
                if not (child/filename).is_file():
                    raise ValueError(f"missing evaluation batch child artifact: {child/filename}")
            child_run=read_json(child/"run.json")
            child_status=read_json(child/"status.json")
            child_metrics=read_json(child/"resource_metrics.json")
            if (child_status.get("state")!="complete" or child_run.get("command")!="eval"
                    or child_run.get("eval_batch_id")!=run.get("eval_batch_id")
                    or child_run.get("arm")!=run.get("arm") or child_run.get("seed")!=run.get("seed")
                    or child_run.get("split")!="dev" or child_run.get("shard_index")!=index
                    or child_run.get("config_sha")!=run.get("config_sha")
                    or child_run.get("git_commit")!=run.get("git_commit")
                    or child_run.get("code_tree_sha")!=run.get("code_tree_sha")
                    or child_run.get("eval_shards")!=cfg.get("eval_shards",1)):
                raise ValueError(f"evaluation batch child artifact mismatch: {child}")
            child_loop_seconds+=finite_nonnegative(child_metrics.get("elapsed_seconds"),
                                                   "evaluation shard loop time")
            batch_child_sources.append({"run_dir":str(child.resolve()),"artifacts":{
                filename:{"path":str((child/filename).resolve()),"sha256":file_sha(child/filename)}
                for filename in ("run.json","status.json","resource_metrics.json")}})
        if batch_process_elapsed_seconds+1.0<batch_elapsed_seconds:
            raise ValueError(f"batch/process elapsed clocks disagree unexpectedly: {batch_path}")
        process_overhead=batch_process_elapsed_seconds-child_loop_seconds
    else:
        process_elapsed_seconds=finite_nonnegative(status.get("process_elapsed_seconds"),
                                                   "evaluation process time")
        process_overhead=process_elapsed_seconds-finite_nonnegative(
            metrics.get("elapsed_seconds"),"evaluation loop time")
        if process_elapsed_seconds+1.0<finite_nonnegative(
                metrics.get("elapsed_seconds"),"evaluation loop time"):
            raise ValueError(f"unbatched process/loop clocks disagree unexpectedly: {folder}")
    if process_overhead < -1e-6:
        raise ValueError(f"evaluation process time is shorter than its measured evaluation work: {folder}")
    process_overhead=max(0.0,process_overhead)
    draws=summary.get("draws")
    timing=summary.get("evaluation_request_timing",{})
    if type(draws)is not int or draws<1 or timing.get("count")!=draws:
        raise ValueError(f"evaluation timing summary has inconsistent draw count: {folder}")
    samples=[]
    generated_samples=[]
    length_failures=0
    with items_path.open("r",encoding="utf-8") as stream:
        for line_number,line in enumerate(stream,1):
            try:
                row=json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid evaluation record at {items_path}:{line_number}") from exc
            elapsed=finite_nonnegative(row.get("evaluation_request_seconds"),
                                       "evaluation request time")
            failed=row.get("length_failure")
            fits=row.get("request_fits")
            prompt_tokens=row.get("prompt_tokens")
            forward_calls=row.get("generation_forward_calls")
            if (type(failed)is not bool or type(fits)is not bool or failed==fits
                    or type(prompt_tokens)is not int or prompt_tokens<1
                    or type(forward_calls)is not int or forward_calls<0
                    or (failed and forward_calls!=0) or (not failed and forward_calls<1)):
                raise ValueError(f"evaluation record lacks valid generation-eligibility evidence: {items_path}:{line_number}")
            samples.append(elapsed)
            if failed:
                length_failures+=1
            else:
                finite_nonnegative(row.get("generation_seconds"),"generation time")
                generated_samples.append(elapsed)
    if len(samples)!=draws:
        raise ValueError(f"evaluation request records do not match summary draw count: {folder}")
    if not generated_samples:
        raise ValueError(f"evaluation timing run contains no length-eligible generation requests: {folder}")
    if len(generated_samples)<min_generation_requests:
        raise ValueError(f"evaluation timing run has fewer than {min_generation_requests} generated requests: {folder}")
    reported_failures=summary.get("length_failures")
    reported_generations=summary.get("generation_request_count")
    if (type(reported_failures)is not int or reported_failures<0
            or reported_failures!=length_failures
            or type(reported_generations)is not int or reported_generations<1
            or reported_generations!=len(generated_samples)):
        raise ValueError(f"evaluation generation counts do not match raw request records: {folder}")
    generation_timing=summary.get("generation_request_timing",{})
    if not isinstance(generation_timing,dict) or generation_timing.get("count")!=len(generated_samples):
        raise ValueError(f"generation timing summary has inconsistent request count: {folder}")
    all_calculated={"mean_seconds":float(np.mean(samples)),
                    "median_seconds":float(np.median(samples)),
                    "p95_seconds":float(np.quantile(samples,.95)),
                    "max_seconds":max(samples)}
    for key,value in all_calculated.items():
        reported=finite_nonnegative(timing.get(key),f"evaluation {key}")
        if not math.isclose(value,reported,rel_tol=1e-9,abs_tol=1e-12):
            raise ValueError(f"evaluation request timing {key} does not match raw samples: {folder}")
    generated_calculated={"mean_seconds":float(np.mean(generated_samples)),
                          "median_seconds":float(np.median(generated_samples)),
                          "p95_seconds":float(np.quantile(generated_samples,.95)),
                          "max_seconds":max(generated_samples)}
    for key,value in generated_calculated.items():
        reported=finite_nonnegative(generation_timing.get(key),f"generated evaluation {key}")
        if not math.isclose(value,reported,rel_tol=1e-9,abs_tol=1e-12):
            raise ValueError(f"generated evaluation timing {key} does not match raw request records: {folder}")
    p95=generated_calculated["p95_seconds"]
    request_max=generated_calculated["max_seconds"]
    setup=finite_nonnegative(summary.get("evaluation_setup_seconds"),"evaluation setup time")
    resource_seconds=finite_nonnegative(metrics.get("elapsed_seconds"),"evaluation loop time")
    loop_seconds=finite_nonnegative(summary.get("evaluation_loop_seconds"),"evaluation loop time")
    loop_mean=finite_nonnegative(summary.get("evaluation_loop_mean_seconds_per_generation_request"),
                                  "evaluation loop mean per generated request")
    expected_loop_mean=loop_seconds/len(generated_samples)
    if not math.isclose(loop_mean,expected_loop_mean,rel_tol=1e-9,abs_tol=1e-12):
        raise ValueError(f"evaluation loop mean per generated request does not match loop time: {folder}")
    all_request_loop_mean=finite_nonnegative(summary.get("evaluation_loop_mean_seconds_per_request"),
                                              "evaluation loop mean per request")
    if not math.isclose(all_request_loop_mean,loop_seconds/draws,rel_tol=1e-9,abs_tol=1e-12):
        raise ValueError(f"evaluation loop mean per request does not match loop time: {folder}")
    if resource_seconds+1e-9<loop_seconds:
        raise ValueError(f"evaluation resource elapsed is shorter than its loop timer: {folder}")
    source=_source_record(folder,["run.json","config.json","status.json",
                                  "environment.json","summary.json",
                                  "resource_metrics.json","eval_items.jsonl"])
    memory=_evaluation_memory_measurements(folder,summary,metrics)
    if batch_path is not None:
        source["batch_manifest"]={"path":str(batch_path.resolve()),"sha256":file_sha(batch_path)}
        source["batch_children"]=batch_child_sources
    return {"p95_seconds":p95,"loop_mean_seconds":loop_mean,
            "max_request_seconds":request_max,"setup_seconds":setup,
            "resource_elapsed_seconds":resource_seconds,"draws":draws,
            "generation_requests":len(generated_samples),"length_failures":length_failures,
            "process_overhead_seconds":process_overhead,
            "process_elapsed_seconds":(batch_process_elapsed_seconds if batch_path is not None
                                        else process_elapsed_seconds),
            "batch_preparation_seconds":batch_preparation_seconds,
            "batch_elapsed_seconds":batch_elapsed_seconds,
            "resource_memory":memory,
            "environment":env,"model_config_identity":_model_config_identity(cfg),
            "evaluation_base_sha":evaluation_base_sha,
            "timing_config_identity":{**_timing_config_identity(cfg,"evaluation"),
                                      "evaluation_dtype":evaluation_dtype},
            "commit":run["git_commit"],"code_tree_sha":run["code_tree_sha"],
            "source":source}


def audit_timing_sources(train_runs,eval_runs,min_updates=100,
                         min_generation_requests=MIN_GENERATION_REQUESTS):
    if not train_runs or not eval_runs:
        raise ValueError("at least one completed development train and eval run are required")
    if type(min_updates)is not int or min_updates<1:
        raise ValueError("min_updates must be positive")
    if type(min_generation_requests)is not int or min_generation_requests<1:
        raise ValueError("min_generation_requests must be positive")
    train=[_train_sample(path,min_updates) for path in train_runs]
    evaluations=[_eval_sample(path,min_generation_requests) for path in eval_runs]
    all_sources=train+evaluations
    train_environment=_require_one_environment(train,"training")
    eval_environment=_require_one_environment(evaluations,"evaluation")
    model_config0=all_sources[0]["model_config_identity"]
    commit0=all_sources[0]["commit"]
    code0=all_sources[0]["code_tree_sha"]
    for item in all_sources[1:]:
        if item["model_config_identity"]!=model_config0:
            raise ValueError("timing sources use different model/dtype/attention configurations")
        if item["commit"]!=commit0 or item["code_tree_sha"]!=code0:
            raise ValueError("timing sources use different code revisions")
    for group,label in ((train,"training"),(evaluations,"evaluation")):
        if any(item["timing_config_identity"]!=group[0]["timing_config_identity"]
               for item in group[1:]):
            raise ValueError(f"{label} timing sources use different runtime configuration")
    if len({item["evaluation_base_sha"] for item in evaluations})!=1:
        raise ValueError("evaluation timing sources use different effective base fingerprints")
    train_candidate=max(value for item in train for value in item["samples"])
    eval_candidate=max(max(item["p95_seconds"],item["loop_mean_seconds"])
                       for item in evaluations)
    training_overhead=max(item["setup_seconds"]+item["final_artifact_save_seconds"] for item in train)
    evaluation_overhead=max(item["process_overhead_seconds"] for item in evaluations)
    overhead_candidate=max(training_overhead,evaluation_overhead)
    known_peak_rss=[item["resource_memory"]["process_peak_rss_bytes"] for item in evaluations
                    if item["resource_memory"]["process_peak_rss_bytes"] is not None]
    known_available_ram=[item["resource_memory"]["system_available_ram_before_model_load_bytes"]
                         for item in evaluations
                         if item["resource_memory"]["system_available_ram_before_model_load_bytes"] is not None]
    return {"schema":3,"scope":"development timing only; reads run artifacts, not model/data/test files",
            "environment_note":"training sources must match one another and evaluation sources must match one another; Colab training and local evaluation may use different environments",
            "evaluation_timing_note":"request p95/max use only length-eligible requests that actually generated; loop mean divides the complete measured loop (including length failures and JSONL writes) by generated requests, conservatively retaining overhead",
            "overhead_definition":"evaluation process_elapsed_seconds minus the sum of completed shard resource_metrics.elapsed_seconds; includes startup, preparation, batch/shard orchestration and finalization outside measured shard loops",
            "environments":{"training":train_environment,"evaluation":eval_environment},
            "model_config_identity":model_config0,
            "minimum_evaluation_generation_requests_per_source":min_generation_requests,
            "timing_config_identities":{"training":train[0]["timing_config_identity"],
                                        "evaluation":evaluations[0]["timing_config_identity"]},
            "code":{"git_commit":commit0,"code_tree_sha":code0},
            "sources":{"training":[item["source"] for item in train],
                       "evaluation":[item["source"] for item in evaluations]},
            "measurements":{"training_update_samples":sum(item["updates"] for item in train),
                "training_update_samples_min_per_source":min(item["updates"] for item in train),
                "training_update_sample_max_seconds":train_candidate,
                "training_setup_max_seconds":max(item["setup_seconds"] for item in train),
                "training_final_artifact_save_max_seconds":max(
                    item["final_artifact_save_seconds"] for item in train),
                "evaluation_draws":sum(item["draws"] for item in evaluations),
                "evaluation_generation_requests":sum(item["generation_requests"] for item in evaluations),
                "evaluation_length_failures":sum(item["length_failures"] for item in evaluations),
                "evaluation_request_p95_max_seconds":max(item["p95_seconds"] for item in evaluations),
                "evaluation_loop_mean_max_seconds":max(item["loop_mean_seconds"] for item in evaluations),
                "evaluation_request_max_seconds":max(item["max_request_seconds"] for item in evaluations),
                "evaluation_setup_max_seconds":max(item["setup_seconds"] for item in evaluations),
                "evaluation_process_overhead_max_seconds":evaluation_overhead,
                "evaluation_batch_preparation_max_seconds":max(
                    item["batch_preparation_seconds"] for item in evaluations),
                "evaluation_batch_elapsed_max_seconds":max(
                    item["batch_elapsed_seconds"] for item in evaluations),
                "evaluation_process_peak_rss_max_bytes":max(known_peak_rss) if known_peak_rss else None,
                "evaluation_process_peak_rss_source_count":len(known_peak_rss),
                "evaluation_system_available_ram_before_model_load_min_bytes":(
                    min(known_available_ram) if known_available_ram else None)},
            "resource_measurements":{"evaluation_sources":[
                {"source":item["source"],"environment":item["environment"],
                 **item["resource_memory"]} for item in evaluations]},
            "budget_candidates_without_safety_margin":{"train_step_seconds":train_candidate,
                "eval_draw_seconds":eval_candidate,"training_job_overhead_seconds":training_overhead,
                "evaluation_job_overhead_seconds":evaluation_overhead,
                "job_overhead_seconds":overhead_candidate},
            "review":{"required":True,"add_runtime_and_storage_margin":True,
                       "confirmation_timing_source_example":{"path":"<report_path>",
                           "report_sha256":"<report_sha256>"},
                       "not_an_approval_or_provider_quote":True}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-run",action="append",required=True,
                        help="completed primary development training run directory; repeatable")
    parser.add_argument("--eval-run",action="append",required=True,
                        help="completed development evaluation run directory; repeatable")
    parser.add_argument("--min-updates",type=int,default=100)
    parser.add_argument("--min-generation-requests",type=int,default=MIN_GENERATION_REQUESTS)
    parser.add_argument("--out")
    args=parser.parse_args()
    report=audit_timing_sources(args.train_run,args.eval_run,args.min_updates,
                                args.min_generation_requests)
    report["report_sha256_scope"]="canonical report JSON before adding report_sha256"
    canonical=json.dumps(report,ensure_ascii=False,sort_keys=True,separators=(",",":"))
    report["report_sha256"]=hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if args.out:
        write_json(args.out,report)
    print(json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True))


if __name__=="__main__":
    main()
