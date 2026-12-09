"""Pure helpers for the pre-training performance profile."""
import hashlib
import math
import random
import re
import statistics
from pathlib import Path

import torch

from .data import digest, read_json


COMPUTE_VARIANTS = (
    (65536, True),
    (32768, True),
    (131072, True),
    (65536, False),
)
OPTIMIZER_BACKENDS = ("default", "fused")
ATTENTION_BACKENDS = ("sdpa", "eager")
PROFILE_VARIANTS = tuple(
    (chunk, recompute, backend, attention)
    for chunk, recompute in COMPUTE_VARIANTS
    for backend in OPTIMIZER_BACKENDS
    for attention in ATTENTION_BACKENDS
)
PROFILE_CONFIG_KEYS=("model","tokenizer","layer","shape","dtype","alpha","copula_dim",
    "initial_support_fraction","chunk","recompute","lr","weight_decay","grad_clip",
    "grad_accum","max_tokens","optimizer_backend","attention_backend")
PROFILE_SCHEMA=6
PROFILE_SAMPLING_METHOD="length_stratified_full_sequence_v1"
PROFILE_SELECTION_RULE="paired_gain_exceeds_reference_spread_v1"
PROFILE_MAX_RESERVED_FRACTION=0.90


def sample_length_stratified_indices(lengths, count, seed):
    """Sample one train row per equal-rank sequence-length stratum."""
    if type(count) is not int or count < 1 or count > len(lengths):
        raise ValueError("profile sample count must be within the eligible row count")
    if type(seed) is not int:
        raise ValueError("profile sample seed must be an integer")
    if any(type(length) is not int or length < 1 for length in lengths):
        raise ValueError("profile sequence lengths must be positive integers")
    ordered=sorted(range(len(lengths)),key=lambda index:(lengths[index],index))
    rng=random.Random(seed)
    selected=[]
    for stratum in range(count):
        start=stratum*len(ordered)//count
        stop=(stratum+1)*len(ordered)//count
        selected.append(ordered[rng.randrange(start,stop)])
    rng.shuffle(selected)
    return selected


def profile_config_record(config):
    """Capture settings needed to validate the F1/profile pair and training shape."""
    return {key:config.get(key) for key in PROFILE_CONFIG_KEYS}


def profile_order(repeat):
    """Keep the reference in a middle slot and reverse candidate order."""
    if repeat not in (0, 1):
        raise ValueError("profile repeat must be 0 or 1")
    reference=(65536,True,"default","sdpa")
    others=[variant for variant in PROFILE_VARIANTS if variant!=reference]
    if repeat==0:
        midpoint=len(others)//2
        return others[:midpoint]+[reference]+others[midpoint:]
    others.reverse()
    midpoint=(len(others)+1)//2
    return others[:midpoint]+[reference]+others[midpoint:]


def summarize_profile_variants(variants):
    """Summarize timings and memory without ranking or selecting candidates."""
    summary=[]
    reference={(item.get("repeat")):item for item in variants
               if item.get("ok") and item.get("phase")=="measured_update"
               and (item.get("chunk"),item.get("recompute"),item.get("optimizer_backend"),
                    item.get("attention_backend"))
                   ==(65536,True,"default","sdpa")}
    for chunk,recompute,optimizer_backend,attention_backend in PROFILE_VARIANTS:
        records=[item for item in variants
                 if (item.get("chunk"),item.get("recompute"),item.get("optimizer_backend"),
                     item.get("attention_backend"))
                    ==(chunk,recompute,optimizer_backend,attention_backend)]
        measured=sorted((item for item in records if item.get("ok")
                         and item.get("phase")=="measured_update"),
                        key=lambda item:item["repeat"])
        times=[item["elapsed_seconds"] for item in measured]
        median=statistics.median(times) if times else None
        paired=[]
        for item in measured:
            baseline=reference.get(item["repeat"])
            if baseline is not None and item["elapsed_seconds"]>0:
                paired.append({"repeat":item["repeat"],
                    "reference_over_candidate_seconds":baseline["elapsed_seconds"]/item["elapsed_seconds"],
                    "update_difference_from_reference":item.get("update_difference_from_reference")})
        summary.append({"chunk":chunk,"recompute":recompute,
            "optimizer_backend":optimizer_backend,
            "attention_backend":attention_backend,
            "successful_updates":len(measured),
            "failures":[{"repeat":item.get("repeat"),"phase":item.get("phase"),
                "oom":item.get("oom",False),"error_type":item.get("error_type"),
                "error":item.get("error")} for item in records if not item.get("ok")],
            "elapsed_seconds":{"samples":times,"median":median,
                "min":min(times) if times else None,"max":max(times) if times else None,
                "range_over_median":((max(times)-min(times))/median if len(times)>1 and median else None)},
            "peak_cuda_allocated_bytes_max":max((item["peak_cuda_allocated_bytes"] for item in measured),default=None),
            "peak_cuda_reserved_bytes_max":max((item["peak_cuda_reserved_bytes"] for item in measured),default=None),
            "repeat_update_differences":[{"repeat":item["repeat"],
                **item["repeat_update_difference"]} for item in measured
                if item.get("repeat_update_difference")],
            "paired_reference":paired})
    return summary


def profile_selection_evidence(results, selected):
    """Return the fixed paired timing and VRAM evidence for a reviewed choice."""
    reference=(65536,True,"default","sdpa")
    selected=(selected["selected_chunk"],selected["selected_recompute"],
              selected["selected_optimizer_backend"],selected["selected_attention_backend"])
    by_variant={(item.get("chunk"),item.get("recompute"),item.get("optimizer_backend"),
                 item.get("attention_backend")):item for item in results.get("summary",[])}
    baseline=by_variant.get(reference)
    candidate=by_variant.get(selected)
    if baseline is None or candidate is None:
        raise ValueError("profile selection evidence lacks baseline or selected candidate summary")
    spread=baseline.get("elapsed_seconds",{}).get("range_over_median")
    if type(spread) not in (int,float) or not math.isfinite(spread) or spread<0:
        raise ValueError("profile reference repeat spread is invalid")
    speedups=[item.get("reference_over_candidate_seconds")
              for item in candidate.get("paired_reference",[])]
    peak=candidate.get("peak_cuda_reserved_bytes_max")
    total=results.get("profile_inputs",{}).get("total_vram_bytes")
    if len(speedups)!=2 or any(type(value) not in (int,float) or not math.isfinite(value) or value<=0
                               for value in speedups):
        raise ValueError("profile selection requires two paired timing ratios")
    if type(peak) is not int or peak<=0 or type(total) is not int or total<=0:
        raise ValueError("profile selection lacks valid peak reserved VRAM or total device VRAM")
    return {"paired_speedups_reference_over_candidate":speedups,
            "minimum_paired_speedup":min(speedups),
            "reference_range_over_median":spread,
            "required_speedup_strictly_greater_than":1.0+spread,
            "peak_cuda_reserved_bytes_max":peak,
            "total_vram_bytes":total,
            "peak_reserved_fraction":peak/total,
            "maximum_peak_reserved_fraction":PROFILE_MAX_RESERVED_FRACTION}


def validate_profile_decision(results, decision):
    """Require complete, manually reviewed profile evidence before model training."""
    if results.get("schema") != PROFILE_SCHEMA:
        raise ValueError("unsupported profile result schema")
    if results.get("status") not in {"complete","complete_with_failures"}:
        raise ValueError("profile is not complete")
    provenance=results.get("provenance")
    if not isinstance(provenance,dict) or any(not provenance.get(key) for key in
            ("git_commit","code_tree_sha","training_code_sha","config_sha","seed")):
        raise ValueError("profile is missing commit, code, config, or seed provenance")
    if not re.fullmatch(r"[0-9a-f]{40}",provenance["git_commit"]):
        raise ValueError("profile commit is not a full Git SHA")
    if any(not re.fullmatch(r"[0-9a-f]{64}",provenance[key])
           for key in ("code_tree_sha","training_code_sha","config_sha")):
        raise ValueError("profile provenance contains an invalid SHA-256")
    if type(provenance["seed"]) is not int:
        raise ValueError("profile seed provenance is invalid")
    if not isinstance(results.get("profile_config"),dict):
        raise ValueError("profile is missing the settings used for its compute comparison")
    recorded_config=results["profile_config"]
    if recorded_config.get("chunk")!=65536 or recorded_config.get("recompute") is not True:
        raise ValueError("profile reference chunk/recompute settings are missing or invalid")
    if recorded_config.get("optimizer_backend")!="default":
        raise ValueError("profile reference configuration must use the default AdamW backend")
    if recorded_config.get("attention_backend")!="sdpa":
        raise ValueError("profile reference configuration must use SDPA attention")
    profile_inputs=results.get("profile_inputs")
    expected_orders={str(repeat):[list(item) for item in profile_order(repeat)]
                     for repeat in (0,1)}
    if not isinstance(profile_inputs,dict) or profile_inputs.get("measured_candidate_order")!=expected_orders:
        raise ValueError("profile is missing its predeclared candidate-order record")
    if profile_inputs.get("sampling_method")!=PROFILE_SAMPLING_METHOD:
        raise ValueError("profile input sampling method is missing or unsupported")
    if type(profile_inputs.get("total_vram_bytes")) is not int or profile_inputs["total_vram_bytes"]<=0:
        raise ValueError("profile lacks valid total device VRAM")
    cache_examples=profile_inputs.get("prompt_condition_cache_examples")
    if type(cache_examples) is not int or cache_examples < 1:
        raise ValueError("profile lacks an eligible input cache count")
    if (profile_inputs.get("device_staged_token_examples")!=cache_examples
            or profile_inputs.get("device_token_buffer_count")!=3):
        raise ValueError("profile token cache is not fully staged in three buffers")
    for key in ("device_staged_token_bytes","prompt_condition_cache_bytes"):
        if type(profile_inputs.get(key)) is not int or profile_inputs[key] <= 0:
            raise ValueError("profile lacks resident input cache byte counts")
    stage_seconds=profile_inputs.get("device_token_stage_seconds")
    if type(stage_seconds) not in (int,float) or not math.isfinite(stage_seconds) or stage_seconds < 0:
        raise ValueError("profile lacks a valid token cache staging duration")
    batch_size=profile_inputs.get("prompt_condition_batch_size")
    lookup_batches=profile_inputs.get("prompt_condition_lookup_batches")
    if (type(batch_size) is not int or batch_size < 1 or type(lookup_batches) is not int
            or lookup_batches != math.ceil(cache_examples/batch_size)):
        raise ValueError("profile prompt condition cache batch accounting is invalid")
    variants = results.get("variants")
    if results.get("summary") != summarize_profile_variants(variants):
        raise ValueError("profile summary does not match raw variant measurements")
    expected = {(chunk, recompute, backend, attention, repeat)
                for chunk, recompute, backend, attention in PROFILE_VARIANTS for repeat in (0, 1)}
    outcomes={}
    for item in variants:
        if item.get("phase")=="measurement_saved":
            raise ValueError("profile contains an interrupted measurement before controller hashing")
        if item.get("phase") == "warmup" or item.get("repeat",-1)<0:
            continue
        key=(item.get("chunk"),item.get("recompute"),item.get("optimizer_backend"),
             item.get("attention_backend"),item.get("repeat"))
        outcomes.setdefault(key,[]).append(item)
    if set(outcomes)!=expected or any(len(items)!=1 for items in outcomes.values()):
        raise ValueError("profile must record one outcome for every candidate and repeat")
    has_failures=any(not items[0].get("ok") for items in outcomes.values())
    if (results.get("status")=="complete") == has_failures:
        raise ValueError("profile terminal status does not match candidate outcomes")
    for item in variants:
        if item.get("phase") in {"warmup","skipped_after_warmup"} or not item.get("ok"):
            continue
        if item.get("oom") or item.get("error"):
            raise ValueError("successful profile measurement contains a failure marker")
        if not all(type(item.get(key)) in (int, float) and math.isfinite(item[key]) and item[key] > 0
                   for key in ("elapsed_seconds", "peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes")):
            raise ValueError("profile measurement lacks valid timing or memory evidence")
        if not all(isinstance(item.get(key), str) and len(item[key]) == 64
                   for key in ("initial_controller_sha", "updated_controller_sha")):
            raise ValueError("profile measurement lacks controller state hashes")
        if type(item.get("gradient_norm")) not in (int,float) or not math.isfinite(item["gradient_norm"]):
            raise ValueError("profile measurement lacks a finite gradient norm")
        if type(item.get("loss_mean_diagnostic_only")) not in (int,float) or not math.isfinite(item["loss_mean_diagnostic_only"]):
            raise ValueError("profile measurement lacks a finite diagnostic loss")
        if item.get("train_micro_forwards") != recorded_config.get("grad_accum"):
            raise ValueError("profile measurement micro-forward count differs from its recorded config")
        key=(item["chunk"],item["recompute"],item["optimizer_backend"],
             item["attention_backend"],item["repeat"])
        prior=outcomes.get((item["chunk"],item["recompute"],item["optimizer_backend"],
                            item["attention_backend"],0),[{}])[0]
        if item.get("repeat")==1 and prior.get("ok"):
            diff=item.get("repeat_update_difference")
            if not isinstance(diff,dict) or not all(type(diff.get(key)) in (int,float) and math.isfinite(diff[key])
                    for key in ("max_abs","rms")):
                raise ValueError("profile repeat-to-repeat update difference is missing")
        baseline=item.get("update_difference_from_reference")
        if not isinstance(baseline,dict) or not all(type(baseline.get(key)) in (int,float) and math.isfinite(baseline[key])
                for key in ("max_abs","rms")):
            raise ValueError("profile update difference from paired baseline is missing")
    measured = [item for item in variants if item.get("ok")]
    groups = {}
    for item in measured:
        groups.setdefault((item["chunk"], item["recompute"], item["optimizer_backend"],
                           item["attention_backend"]), []).append(item)
    if any(len(items) > 2 or (len(items) == 2 and
           len({x.get("initial_controller_sha") for x in items}) != 1)
           for items in groups.values()):
        raise ValueError("profile variants contain duplicate updates or mismatched initial controller states")
    successful_keys={(key[0],key[1],key[2],key[3]) for key,items in outcomes.items() if items[0].get("ok")}
    if len(groups.get((65536,True,"default","sdpa"),[]))!=2:
        raise ValueError("profile candidate outcomes are incomplete")
    if not isinstance(decision, dict) or decision.get("selected_chunk") not in {32768, 65536, 131072}:
        raise ValueError("profile decision must select a measured chunk size")
    if type(decision.get("selected_recompute")) is not bool:
        raise ValueError("profile decision must select recompute explicitly")
    if decision.get("selected_optimizer_backend") not in OPTIMIZER_BACKENDS:
        raise ValueError("profile decision must select a measured AdamW backend")
    if decision.get("selected_attention_backend") not in ATTENTION_BACKENDS:
        raise ValueError("profile decision must select a measured attention backend")
    selected=(decision["selected_chunk"],decision["selected_recompute"],
              decision["selected_optimizer_backend"],decision["selected_attention_backend"])
    if selected not in PROFILE_VARIANTS:
        raise ValueError("profile decision selects a compute/backend combination that was not measured")
    if selected not in successful_keys or sum(1 for item in measured
            if (item["chunk"],item["recompute"],item["optimizer_backend"],
                item["attention_backend"])==selected)!=2:
        raise ValueError("profile decision must select a candidate with two successful measured updates")
    if not str(decision.get("rationale", "")).strip():
        raise ValueError("profile decision requires a written rationale")
    if decision.get("selection_rule")!=PROFILE_SELECTION_RULE:
        raise ValueError("profile decision must use the predeclared selection rule")
    evidence=profile_selection_evidence(results,decision)
    if decision.get("selection_evidence")!=evidence:
        raise ValueError("profile decision selection evidence does not match measured results")
    if evidence["peak_reserved_fraction"]>PROFILE_MAX_RESERVED_FRACTION:
        raise ValueError("selected profile candidate exceeds the 90% reserved-VRAM ceiling")
    review=decision.get("numerical_review")
    if (not isinstance(review,dict) or review.get("status") not in {"acceptable","uncertain"}
            or not isinstance(review.get("rationale"),str) or not review["rationale"].strip()):
        raise ValueError("profile decision requires a written numerical review")
    reference=(65536,True,"default","sdpa")
    if selected!=reference:
        if evidence["minimum_paired_speedup"]<=evidence["required_speedup_strictly_greater_than"]:
            raise ValueError("non-reference profile must beat reference repeat spread in both paired measurements")
        if review["status"]!="acceptable":
            raise ValueError("non-reference profile requires an acceptable numerical review")
    if decision.get("profile_results_sha256") != digest(results):
        raise ValueError("profile decision does not bind to these results")
    if decision.get("reviewed_commit") != provenance.get("git_commit"):
        raise ValueError("profile decision must cite the profiled checkout")
    return decision


def controller_sha(state):
    """Stable digest of a controller state dict without serializing a file."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def controller_difference(reference, candidate):
    """Report numeric update differences; never auto-select a profile variant."""
    if reference.keys() != candidate.keys():
        raise ValueError("controller state keys differ")
    maximum = torch.zeros((), dtype=torch.float64)
    squared = torch.zeros((), dtype=torch.float64)
    count = 0
    for name in sorted(reference):
        left = reference[name].detach().cpu().double()
        right = candidate[name].detach().cpu().double()
        if left.shape != right.shape:
            raise ValueError(f"controller state shape differs for {name}")
        delta = left - right
        maximum = torch.maximum(maximum, delta.abs().max())
        squared += delta.square().sum()
        count += delta.numel()
    return {"max_abs": maximum.item(), "rms": torch.sqrt(squared / count).item(),
            "numel": count}


def validate_f1_artifacts(folder, profile_config, commit, code_sha, seed):
    """Require a completed matching F1 smoke artifact before profile compute."""
    folder = Path(folder)
    run = read_json(folder / "run.json")
    config = read_json(folder / "config.json")
    status = read_json(folder / "status.json")
    environment = read_json(folder / "environment.json")
    summary = read_json(folder / "summary.json")
    if status.get("state") != "complete" or run.get("command") != "smoke":
        raise ValueError("profile requires a completed F1 smoke run")
    if config.get("stage") != "smoke" or run.get("config_sha") != digest(config):
        raise ValueError("F1 smoke configuration provenance is invalid")
    if run.get("seed") != seed:
        raise ValueError("F1 smoke seed differs from profile seed")
    if run.get("git_commit") != commit or run.get("code_tree_sha") != code_sha:
        raise ValueError("F1 smoke code provenance differs from profile checkout")
    for key in ("model", "tokenizer", "layer", "shape", "dtype", "alpha",
                "copula_dim", "chunk", "recompute", "optimizer_backend", "attention_backend",
                "initial_support_fraction"):
        if config.get(key) != profile_config.get(key):
            raise ValueError(f"F1 smoke {key} differs from profile configuration")
    cache = summary.get("cache_logits") or {}
    traces=summary.get("generation_weight_trace") or {}
    for mode in ("cached","uncached"):
        trace=traces.get(mode) or {}
        if (trace.get("bind_count_delta")!=1 or trace.get("forward_calls",0)<2
                or trace.get("unique_effective_weight_objects")!=1
                or trace.get("same_effective_weight_every_forward") is not True):
            raise ValueError(f"F1 smoke {mode} generation lacks fixed-weight forward trace")
    stats = summary.get("stats") or {}
    rounding = summary.get("rounding_audit") or {}
    if not all(summary.get(key) is True for key in
               ("zero_exact", "cache_greedy_equal", "generation_weight_fixed",
                 "input_conditioning_changes", "controller_gradient_finite", "base_frozen")):
        raise ValueError("F1 smoke did not pass required integration checks")
    condition_delta=summary.get("input_condition_max_abs_diff")
    marginal_delta=summary.get("marginal_knots_max_abs_diff")
    if (type(condition_delta) not in {int,float} or not math.isfinite(condition_delta)
            or condition_delta<=0 or type(marginal_delta) not in {int,float}
            or not math.isfinite(marginal_delta) or marginal_delta<=0):
        raise ValueError("F1 smoke lacks finite input-dependent controller marginals")
    rounded=summary.get("rounded_marginal_difference") or {}
    rounded_fraction=rounded.get("changed_fraction")
    rounded_max=rounded.get("max_abs_effective_weight_difference")
    if (type(rounded_fraction) not in {int,float} or not math.isfinite(rounded_fraction)
            or not 0<rounded_fraction<=1 or type(rounded_max) not in {int,float}
            or not math.isfinite(rounded_max) or rounded_max<=0):
        raise ValueError("F1 smoke lacks input-dependent rounded effective-weight marginals")
    if cache.get("greedy_sequence_equal") is not True or cache.get("argmax_steps", 0) < 2:
        raise ValueError("F1 smoke lacks a passing cached/uncached logits comparison")
    if (stats.get("changed_fraction", 0) <= 0 or stats.get("delta_max", float("inf")) > stats.get("cap_abs", -1)
            or rounding.get("max_realized_delta", float("inf")) > rounding.get("cap_abs", -1)):
        raise ValueError("F1 smoke perturbation bounds or nonzero-change check failed")
    base_sha = summary.get("base_sha")
    if not isinstance(base_sha, str) or len(base_sha) != 64:
        raise ValueError("F1 smoke lacks the frozen base-weight hash")
    return {"run_sha256": file_sha(folder / "run.json"),
            "summary_sha256": file_sha(folder / "summary.json"),
            "base_sha": base_sha, "environment": environment}


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def same_profile_hardware(smoke_environment, current_environment):
    """Require stable software/device identity while ignoring dynamic GPU clocks."""
    for key in ("python", "platform", "torch", "cuda", "device", "gpu", "vram_bytes",
                "gpu_compute_capability", "cuda_arch_list", "bf16_supported", "packages"):
        if smoke_environment.get(key) != current_environment.get(key):
            raise ValueError(f"profile runtime {key} differs from current training runtime")

    def driver_version(record):
        line = record.get("nvidia_smi")
        if not line:
            return None
        fields = [field.strip() for field in line.splitlines()[0].split(",")]
        return fields[1] if len(fields) > 1 else None

    if driver_version(smoke_environment) != driver_version(current_environment):
        raise ValueError("profile GPU driver differs from current training runtime")
