"""Bind a fresh five-arm 4B run to its own profile and the unchanged development plan."""
from pathlib import Path

from src import run
from src.approval_budget import (JOB_RESERVATIONS, JOB_SEQUENCES, T4_F3_JOB_SECONDS,
                                 normal_training_scope, require_training_profile_device)
from src.data import digest, read_json
from src.profiling import same_profile_hardware, validate_f1_artifacts, validate_profile_decision

Q = Path(__file__).resolve().parents[1]
REPEAT = Q / "results/normal_repeat_01"
REFERENCE = Q / "results/normal_t4_emulated_r15"
CONFIG = Q / "configs/f3.optimized.repeat.json"
DECISION = Q / "configs/optimization_decision.repeat.json"


def check_profile(folder, cfg, decision):
    """Revalidate pre-training settings and both GPU receipts against pinned inputs."""
    profile = read_json(folder / "profile_results.json")
    validate_profile_decision(profile, decision)
    prov = profile["provenance"]
    original = run.read_config(Q / "configs/f3.4b.json")
    env = read_json(folder / "environment.json")
    gpu = env["gpu"]
    t4 = gpu == "Tesla T4"
    if gpu not in ("Tesla T4", "NVIDIA L4") or env["device"] != "cuda" or env["bf16_supported"] is not True:
        raise ValueError("expected a reviewed BF16 device")
    require_training_profile_device(normal_training_scope(101, t4), env)
    if not t4 and env["gpu_compute_capability"] != [8, 9]:
        raise ValueError("unexpected L4 capability")
    smoke = validate_f1_artifacts(folder / "smoke", original, prov["git_commit"], prov["code_tree_sha"], 101)
    same_profile_hardware(read_json(folder / "smoke/environment.json"), env)
    manifest = read_json(folder / "manifest.json")
    if (prov["config_sha"] != digest(original) or prov["training_code_sha"] != run.training_code_sha()
            or prov["seed"] != 101 or env["git_commit"] != prov["git_commit"]
            or env["code_tree_sha"] != prov["code_tree_sha"]
            or profile["profile_inputs"]["total_vram_bytes"] != env["vram_bytes"]
            or manifest != read_json(REFERENCE / "manifest.json")
            or profile["profile_inputs"]["training_data_sha"] != run.training_data_sha(manifest)
            or smoke["base_sha"] != read_json(REFERENCE / "smoke/summary.json")["base_sha"]):
        raise ValueError("different profile, device, data or frozen model")
    expected = dict(original)
    for field in ("chunk", "recompute", "optimizer_backend", "attention_backend"):
        expected[field] = decision["selected_" + field]
    if t4:
        expected["max_job_seconds"] = T4_F3_JOB_SECONDS
    if digest(expected) != digest(cfg):
        raise ValueError("development design or selected settings changed")
    budget = read_json(folder / "budget_audit.json")
    jobs = JOB_SEQUENCES["normal_f3_profile"]
    if (budget["scope_kind"] != "normal_f3_profile" or budget["failed_jobs"]
            or budget["remaining_command_seconds"] != 0 or budget["job_count"] != len(jobs)
            or any(budget[k] is not False for k in
                   ("work_budget_exceeded", "total_scope_exceeded", "command_budget_exceeded"))
            or tuple(row["approval_job"] for row in budget["jobs"]) != jobs
            or any(row["status"] != "complete" or row["reserved_seconds"] != JOB_RESERVATIONS[name]
                   or not 0 < row["actual_seconds"] <= row["reserved_seconds"]
                   for name, row in zip(jobs, budget["jobs"], strict=True))):
        raise ValueError("profile scope incomplete or over budget")
    return t4


def reviewed():
    cfg = run.read_config(CONFIG)
    decision = read_json(DECISION)
    t4 = check_profile(REPEAT, cfg, decision)
    if decision["reviewed_commit"] == read_json(REFERENCE / "profile_results.json")["provenance"]["git_commit"]:
        raise ValueError("repeat must have its own GPU profile")
    return cfg, decision, t4
