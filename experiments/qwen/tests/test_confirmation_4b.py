"""Development fixtures only, with no model, CUDA or benchmark access."""
from copy import deepcopy
from pathlib import Path

import pytest

from src import confirmation_4b as cf
from src.approval_budget import (CONFIRM_JOB, CONFIRM_SCOPE, JOB_COMMANDS, JOB_RESERVATIONS, JOB_SEQUENCES,
                                 initialize_scope, reserve)
from src.data import digest, read_json
from src.planning import PRIMARY
from src.timing_audit import _environment_identity_from_record

ROOT = Path(__file__).resolve().parents[1]
R15 = ROOT / "results/normal_t4_emulated_r15"


def fixture():
    cfg = read_json(ROOT/"configs/f3.optimized.t4-r15.json")
    profile = read_json(R15/"profile_results.json")
    decision = read_json(ROOT/"configs/optimization_decision.t4-r15.json")
    env = read_json(R15/"environment.json")
    colab = dict(device="Tesla T4", precision="bfloat16_emulated", development_profile_seed=101,
                 profile_sha256=digest(profile), decision_sha256=digest(decision),
                 training_environment_sha256=digest(_environment_identity_from_record(env, "training")),
                 scope_seconds_per_seed=16200, max_gpu_seconds=32400,
                 max_cu_per_hour=1.32, max_cu=11.88)
    cfg.update(stage="confirm", arms=list(PRIMARY), seeds=[1001, 1002], minimum_decision_seeds=2,
               confirmation_budget=dict(colab=colab, evaluation_device="cpu"))
    return cfg, profile, decision, env


def test_plan_cost_includes_all_seeds_and_restore_reserve():
    c, profile, decision, env = fixture()
    assert cf.check_design(c)["max_gpu_seconds"] == 32400
    cf.check_profile(c, profile, decision, env)
    for overrides in (dict(stage="dev"), dict(steps=10), dict(max_job_seconds=7200), dict(seeds=[101, 1002]),
                      dict(seeds=[1001, 1001]), dict(arms=PRIMARY+["lora"]), dict(draws=1), dict(alpha=.1)):
        with pytest.raises(ValueError):
            cf.check_design({**c, **overrides})
    for overrides in (dict(max_cu=11.87), dict(max_gpu_seconds=32000), dict(max_cu_per_hour=1.33),
                      dict(scope_seconds_per_seed=10799, max_gpu_seconds=21598),
                      dict(precision="bfloat16"), dict(development_profile_seed=1001)):
        changed = deepcopy(c)
        changed["confirmation_budget"]["colab"].update(overrides)
        with pytest.raises(ValueError):
            cf.check_design(changed)
    for source, selection, host in (({**profile, "x": 1}, decision, env),
                                    (profile, {**decision, "x": 1}, env),
                                    (profile, decision, {**env, "gpu": "A100"}),
                                    (profile, decision, {**env, "torch": "altered"})):
        with pytest.raises(ValueError):
            cf.check_profile(c, source, selection, host)


def job(root):
    out = root / "train/swpl_corr_1001"
    return dict(seed=1001, arm="swpl_corr", device="cuda", scope=CONFIRM_SCOPE, job=CONFIRM_JOB,
                total=16200, command=9900, out=out, ledger=cf.ledger_path(out, 1001, "e"*64), plan_sha="e"*64)


def test_each_training_window_can_be_reserved_only_once(tmp_path):
    c, *_ = fixture()
    a = job(tmp_path)
    cf.check_job(c, **a)
    for change in (dict(seed=1002), dict(arm="lora"), dict(total=16201), dict(command=9899),
                   dict(job="minimum_train"), dict(scope="normal_f3_seed_t4_101"), dict(device="cpu"),
                   dict(out=tmp_path/"bad"), dict(ledger=tmp_path/"x.json"), dict(plan_sha="f"*64)):
        with pytest.raises(ValueError):
            cf.check_job(c, **{**a, **change})
    assert JOB_SEQUENCES[CONFIRM_SCOPE] == (CONFIRM_JOB,)
    assert JOB_COMMANDS[CONFIRM_JOB] == "train" and JOB_RESERVATIONS[CONFIRM_JOB] == 9900
    args = dict(approval_reference="offline-fixture", total_seconds=16200,
                command_budget_seconds=9900, scope_kind=CONFIRM_SCOPE)
    scope = initialize_scope(a["ledger"], **args)
    params = dict(reservation_seconds=9900, scope_started_unix_seconds=scope["scope_started_unix_seconds"],
                  command="train", approval_job=CONFIRM_JOB, run_path=a["out"])
    reserve(a["ledger"], **args, **params)
    with pytest.raises(ValueError):
        reserve(a["ledger"], **args, **params)


def test_transfer_rejects_even_one_inconsistent_receipt(tmp_path):
    from types import SimpleNamespace
    from src.data import write_json

    c, *_ = fixture()
    approval = dict(approval_reference="offline-fixture", plan_sha256="d"*64)
    args = SimpleNamespace(seed=1001, confirm_plan_sha=approval["plan_sha256"], _confirmation_approval=approval)
    info = dict(arm="swpl_corr", seed=1001, git_commit="a"*40, base_sha="b"*64,
                code_tree_sha="c"*64, artifact_sha="e"*64, config_sha=digest(c))
    source = "/fixture/train/swpl_corr_1001"
    restored = dict(arm="swpl_corr", seed=1001, status="complete", step=100, configured_steps=100,
                    base_sha=info["base_sha"], inference_artifact_sha256=info["artifact_sha"],
                    uncheckpointed_log_bytes=0, run_dir=source, fallback_generation=False)
    job = dict(run_path=source, command="train", approval_job=CONFIRM_JOB,
               status="complete", reserved_seconds=9900)
    execution = dict(scope_kind=CONFIRM_SCOPE, approval_job=CONFIRM_JOB, ledger_path="/fixture/ledger",
                     scope_started_unix_seconds=100, reference="offline-fixture",
                     approved_total_runtime_seconds=16200, approved_command_budget_seconds=9900)
    meta = dict(device="cuda", execution_approval=execution, confirmation_approval=approval,
                confirmation_sha=args.confirm_plan_sha)
    budget = dict(scope_kind=CONFIRM_SCOPE, path="/fixture/ledger", job_count=1, failed_jobs=[],
                  jobs=[job], remaining_job_reservations_seconds=0, scope_started_unix_seconds=100,
                  command_budget_exceeded=False, work_budget_exceeded=False, total_scope_exceeded=False)
    note = dict(seed=1001, commit=info["git_commit"], plan_sha256=args.confirm_plan_sha, restored=restored,
                budget=budget, handoff=dict(verified=True, run=info))
    cli = dict(state="passed", result=restored)
    watcher = dict(state="passed", command_exit_code=0, final_audit=restored)

    def verify():
        for key, value in (("checkpoint_audit", cli), ("checkpoint_watch", watcher), ("notebook_shutdown_audit", note)):
            write_json(tmp_path / f"{key}.json", value)
        cf.verify_terminal(tmp_path, c, args, info, meta)

    verify()
    for target, key, changed in ((watcher, "final_audit", {**restored, "step": 99}),
                                 (cli, "state", "failed"), (budget, "work_budget_exceeded", True),
                                 (execution, "approved_total_runtime_seconds", 16201),
                                 (meta, "confirmation_sha", "5"*64), (note, "seed", 1002),
                                 (note["handoff"], "verified", False)):
        previous = target[key]
        target[key] = changed
        with pytest.raises(ValueError):
            verify()
        target[key] = previous
