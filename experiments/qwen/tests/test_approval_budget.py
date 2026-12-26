"""Local fixtures for cumulative approval-budget accounting."""
import json
from pathlib import Path

import pytest

from src.approval_budget import (audit, finish, initialize_scope,
                                recover_interrupted_approval_job, reserve,
                                require_minimum_setup_headroom)
from src.data import digest, read_json, write_json


def _reserve(path, output, approval_job, *, reference="approved-scope"):
    command={"f1_smoke":"smoke","minimum_profile":"profile",
             "f3_profile":"profile","minimum_train":"train"}[approval_job]
    seconds={"f1_smoke":2700,"minimum_profile":1800,
             "f3_profile":3600,"minimum_train":2700}[approval_job]
    initialize_scope(path, approval_reference=reference, total_seconds=14_400,
        command_budget_seconds=6_300,scope_kind="normal_f3_profile")
    record=json.loads(path.read_text(encoding="utf-8"))
    return reserve(path, approval_reference=reference, total_seconds=14_400,
        command_budget_seconds=6_300, reservation_seconds=seconds,
        scope_started_unix_seconds=record["scope_started_unix_seconds"],
        command=command, approval_job=approval_job, run_path=output,
        scope_kind="normal_f3_profile")


@pytest.mark.parametrize("seed", (102, 103))
@pytest.mark.parametrize("cpu", (False, True))
def test_supplemental_scope_separates_seeds_and_never_accepts_an_extra_job(tmp_path, seed, cpu):
    from src.approval_budget import (JOB_SEQUENCES, PRIMARY_EVAL_SCOPES, PRIMARY_TRAIN_SCOPES,
                                     normal_training_job)
    assert set(PRIMARY_EVAL_SCOPES) == set(PRIMARY_TRAIN_SCOPES) == {102,103}
    scope=(PRIMARY_EVAL_SCOPES if cpu else PRIMARY_TRAIN_SCOPES)[seed]
    plan=read_json(Path(__file__).resolve().parents[1]/"plans"/"primary-seeds-4b-20261226.json")
    spec=plan["cpu_evaluation_per_seed" if cpu else "gpu_training_per_seed"]
    controls=("swpl_corr","swpl_corr_ind_eval","swpl_corr_mean_eval")
    expected=(tuple(f"normal_bf16_dev_eval_{arm}_{seed}" for arm in controls) if cpu
              else (normal_training_job("swpl_corr",seed,True),))
    assert JOB_SEQUENCES[scope]==expected
    common=dict(approval_reference="fixture",total_seconds=spec["total_seconds"],
                command_budget_seconds=spec["commands_seconds"],scope_kind=scope)
    extra=dict(local_eval_job_seconds=2700 if cpu else None)
    ledger=tmp_path/"ledger.json"
    for invalid in (dict(total_seconds=spec["total_seconds"]+1),
                    dict(command_budget_seconds=spec["commands_seconds"]+1),
                    dict(local_eval_job_seconds=2701)):
        with pytest.raises(ValueError):
            initialize_scope(ledger,**{**common,**extra,**invalid})
        assert not ledger.exists()
    clock=initialize_scope(ledger,**common,**extra)
    if not cpu:
        require_minimum_setup_headroom(clock)
    args=dict(scope_started_unix_seconds=clock["scope_started_unix_seconds"],
              command="eval" if cpu else "train",run_path=tmp_path/"job",
              reservation_seconds=2700 if cpu else 9900)
    wrong=(expected[1] if cpu else normal_training_job("lora",seed,True))
    for unauthorized in (wrong,expected[0][:-3]+"101"):
        with pytest.raises(ValueError,match="order"):
            reserve(ledger,**common,**args,approval_job=unauthorized)
    assert read_json(ledger)["entries"]==[]
    reserve(ledger,**common,**args,approval_job=expected[0])
    with pytest.raises(ValueError,match="unresolved"):
        reserve(ledger,**common,**args,approval_job=expected[0])


def test_persisted_scope_clock_cannot_be_reset_and_reserves_shutdown_time(tmp_path):
    ledger=tmp_path/"approval.json"
    first=initialize_scope(ledger,approval_reference="approved-scope",total_seconds=14400,
                           command_budget_seconds=9000)
    second=initialize_scope(ledger,approval_reference="approved-scope",total_seconds=14400,
                            command_budget_seconds=9000)
    assert second["scope_started_unix_seconds"]==first["scope_started_unix_seconds"]
    assert second["shutdown_reserve_seconds"]==900
    record=json.loads(ledger.read_text(encoding="utf-8"))
    with pytest.raises(ValueError,match="scope start differs"):
        initialize_scope(ledger,approval_reference="approved-scope",total_seconds=14400,
            command_budget_seconds=9000,started_unix_seconds=record["scope_started_unix_seconds"]+1)


def test_initial_setup_headroom_gate_rejects_insufficient_runway():
    scope={"available_setup_seconds":4_200}
    assert require_minimum_setup_headroom(scope) is scope
    with pytest.raises(ValueError,match="at least 4200"):
        require_minimum_setup_headroom({"available_setup_seconds":4_199})
    with pytest.raises(ValueError,match="positive integer"):
        require_minimum_setup_headroom(scope,True)


def test_six_hour_scope_leaves_setup_and_shutdown_reservations(tmp_path,monkeypatch):
    import src.approval_budget as budget
    now=1_800_000_000
    monkeypatch.setattr(budget.time,"time",lambda:now)
    scope=initialize_scope(tmp_path/"six-hour.json",approval_reference="qwen4b-six-hour",
        total_seconds=21_600,command_budget_seconds=9_000,scope_kind="normal_f3_profile",started_unix_seconds=now)
    assert scope["remaining_job_reservations_seconds"]==6_300
    assert scope["shutdown_reserve_seconds"]==900
    assert scope["available_setup_seconds"]==14_400


def test_minimum_development_scope_reserves_only_minimum_path(tmp_path,monkeypatch):
    import src.approval_budget as budget
    now=1_800_000_000
    monkeypatch.setattr(budget.time,"time",lambda:now)
    ledger=tmp_path/"minimum-development.json"
    scope=initialize_scope(ledger,approval_reference="minimum-stage",
        total_seconds=21_600,command_budget_seconds=7_200,
        scope_kind="minimum_development",started_unix_seconds=now)
    assert scope["remaining_job_reservations_seconds"]==7_200
    assert scope["available_setup_seconds"]==13_500
    with pytest.raises(ValueError,match="out of order"):
        reserve(ledger,approval_reference="minimum-stage",total_seconds=21_600,
            command_budget_seconds=7_200,reservation_seconds=1_800,
            scope_started_unix_seconds=scope["scope_started_unix_seconds"],
            command="profile",approval_job="f3_profile",run_path=tmp_path/"normal-profile",
            scope_kind="minimum_development")
    assert budget.JOB_SEQUENCES["minimum_development"]==(
        "f1_smoke","minimum_profile","minimum_train")


def test_normal_f3_profile_and_seed_scopes_have_bounded_reservations():
    from src.approval_budget import JOB_RESERVATIONS, JOB_SEQUENCES, NORMAL_F3_ARMS, NORMAL_F3_SEEDS
    assert JOB_SEQUENCES["normal_f3_profile"]==("f1_smoke","f3_profile")
    assert JOB_RESERVATIONS["f3_profile"]==3600
    assert sum(JOB_RESERVATIONS[job] for job in JOB_SEQUENCES["normal_f3_profile"])==6_300
    for seed in NORMAL_F3_SEEDS:
        scope=f"normal_f3_seed_{seed}"
        jobs=JOB_SEQUENCES[scope]
        assert jobs==tuple(f"normal_f3_train_{arm}_{seed}" for arm in NORMAL_F3_ARMS)
        assert len(jobs)==5
        assert sum(JOB_RESERVATIONS[job] for job in jobs)==36_000


def test_t4_scope_has_a_separate_ledger_and_fixed_arm_deadlines(tmp_path):
    from src.approval_budget import (NORMAL_F3_ARMS, NORMAL_F3_SEEDS, JOB_SEQUENCES, JOB_RESERVATIONS,
                                     normal_training_scope, check_normal_training_limits)
    for seed in NORMAL_F3_SEEDS:
        kind = normal_training_scope(seed, True)
        jobs = JOB_SEQUENCES[kind]
        assert jobs == tuple(f"normal_f3_t4_train_{arm}_{seed}" for arm in NORMAL_F3_ARMS)
        assert [JOB_RESERVATIONS[job] for job in jobs] == [9900]*5
        cfg = dict(dtype="bfloat16", max_job_seconds=9900)
        assert check_normal_training_limits(kind, seed, cfg, 58_500, 49_500)
        for scope, config, total, commands in [
                (normal_training_scope(seed), cfg, 58_500, 49_500),
                (kind, {**cfg, "max_job_seconds":7200}, 58_500, 49_500),
                (kind, {**cfg, "dtype":"float32"}, 58_500, 49_500),
                (kind, cfg, 58_501, 49_500), (kind, cfg, 58_500, 36_000)]:
            with pytest.raises(ValueError):
                check_normal_training_limits(scope, seed, config, total, commands)
        ledger = tmp_path / (kind+".json")
        record = initialize_scope(ledger, approval_reference=kind, total_seconds=58_500,
                                  command_budget_seconds=49_500, scope_kind=kind)
        assert record["remaining_job_reservations_seconds"] == 49_500
        require_minimum_setup_headroom(record)
        for name, seconds in [(jobs[0],7200), (jobs[1],9900), (f"normal_f3_train_swpl_corr_{seed}",9900)]:
            with pytest.raises(ValueError):
                reserve(ledger, approval_reference=kind, total_seconds=58_500,
                        command_budget_seconds=49_500, scope_kind=kind, command="train",
                        scope_started_unix_seconds=record["scope_started_unix_seconds"],
                        approval_job=name, run_path=tmp_path/name, reservation_seconds=seconds)


def test_normal_f3_seed_scope_retains_setup_and_shutdown_headroom(tmp_path,monkeypatch):
    import src.approval_budget as budget
    now=1_800_000_000
    monkeypatch.setattr(budget.time,"time",lambda:now)
    scope=initialize_scope(tmp_path/"normal-seed.json",approval_reference="normal-seed",
        total_seconds=45_000,command_budget_seconds=36_000,
        scope_kind="normal_f3_seed_101",started_unix_seconds=now)
    assert scope["remaining_job_reservations_seconds"]==36_000
    assert scope["shutdown_reserve_seconds"]==900
    assert scope["available_setup_seconds"]==8_100
    assert require_minimum_setup_headroom(scope) is scope


def test_scope_refuses_job_without_time_for_reserved_shutdown(tmp_path,monkeypatch):
    import src.approval_budget as budget
    ledger=tmp_path/"approval.json"
    now=[100_000]
    monkeypatch.setattr(budget.time,"time",lambda:now[0])
    started=97_000
    initialize_scope(ledger,approval_reference="approved-scope",total_seconds=14_400,
                     command_budget_seconds=9_000,scope_kind="normal_f3_profile",started_unix_seconds=started)
    now[0]=started+14_400-900-50
    with pytest.raises(ValueError,match="not enough approved wall-clock time"):
        reserve(ledger,approval_reference="approved-scope",total_seconds=14_400,
            command_budget_seconds=9_000,reservation_seconds=2_700,
            scope_started_unix_seconds=started,command="smoke",
            approval_job="f1_smoke",run_path=tmp_path/"too-late",
            scope_kind="normal_f3_profile")


def test_expired_scope_cannot_be_reinitialized_or_clock_reset(tmp_path,monkeypatch):
    import src.approval_budget as budget
    ledger=tmp_path/"expired-approval.json"
    now=[2_000_000_000]
    monkeypatch.setattr(budget.time,"time",lambda:now[0])
    started=now[0]
    initialize_scope(ledger,approval_reference="expired-scope",total_seconds=14_400,
        command_budget_seconds=9_000,started_unix_seconds=started)
    now[0]=started+14_400+1
    with pytest.raises(ValueError,match="no longer has time"):
        initialize_scope(ledger,approval_reference="expired-scope",total_seconds=14_400,
            command_budget_seconds=9_000,started_unix_seconds=started)
    record=json.loads(ledger.read_text(encoding="utf-8"))
    assert record["scope_started_unix_seconds"]==started


def test_scope_budget_must_leave_shutdown_reserve(tmp_path):
    with pytest.raises(ValueError,match="leave the fixed shutdown reserve"):
        initialize_scope(tmp_path/"approval.json",approval_reference="approved-scope",
            total_seconds=14_400,command_budget_seconds=13_501)


def test_separate_resume_scope_authorizes_only_one_minimum_train(tmp_path):
    ledger=tmp_path/"resume-approval.json"
    reference="separate-resume-approval"
    scope=initialize_scope(ledger,approval_reference=reference,total_seconds=14_400,
        command_budget_seconds=2_700,scope_kind="minimum_train_resume")
    assert scope["remaining_job_reservations_seconds"]==2_700
    assert 10_790 <= scope["available_setup_seconds"] <= 10_800
    with pytest.raises(ValueError,match="out of order"):
        reserve(ledger,approval_reference=reference,total_seconds=14_400,
            command_budget_seconds=2_700,reservation_seconds=2_700,
            scope_started_unix_seconds=scope["scope_started_unix_seconds"],
            command="smoke",approval_job="f1_smoke",run_path=tmp_path/"smoke",
            scope_kind="minimum_train_resume")
    run_path=tmp_path/"continued-run"
    entry_id=reserve(ledger,approval_reference=reference,total_seconds=14_400,
        command_budget_seconds=2_700,reservation_seconds=2_700,
        scope_started_unix_seconds=scope["scope_started_unix_seconds"],
        command="train",approval_job="minimum_train",run_path=run_path,
        scope_kind="minimum_train_resume")
    record=json.loads(ledger.read_text(encoding="utf-8"))
    assert record["scope_kind"]=="minimum_train_resume"
    assert record["entries"][0]["scope_kind"]=="minimum_train_resume"
    run_path.mkdir()
    write_json(run_path/"run.json",{"command":"train","execution_approval":{
        "ledger_entry_id":entry_id,"ledger_path":str(ledger.resolve()),
        "approved_total_runtime_seconds":14_400,"approved_command_budget_seconds":2_700,
        "scope_started_unix_seconds":scope["scope_started_unix_seconds"],
        "scope_kind":"minimum_train_resume","approval_job":"minimum_train",
        "reference":reference}})
    write_json(run_path/"status.json",{"state":"complete"})
    finish(ledger,entry_id=entry_id,elapsed_seconds=100,succeeded=True)
    report=audit(ledger,approval_reference=reference,total_seconds=14_400,
                 command_budget_seconds=2_700)
    assert report["scope_kind"]=="minimum_train_resume"
    assert report["jobs"][0]["approval_job"]=="minimum_train"


def test_local_minimum_eval_scope_enforces_four_ordered_eval_reservations(tmp_path):
    ledger=tmp_path/"local-eval.json"
    reference="approved-local-evaluation"
    total=13_500
    command_budget=10_800
    scope=initialize_scope(ledger,approval_reference=reference,total_seconds=total,
        command_budget_seconds=command_budget,scope_kind="local_minimum_dev_eval")
    assert scope["remaining_job_reservations_seconds"]==10_800
    stages=("dev_eval_frozen","dev_eval_swpl_corr",
            "dev_eval_swpl_corr_ind_eval","dev_eval_swpl_corr_mean_eval")
    for index,stage in enumerate(stages):
        run_path=tmp_path/f"eval-{index}"
        entry=reserve(ledger,approval_reference=reference,total_seconds=total,
            command_budget_seconds=command_budget,reservation_seconds=2_700,
            scope_started_unix_seconds=scope["scope_started_unix_seconds"],
            command="eval",approval_job=stage,run_path=run_path,
            scope_kind="local_minimum_dev_eval")
        run_path.mkdir()
        write_json(run_path/"run.json",{"command":"eval","execution_approval":{
            "reference":reference,"approved_total_runtime_seconds":total,
            "approved_command_budget_seconds":command_budget,
            "scope_kind":"local_minimum_dev_eval",
            "scope_started_unix_seconds":scope["scope_started_unix_seconds"],
            "approval_job":stage,"ledger_path":str(ledger.resolve()),
            "ledger_entry_id":entry}})
        write_json(run_path/"status.json",{"state":"complete"})
        finish(ledger,entry_id=entry,elapsed_seconds=1,succeeded=True)
    record=json.loads(ledger.read_text(encoding="utf-8"))
    assert record["scope_kind"]=="local_minimum_dev_eval"
    assert [item["approval_job"] for item in record["entries"]]==list(stages)
    assert [item["reserved_seconds"] for item in record["entries"]]==[2_700]*4
    report=audit(ledger,approval_reference=reference,total_seconds=total,
        command_budget_seconds=command_budget)
    assert [item["status"] for item in report["jobs"]]==["complete"]*4
    assert report["remaining_job_reservations_seconds"]==0
    with pytest.raises(ValueError,match="out of order or retries"):
        reserve(ledger,approval_reference=reference,total_seconds=total,
            command_budget_seconds=command_budget,reservation_seconds=2_700,
            scope_started_unix_seconds=scope["scope_started_unix_seconds"],
            command="eval",approval_job=stages[0],run_path=tmp_path/"retry",
            scope_kind="local_minimum_dev_eval")


def test_local_cpu_fp32_eval_deadline_is_persisted_and_audited(tmp_path,monkeypatch):
    import src.approval_budget as budget
    monkeypatch.setattr(budget.time,"time",lambda:1_800_000_000)
    ledger=tmp_path/"local-cpu-eval.json"
    reference="approved-local-cpu-sensitivity"
    total=17_100
    command_budget=14_400
    scope=initialize_scope(ledger,approval_reference=reference,total_seconds=total,
        command_budget_seconds=command_budget,scope_kind="local_minimum_dev_eval",
        local_eval_job_seconds=3_600)
    assert scope["remaining_job_reservations_seconds"]==14_400
    assert scope["available_setup_seconds"]==1_800
    with pytest.raises(ValueError,match="differs from the persisted approval scope"):
        initialize_scope(ledger,approval_reference=reference,total_seconds=total,
            command_budget_seconds=command_budget,scope_kind="local_minimum_dev_eval",
            local_eval_job_seconds=5_400)
    stages=("dev_eval_frozen","dev_eval_swpl_corr",
            "dev_eval_swpl_corr_ind_eval","dev_eval_swpl_corr_mean_eval")
    run_paths=[]
    for index,stage in enumerate(stages):
        run_path=tmp_path/f"cpu-eval-{index}"
        entry=reserve(ledger,approval_reference=reference,total_seconds=total,
            command_budget_seconds=command_budget,reservation_seconds=3_600,
            scope_started_unix_seconds=scope["scope_started_unix_seconds"],
            command="eval",approval_job=stage,run_path=run_path,
            scope_kind="local_minimum_dev_eval")
        run_path.mkdir()
        write_json(run_path/"run.json",{"command":"eval","device":"cpu",
            "evaluation_dtype":"float32","job_deadline_seconds":3_600,
            "execution_approval":{"reference":reference,
                "approved_total_runtime_seconds":total,
                "approved_command_budget_seconds":command_budget,
                "scope_kind":"local_minimum_dev_eval",
                "scope_started_unix_seconds":scope["scope_started_unix_seconds"],
                "approval_job":stage,"ledger_path":str(ledger.resolve()),
                "ledger_entry_id":entry}})
        write_json(run_path/"status.json",{"state":"complete"})
        write_json(run_path/"environment.json",{"device":"cpu"})
        write_json(run_path/"summary.json",{"evaluation_dtype":"float32"})
        finish(ledger,entry_id=entry,elapsed_seconds=10,succeeded=True)
        run_paths.append(run_path)
    report=audit(ledger,approval_reference=reference,total_seconds=total,
                 command_budget_seconds=command_budget)
    assert report["local_eval_job_seconds"]==3_600
    assert report["charged_seconds"]==14_400
    assert report["remaining_job_reservations_seconds"]==0
    run=json.loads((run_paths[1]/"run.json").read_text())
    run["device"]="cuda"
    write_json(run_paths[1]/"run.json",run)
    with pytest.raises(ValueError,match="CPU FP32 run provenance"):
        audit(ledger,approval_reference=reference,total_seconds=total,
              command_budget_seconds=command_budget)


def test_local_bf16_eval_audit_binds_dtype_even_at_default_deadline(tmp_path,monkeypatch):
    import src.approval_budget as budget
    monkeypatch.setattr(budget.time,"time",lambda:1_800_000_000)
    ledger=tmp_path/"local-bf16.json"
    reference="approved-local-bf16"
    total,command_budget=13_500,10_800
    scope=initialize_scope(ledger,approval_reference=reference,total_seconds=total,
        command_budget_seconds=command_budget,scope_kind="local_minimum_dev_eval_bf16")
    stage="dev_eval_frozen"
    run_path=tmp_path/"bf16-eval"; run_path.mkdir()
    entry=reserve(ledger,approval_reference=reference,total_seconds=total,
        command_budget_seconds=command_budget,reservation_seconds=2700,
        scope_started_unix_seconds=scope["scope_started_unix_seconds"],command="eval",
        approval_job=stage,run_path=run_path,scope_kind="local_minimum_dev_eval_bf16")
    run={"command":"eval","device":"cpu","evaluation_dtype":"bfloat16",
        "job_deadline_seconds":2700,"execution_approval":{"reference":reference,
        "approved_total_runtime_seconds":total,"approved_command_budget_seconds":command_budget,
        "scope_kind":"local_minimum_dev_eval_bf16",
        "scope_started_unix_seconds":scope["scope_started_unix_seconds"],
        "approval_job":stage,"ledger_path":str(ledger.resolve()),"ledger_entry_id":entry}}
    write_json(run_path/"run.json",run)
    write_json(run_path/"status.json",{"state":"complete"})
    write_json(run_path/"environment.json",{"device":"cpu"})
    write_json(run_path/"summary.json",{"evaluation_dtype":"bfloat16"})
    finish(ledger,entry_id=entry,elapsed_seconds=10,succeeded=True)
    assert audit(ledger,approval_reference=reference,total_seconds=total,
        command_budget_seconds=command_budget)["job_count"]==1
    run["evaluation_dtype"]="float32"
    write_json(run_path/"run.json",run)
    with pytest.raises(ValueError,match="scope-matched CPU precision"):
        audit(ledger,approval_reference=reference,total_seconds=total,
            command_budget_seconds=command_budget)


def test_local_runtime_probe_ledger_requires_data_free_cpu_bf16_artifact(tmp_path,monkeypatch):
    import src.approval_budget as budget
    monkeypatch.setattr(budget.time,"time",lambda:1_800_000_000)
    ledger=tmp_path/"cpu-probe.json"
    reference="approved-cpu-runtime-probe"
    total,command_budget=3600,1800
    scope=initialize_scope(ledger,approval_reference=reference,total_seconds=total,
        command_budget_seconds=command_budget,scope_kind=budget.CPU_RUNTIME_PROBE_SCOPE,
        started_unix_seconds=1_800_000_000)
    assert scope["remaining_job_reservations_seconds"]==1800
    assert scope["available_setup_seconds"]==900
    stage=budget.CPU_RUNTIME_PROBE_JOB
    run_path=tmp_path/"probe-run"; run_path.mkdir()
    entry=reserve(ledger,approval_reference=reference,total_seconds=total,
        command_budget_seconds=command_budget,reservation_seconds=1800,
        scope_started_unix_seconds=scope["scope_started_unix_seconds"],
        command="runtime-probe",approval_job=stage,run_path=run_path,
        scope_kind=budget.CPU_RUNTIME_PROBE_SCOPE)
    write_json(run_path/"run.json",{"command":"runtime-probe","device":"cpu",
        "evaluation_dtype":"bfloat16","job_deadline_seconds":budget.CPU_RUNTIME_PROBE_DEADLINE_SECONDS,
        "execution_approval":{"reference":reference,"approved_total_runtime_seconds":total,
            "approved_command_budget_seconds":command_budget,
            "scope_kind":budget.CPU_RUNTIME_PROBE_SCOPE,
            "scope_started_unix_seconds":scope["scope_started_unix_seconds"],
            "approval_job":stage,"ledger_path":str(ledger.resolve()),"ledger_entry_id":entry}})
    run=json.loads((run_path/"run.json").read_text(encoding="utf-8"))
    probe_config={"thread_counts":[1,4,8,16],"prompt_target_tokens":128,
        "max_new_tokens":32,"warmup_repeats":1,"measurement_repeats":2,
        "local_files_only":True,"task_scoring":False,"development_data_accessed":False}
    run["runtime_probe_config"]=probe_config
    config={"model":{"id":"Qwen/Qwen3-4B","revision":"pinned"},
        "tokenizer":{"id":"Qwen/Qwen3-4B","revision":"pinned"}}
    run["config_sha"]=digest(config)
    write_json(run_path/"run.json",run)
    write_json(run_path/"config.json",config)
    write_json(run_path/"status.json",{"state":"complete"})
    write_json(run_path/"environment.json",{"device":"cpu"})
    write_json(run_path/"runtime_probe.json",{"state":"complete","dtype":"bfloat16",
        "device":"cpu","prompt_target_tokens":128,"max_new_tokens":32,
        "warmup_repeats":1,"measurement_repeats":2,
        "model_weights_unchanged":True,"model_weight_sha256_before":"abc",
        "model_weight_sha256_after":"abc",
        "model_id":"Qwen/Qwen3-4B","model_revision":"pinned",
        "tokenizer_id":"Qwen/Qwen3-4B","tokenizer_revision":"pinned",
        "development_data_accessed":False,"answer_scoring_performed":False,
        "all_measured_token_sequences_identical_across_candidates":True,
        "candidate_results":[{"torch_num_threads":n,"samples":[{},{}]}
            for n in [1,4,8,16]]})
    artifact=read_json(run_path/"runtime_probe.json")
    for row in artifact["candidate_results"]:
        row["samples"]=[{"token_sequence_sha256":"a"*64} for _ in range(2)]
    write_json(run_path/"runtime_probe.json",artifact)
    finish(ledger,entry_id=entry,elapsed_seconds=120,succeeded=True)
    assert audit(ledger,approval_reference=reference,total_seconds=total,
        command_budget_seconds=command_budget)["job_count"]==1
    artifact=json.loads((run_path/"runtime_probe.json").read_text(encoding="utf-8"))
    artifact["candidate_results"][0]["samples"][1]["token_sequence_sha256"]="b"*64
    write_json(run_path/"runtime_probe.json",artifact)
    with pytest.raises(ValueError,match="malformed, inconsistent"):
        audit(ledger,approval_reference=reference,total_seconds=total,
            command_budget_seconds=command_budget)
    artifact["candidate_results"][0]["samples"][1]["token_sequence_sha256"]="a"*64
    artifact["answer_scoring_performed"]=True
    write_json(run_path/"runtime_probe.json",artifact)
    with pytest.raises(ValueError,match="malformed, inconsistent, or includes task scoring"):
        audit(ledger,approval_reference=reference,total_seconds=total,
            command_budget_seconds=command_budget)


def test_normal_local_eval_scopes_bind_seed_order_and_explicit_cpu_deadline(tmp_path,monkeypatch):
    import src.approval_budget as budget
    monkeypatch.setattr(budget.time,"time",lambda:1_800_000_000)
    from src.approval_budget import (JOB_COMMANDS, JOB_SEQUENCES, NORMAL_LOCAL_EVAL_METHOD_ARMS,
        NORMAL_LOCAL_EVAL_SEEDS, initialize_scope)
    assert JOB_SEQUENCES["local_normal_dev_eval_baseline"]==("normal_dev_eval_frozen_101",)
    assert JOB_COMMANDS["normal_dev_eval_frozen_101"]=="eval"
    for seed in NORMAL_LOCAL_EVAL_SEEDS:
        scope_kind=f"local_normal_dev_eval_seed_{seed}"
        expected=tuple(f"normal_dev_eval_{arm}_{seed}" for arm in NORMAL_LOCAL_EVAL_METHOD_ARMS)
        assert JOB_SEQUENCES[scope_kind]==expected
        assert all(JOB_COMMANDS[stage]=="eval" for stage in expected)
    ledger=tmp_path/"normal-local-eval.json"
    reference="reviewed-normal-local-evaluation"
    job_seconds=3600
    command_budget=len(NORMAL_LOCAL_EVAL_METHOD_ARMS)*job_seconds
    total=command_budget+3600
    scope=initialize_scope(ledger,approval_reference=reference,total_seconds=total,
        command_budget_seconds=command_budget,scope_kind="local_normal_dev_eval_seed_101",
        started_unix_seconds=1_800_000_000,local_eval_job_seconds=job_seconds)
    assert scope["remaining_job_reservations_seconds"]==command_budget
    assert scope["available_setup_seconds"]==2700
    with pytest.raises(ValueError,match="explicit per-job deadline"):
        initialize_scope(tmp_path/"missing-deadline.json",approval_reference=reference,
            total_seconds=total,command_budget_seconds=command_budget,
            scope_kind="local_normal_dev_eval_seed_101",started_unix_seconds=1_800_000_000)
    with pytest.raises(ValueError,match="differs from the persisted approval scope"):
        initialize_scope(ledger,approval_reference=reference,total_seconds=total,
            command_budget_seconds=command_budget,scope_kind="local_normal_dev_eval_seed_101",
            started_unix_seconds=1_800_000_000,local_eval_job_seconds=5400)
    stage=JOB_SEQUENCES["local_normal_dev_eval_seed_101"][0]
    run_path=tmp_path/"corr-eval"; run_path.mkdir()
    entry=reserve(ledger,approval_reference=reference,total_seconds=total,
        command_budget_seconds=command_budget,reservation_seconds=job_seconds,
        scope_started_unix_seconds=scope["scope_started_unix_seconds"],command="eval",
        approval_job=stage,run_path=run_path,scope_kind="local_normal_dev_eval_seed_101")
    write_json(run_path/"run.json",{"command":"eval","device":"cpu",
        "evaluation_dtype":"float32","job_deadline_seconds":job_seconds,
        "execution_approval":{"reference":reference,"approved_total_runtime_seconds":total,
            "approved_command_budget_seconds":command_budget,
            "scope_kind":"local_normal_dev_eval_seed_101",
            "scope_started_unix_seconds":scope["scope_started_unix_seconds"],
            "approval_job":stage,"ledger_path":str(ledger.resolve()),"ledger_entry_id":entry}})
    write_json(run_path/"status.json",{"state":"complete"})
    write_json(run_path/"environment.json",{"device":"cpu"})
    write_json(run_path/"summary.json",{"evaluation_dtype":"float32"})
    finish(ledger,entry_id=entry,elapsed_seconds=20,succeeded=True)
    report=audit(ledger,approval_reference=reference,total_seconds=total,
        command_budget_seconds=command_budget)
    assert report["scope_kind"]=="local_normal_dev_eval_seed_101"
    assert report["local_eval_job_seconds"]==job_seconds
    assert report["remaining_job_reservations_seconds"]==command_budget-job_seconds


def test_local_cpu_fp32_eval_cli_reserves_extended_deadline(tmp_path,monkeypatch):
    import sys
    import src.run as run
    config=Path(__file__).resolve().parents[1]/"configs/f3.minimum.4b.json"
    reference="approved-local-cpu-cli"
    total=17_100
    command_budget=14_400
    ledger=tmp_path/"scope.json"
    scope=initialize_scope(ledger,approval_reference=reference,total_seconds=total,
        command_budget_seconds=command_budget,scope_kind="local_minimum_dev_eval",
        local_eval_job_seconds=3_600)
    output=tmp_path/"eval-frozen"
    monkeypatch.setattr(run,"require_clean_checkout",lambda:"a"*40)
    def fake_evaluate(args,c,out):
        write_json(out/"environment.json",{"device":"cpu"})
        write_json(out/"summary.json",{"evaluation_dtype":"float32"})
    monkeypatch.setattr(run,"evaluate",fake_evaluate)
    monkeypatch.setattr(sys,"argv",["qwen-run","eval","--config",str(config),
        "--data",str(tmp_path/"development-data"),"--split","dev","--seed","101",
        "--arm","frozen","--device","cpu","--out",str(output),
        "--evaluation-dtype","float32","--max-job-seconds","3600",
        "--approval-reference",reference,"--approved-total-runtime-seconds",str(total),
        "--approved-command-budget-seconds",str(command_budget),"--approval-ledger",str(ledger),
        "--approval-scope-started-unix-seconds",str(scope["scope_started_unix_seconds"]),
        "--approval-scope-kind","local_minimum_dev_eval",
        "--approval-job","dev_eval_frozen","--execute"])
    run.main()
    record=json.loads(ledger.read_text(encoding="utf-8"))
    run_record=json.loads((output/"run.json").read_text(encoding="utf-8"))
    assert record["entries"][0]["reserved_seconds"]==3_600
    assert run_record["device"]=="cpu"
    assert run_record["evaluation_dtype"]=="float32"
    assert run_record["job_deadline_seconds"]==3_600
    report=audit(ledger,approval_reference=reference,total_seconds=total,
                 command_budget_seconds=command_budget)
    assert report["charged_seconds"]==3_600


def test_local_minimum_eval_scope_rejects_non_eval_and_out_of_order_jobs(tmp_path):
    ledger=tmp_path/"local-eval.json"
    reference="approved-local-evaluation"
    total=13_500
    command_budget=10_800
    scope=initialize_scope(ledger,approval_reference=reference,total_seconds=total,
        command_budget_seconds=command_budget,scope_kind="local_minimum_dev_eval")
    with pytest.raises(ValueError,match="does not match the command"):
        reserve(ledger,approval_reference=reference,total_seconds=total,
            command_budget_seconds=command_budget,reservation_seconds=2_700,
            scope_started_unix_seconds=scope["scope_started_unix_seconds"],
            command="train",approval_job="dev_eval_frozen",run_path=tmp_path/"wrong-command",
            scope_kind="local_minimum_dev_eval")
    with pytest.raises(ValueError,match="out of order"):
        reserve(ledger,approval_reference=reference,total_seconds=total,
            command_budget_seconds=command_budget,reservation_seconds=2_700,
            scope_started_unix_seconds=scope["scope_started_unix_seconds"],
            command="eval",approval_job="dev_eval_swpl_corr",run_path=tmp_path/"out-of-order",
            scope_kind="local_minimum_dev_eval")


def test_interrupted_train_recovery_requires_stopped_runtime_and_audits(tmp_path,monkeypatch):
    import src.approval_budget as budget
    now=[2_000_000_000]
    monkeypatch.setattr(budget.time,"time",lambda:now[0])
    ledger=tmp_path/"resume.json"
    reference="recovery-approval"
    scope=initialize_scope(ledger,approval_reference=reference,total_seconds=14400,
        command_budget_seconds=2700,scope_kind="minimum_train_resume",started_unix_seconds=now[0])
    run_dir=tmp_path/"run"
    entry=reserve(ledger,approval_reference=reference,total_seconds=14400,
        command_budget_seconds=2700,reservation_seconds=2700,
        scope_started_unix_seconds=scope["scope_started_unix_seconds"],command="train",
        approval_job="minimum_train",run_path=run_dir,scope_kind="minimum_train_resume")
    run_dir.mkdir()
    write_json(run_dir/"run.json",{"command":"train","execution_approval":{
        "reference":reference,"approved_total_runtime_seconds":14400,
        "approved_command_budget_seconds":2700,"scope_kind":"minimum_train_resume",
        "scope_started_unix_seconds":scope["scope_started_unix_seconds"],
        "approval_job":"minimum_train","ledger_path":str(ledger.resolve()),
        "ledger_entry_id":entry}})
    write_json(run_dir/"status.json",{"state":"running"})
    with pytest.raises(ValueError,match="confirm that the source runtime has stopped"):
        recover_interrupted_approval_job(run_dir,confirmed_stopped=False)
    with pytest.raises(ValueError,match="locked"):
        (ledger.with_name(ledger.name+".lock")).write_text("active",encoding="ascii")
        recover_interrupted_approval_job(run_dir,confirmed_stopped=True)
    (ledger.with_name(ledger.name+".lock")).unlink()
    now[0]+=120
    result=recover_interrupted_approval_job(run_dir,confirmed_stopped=True)
    assert result["state"]=="recovered" and result["charged_seconds"]==2700
    assert json.loads((run_dir/"status.json").read_text())["state"]=="failed"
    assert recover_interrupted_approval_job(run_dir,confirmed_stopped=True)["state"]=="already_recovered"
    report=audit(ledger,approval_reference=reference,total_seconds=14400,command_budget_seconds=2700)
    assert report["failed_jobs"]==["minimum_train"]


def test_interrupted_recovery_charges_elapsed_over_reservation(tmp_path,monkeypatch):
    import src.approval_budget as budget
    now=[2_000_000_000]
    monkeypatch.setattr(budget.time,"time",lambda:now[0])
    ledger=tmp_path/"resume.json"; reference="long-recovery"
    scope=initialize_scope(ledger,approval_reference=reference,total_seconds=14400,
        command_budget_seconds=2700,scope_kind="minimum_train_resume",started_unix_seconds=now[0])
    run_dir=tmp_path/"run"
    entry=reserve(ledger,approval_reference=reference,total_seconds=14400,
        command_budget_seconds=2700,reservation_seconds=2700,
        scope_started_unix_seconds=scope["scope_started_unix_seconds"],command="train",
        approval_job="minimum_train",run_path=run_dir,scope_kind="minimum_train_resume")
    run_dir.mkdir()
    write_json(run_dir/"run.json",{"command":"train","execution_approval":{
        "reference":reference,"approved_total_runtime_seconds":14400,
        "approved_command_budget_seconds":2700,"scope_kind":"minimum_train_resume",
        "scope_started_unix_seconds":scope["scope_started_unix_seconds"],
        "approval_job":"minimum_train","ledger_path":str(ledger.resolve()),"ledger_entry_id":entry}})
    write_json(run_dir/"status.json",{"state":"running"})
    now[0]+=3000
    result=recover_interrupted_approval_job(run_dir,confirmed_stopped=True)
    assert result["actual_seconds"]==3000 and result["charged_seconds"]==3000


def test_reservations_accumulate_conservatively_and_overrun_is_charged(tmp_path):
    ledger=tmp_path/"approval.json"
    first=_reserve(ledger,tmp_path/"f1","f1_smoke")
    finish(ledger,entry_id=first,elapsed_seconds=130,succeeded=True)
    second=_reserve(ledger,tmp_path/"profile","f3_profile")
    finish(ledger,entry_id=second,elapsed_seconds=1901,succeeded=True)
    record=json.loads(ledger.read_text(encoding="utf-8"))
    assert [entry["charged_seconds"] for entry in record["entries"]]==[2700,3600]
    with pytest.raises(ValueError,match="out of order|retries are not included"):
        _reserve(ledger,tmp_path/"retry","f3_profile")


def test_unresolved_reservation_fails_closed(tmp_path):
    ledger=tmp_path/"approval.json"
    _reserve(ledger,tmp_path/"interrupted","f1_smoke")
    with pytest.raises(ValueError,match="previous approved job is unresolved"):
        _reserve(ledger,tmp_path/"next","minimum_profile")


def test_failed_job_stops_remaining_approved_scope(tmp_path):
    ledger=tmp_path/"approval.json"
    entry=_reserve(ledger,tmp_path/"failed","f1_smoke")
    finish(ledger,entry_id=entry,elapsed_seconds=20,succeeded=False)
    with pytest.raises(ValueError,match="previous approved job failed"):
        _reserve(ledger,tmp_path/"next","minimum_profile")


def test_duplicate_output_and_wrong_approval_cannot_reuse_reservation(tmp_path):
    ledger=tmp_path/"approval.json"
    entry=_reserve(ledger,tmp_path/"same-output","f1_smoke")
    finish(ledger,entry_id=entry,elapsed_seconds=1,succeeded=True)
    with pytest.raises(ValueError,match="out of order or retries"):
        _reserve(ledger,tmp_path/"same-output","f1_smoke")
    with pytest.raises(ValueError,match="provenance/schema mismatch"):
        _reserve(ledger,tmp_path/"different-approval","minimum_profile",reference="different-scope")


def test_existing_lock_refuses_to_start_another_writer(tmp_path):
    ledger=tmp_path/"approval.json"
    ledger.with_name(ledger.name+".lock").write_text("stale",encoding="ascii")
    with pytest.raises(ValueError,match="ledger is locked"):
        _reserve(ledger,tmp_path/"blocked","f1_smoke")


@pytest.mark.parametrize("fails",[False,True])
def test_gpu_cli_reserves_and_finalizes_budget_around_run(tmp_path,monkeypatch,fails):
    import sys
    import src.run as run

    config=Path(__file__).resolve().parents[1]/"configs/f0.json"
    output=tmp_path/"smoke"
    ledger=tmp_path/"approval.json"
    monkeypatch.setattr(run,"require_clean_checkout",lambda:"a"*40)
    def fake_smoke(*args):
        if fails:
            raise RuntimeError("synthetic smoke failure")
    monkeypatch.setattr(run,"smoke",fake_smoke)
    monkeypatch.setattr(sys,"argv",["qwen-run","smoke","--config",str(config),
        "--seed","101","--device","cuda","--approval-reference","approved-scope",
        "--approved-total-runtime-seconds","14400","--approved-command-budget-seconds","9000",
        "--approval-job","f1_smoke","--approval-scope-started-unix-seconds",
        str(initialize_scope(ledger,approval_reference="approved-scope",total_seconds=14400,
             command_budget_seconds=9000)["scope_started_unix_seconds"]),
        "--approval-ledger",str(ledger),"--out",str(output),"--execute"])
    if fails:
        with pytest.raises(RuntimeError,match="synthetic smoke failure"):
            run.main()
    else:
        run.main()
    record=json.loads(ledger.read_text(encoding="utf-8"))
    assert len(record["entries"])==1
    entry=record["entries"][0]
    assert entry["status"]==("failed" if fails else "complete")
    assert entry["charged_seconds"]==2700
    assert entry["run_path"]==str(output.resolve())
    run_record=json.loads((output/"run.json").read_text(encoding="utf-8"))
    assert run_record["execution_approval"]["ledger_entry_id"]==entry["id"]
    assert run_record["execution_approval"]["ledger_path"]==str(ledger.resolve())
    report=audit(ledger,approval_reference="approved-scope",total_seconds=14400,
                 command_budget_seconds=9000)
    assert report["job_count"]==1 and report["failed_jobs"]==(["f1_smoke"] if fails else [])
    assert report["shutdown_reserve_seconds"]==900 and report["scope_overrun_seconds"]==0
