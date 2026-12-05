"""Local fixtures for cumulative approval-budget accounting."""
import json
from pathlib import Path

import pytest

from src.approval_budget import audit, finish, initialize_scope, reserve


def _reserve(path, output, approval_job, *, reference="approved-scope"):
    command={"f1_smoke":"smoke","minimum_profile":"profile",
             "f3_profile":"profile","minimum_train":"train"}[approval_job]
    seconds={"f1_smoke":2700,"minimum_profile":1800,
             "f3_profile":1800,"minimum_train":2700}[approval_job]
    initialize_scope(path, approval_reference=reference, total_seconds=14_400,
        command_budget_seconds=6_300)
    record=json.loads(path.read_text(encoding="utf-8"))
    return reserve(path, approval_reference=reference, total_seconds=14_400,
        command_budget_seconds=6_300, reservation_seconds=seconds,
        scope_started_unix_seconds=record["scope_started_unix_seconds"],
        command=command, approval_job=approval_job, run_path=output)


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


def test_scope_refuses_job_without_time_for_reserved_shutdown(tmp_path,monkeypatch):
    import src.approval_budget as budget
    ledger=tmp_path/"approval.json"
    now=[100_000]
    monkeypatch.setattr(budget.time,"time",lambda:now[0])
    started=97_000
    initialize_scope(ledger,approval_reference="approved-scope",total_seconds=14_400,
                     command_budget_seconds=9_000,started_unix_seconds=started)
    now[0]=started+14_400-900-50
    with pytest.raises(ValueError,match="not enough approved wall-clock time"):
        reserve(ledger,approval_reference="approved-scope",total_seconds=14_400,
            command_budget_seconds=9_000,reservation_seconds=2_700,
            scope_started_unix_seconds=started,command="smoke",
            approval_job="f1_smoke",run_path=tmp_path/"too-late")


def test_scope_budget_must_leave_shutdown_reserve(tmp_path):
    with pytest.raises(ValueError,match="leave the fixed shutdown reserve"):
        initialize_scope(tmp_path/"approval.json",approval_reference="approved-scope",
            total_seconds=14_400,command_budget_seconds=13_501)


def test_reservations_accumulate_conservatively_and_overrun_is_charged(tmp_path):
    ledger=tmp_path/"approval.json"
    first=_reserve(ledger,tmp_path/"f1","f1_smoke")
    finish(ledger,entry_id=first,elapsed_seconds=130,succeeded=True)
    second=_reserve(ledger,tmp_path/"profile","minimum_profile")
    finish(ledger,entry_id=second,elapsed_seconds=1901,succeeded=True)
    record=json.loads(ledger.read_text(encoding="utf-8"))
    assert [entry["charged_seconds"] for entry in record["entries"]]==[2700,1901]
    with pytest.raises(ValueError,match="command budget would be exceeded"):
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
