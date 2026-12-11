import json
import os
import sys
from pathlib import Path

import pytest

from src.job_watch import main as job_watch_main, run_watched, verify_watched_job


def test_watched_command_persists_terminal_status_and_log_hash(tmp_path):
    record=tmp_path/"watch.json"
    log=tmp_path/"job.log"
    result=run_watched([sys.executable,"-c","print('job finished')"],
                       record_path=record,log_path=log,deadline_seconds=5,
                       poll_seconds=1,graceful_seconds=1)
    saved=json.loads(record.read_text())
    assert result==0
    assert saved["state"]=="complete"
    assert saved["command_exit_code"]==0
    assert saved["log_sha256"]
    assert "job finished" in log.read_text()
    assert verify_watched_job(record,log,deadline_seconds=5)==saved
    with pytest.raises(ValueError,match="expected deadline"):
        verify_watched_job(record,log,deadline_seconds=6)
    log.write_text("tampered\n")
    with pytest.raises(ValueError,match="SHA-256 differs"):
        verify_watched_job(record,log,deadline_seconds=5)
    with pytest.raises(FileExistsError):
        run_watched([sys.executable,"-c","pass"],record_path=record,log_path=log,
                    deadline_seconds=5,poll_seconds=1,graceful_seconds=1)


def test_watched_command_failure_is_recorded(tmp_path):
    record=tmp_path/"watch.json"
    log=tmp_path/"job.log"
    result=run_watched([sys.executable,"-c","raise SystemExit(7)"],
                       record_path=record,log_path=log,deadline_seconds=5,
                       poll_seconds=1,graceful_seconds=1)
    saved=json.loads(record.read_text())
    assert result==7
    assert saved["state"]=="failed"
    assert saved["command_exit_code"]==7


def test_job_watch_cli_runs_and_verifies_argv_without_a_shell(tmp_path,capsys):
    record=tmp_path/"cli-watch.json"
    log=tmp_path/"cli-job.log"
    result=job_watch_main(["run","--record-path",str(record),"--log-path",str(log),
        "--deadline-seconds","5","--poll-seconds","1","--graceful-seconds","1",
        "--",sys.executable,"-c","print('cli argv preserved')"])
    assert result==0
    assert "cli argv preserved" in log.read_text(encoding="utf-8")
    capsys.readouterr()
    assert job_watch_main(["verify","--record-path",str(record),"--log-path",str(log),
                           "--deadline-seconds","5"])==0
    assert json.loads(capsys.readouterr().out)["state"]=="complete"


def test_watched_deadline_terminates_only_child_and_records_timeout(tmp_path):
    record=tmp_path/"watch.json"
    log=tmp_path/"job.log"
    result=run_watched([sys.executable,"-c","import time; time.sleep(20)"],
                       record_path=record,log_path=log,deadline_seconds=1,
                       poll_seconds=1,graceful_seconds=1)
    saved=json.loads(record.read_text())
    assert result==124
    assert saved["state"]=="timed_out"
    assert saved["command_exit_code"]!=0
    assert saved["forced_kill"] is False
    assert saved["elapsed_seconds"]<5


@pytest.mark.skipif(os.name=="nt",reason="POSIX process-group signal behavior")
def test_watched_deadline_force_kills_child_that_ignores_sigterm(tmp_path):
    record=tmp_path/"watch.json"
    log=tmp_path/"job.log"
    script="import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(20)"
    result=run_watched([sys.executable,"-c",script],record_path=record,log_path=log,
                       deadline_seconds=1,poll_seconds=1,graceful_seconds=1)
    saved=json.loads(record.read_text())
    assert result==124
    assert saved["state"]=="timed_out"
    assert saved["forced_kill"] is True
    assert saved["command_exit_code"]!=0


def test_watched_command_requires_positive_integer_deadline(tmp_path):
    with pytest.raises(ValueError,match="deadline_seconds"):
        run_watched([sys.executable,"-c","pass"],record_path=tmp_path/"watch.json",
                    log_path=tmp_path/"job.log",deadline_seconds=1.5)


def test_development_notebooks_route_each_profile_stage_through_watcher():
    repo=Path(__file__).resolve().parents[3]/"notebooks"
    minimum=json.loads((repo/"03_development.ipynb").read_text(encoding="utf-8"))["cells"]
    minimum_sources=["".join(cell.get("source",[])) for cell in minimum if cell.get("cell_type")=="code"]
    by_marker={}
    for source in minimum_sources:
        if "--approval-job" in source or 'gpu_approval_cli_args("f1_smoke")' in source:
            if "f1_smoke" in source: by_marker["f1"]=source
            if "minimum_profile" in source: by_marker["minimum_profile"]=source
    assert set(by_marker)=={"f1","minimum_profile"}
    assert all("run_approval_job(" in source for source in by_marker.values())
    assert by_marker["f1"].count("subprocess.run(")==1
    assert "--cuda-kernel-smoke" in by_marker["f1"]
    assert "timeout=preflight_timeout" in by_marker["f1"]
    assert 'preflight_timeout=int(scope["available_setup_seconds"])' in by_marker["f1"]
    assert "subprocess.run(" not in by_marker["minimum_profile"]
    assert any("verify_watched_job(" in source and "minimum_profile" in source for source in minimum_sources)
    assert any("checkpoint_audit_targets" in source and "checkpoint_watch.json" in source for source in minimum_sources)

    normal=json.loads((repo/"06_normal_development.ipynb").read_text(encoding="utf-8"))["cells"]
    normal_sources=["".join(cell.get("source",[])) for cell in normal if cell.get("cell_type")=="code"]
    profile=next(source for source in normal_sources if "profile_cmd=[" in source)
    assert "watched_cli('f3_profile',profile_cmd,3600" in profile
    assert "f3_profile" in "".join(normal_sources)
    assert "verify_watched_job(watch,log,deadline_seconds=deadline)" in "".join(normal_sources)


def test_normal_development_prefetches_and_verifies_pinned_qwen_weights_before_training():
    repo=Path(__file__).resolve().parents[3]
    cells=json.loads((repo/"notebooks/06_normal_development.ipynb").read_text(encoding="utf-8"))["cells"]
    sources=["".join(cell.get("source",[])) for cell in cells if cell.get("cell_type")=="code"]
    prefetch=next(i for i,source in enumerate(sources) if "snapshot_download(repo_id=MODEL_CONFIG['id']" in source)
    train=next(i for i,source in enumerate(sources) if "model weight snapshot has not been fetched" in source)
    assert prefetch < train
    code=sources[prefetch]
    assert "require_stage_approval()" in code
    assert "safe_open(" in code and "keys!=expected" in code
    assert "sha256" in code and "local_files_only=True" in code
    assert "MODEL_CONFIG['revision']" in code
