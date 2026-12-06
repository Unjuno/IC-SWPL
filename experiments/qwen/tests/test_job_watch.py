import json
import os
import sys
from pathlib import Path

import pytest

from src.job_watch import run_watched, verify_watched_job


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


def test_development_notebook_routes_smoke_and_profiles_through_watcher():
    notebook=Path(__file__).resolve().parents[3]/"notebooks"/"03_development.ipynb"
    cells=json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    by_marker={}
    for cell in cells:
        source="".join(cell.get("source",[]))
        if cell.get("cell_type")!="code":
            continue
        if "--approval-job" in source or "gpu_approval_cli_args(\"f1_smoke\")" in source:
            if "f1_smoke" in source:
                by_marker["f1"]=source
            if "minimum_profile" in source:
                by_marker["minimum_profile"]=source
            if "f3_profile" in source:
                by_marker["f3_profile"]=source
    assert set(by_marker)=={"f1","minimum_profile","f3_profile"}
    assert all("run_approval_job(" in source for source in by_marker.values())
    # F1 may run only the tiny, separately approved CUDA compatibility smoke
    # before model loading; the actual smoke/train/profile CLI jobs stay watched.
    assert by_marker["f1"].count("subprocess.run(") == 1
    assert "--cuda-kernel-smoke" in by_marker["f1"]
    assert "timeout=preflight_timeout" in by_marker["f1"]
    assert "preflight_timeout=int(scope[\"available_setup_seconds\"])" in by_marker["f1"]
    assert "subprocess.run(" not in by_marker["minimum_profile"]
    assert "subprocess.run(" not in by_marker["f3_profile"]
    assert "verify_watched_job(" in "".join(cells[4].get("source",[]))
    assert "verify_watched_job(" in "".join(cells[11].get("source",[]))
