"""Supervise a non-training CLI job without stopping its parent runtime."""
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda:handle.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def _write_record(path, record):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f".{os.getpid()}.tmp")
    try:
        with temporary.open("x",encoding="utf-8") as handle:
            json.dump(record,handle,sort_keys=True,indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


def _signal_process(process, sig):
    if os.name=="nt":
        process.terminate() if sig==signal.SIGTERM else process.kill()
    else:
        try:
            os.killpg(process.pid,sig)
        except ProcessLookupError:
            pass


def _tail(path, lines=24):
    try:
        with Path(path).open("rb") as handle:
            size=handle.seek(0,os.SEEK_END)
            handle.seek(max(0,size-96*1024))
            return "".join(handle.read().decode("utf-8",errors="replace").splitlines(keepends=True)[-lines:])
    except OSError:
        return ""


def verify_watched_job(record_path, log_path, *, deadline_seconds):
    """Independently verify a completed job record and the exact saved log bytes."""
    record_path=Path(record_path)
    log_path=Path(log_path)
    if type(deadline_seconds) is not int or deadline_seconds<1:
        raise ValueError("expected watcher deadline must be a positive integer")
    try:
        record=json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError,UnicodeError,json.JSONDecodeError) as exc:
        raise ValueError("job watcher record is missing or unreadable") from exc
    if (record.get("schema")!=1 or record.get("state")!="complete"
            or record.get("command_exit_code")!=0 or record.get("forced_kill") is not False
            or record.get("deadline_seconds")!=deadline_seconds):
        raise ValueError("job watcher record is not a successful run under the expected deadline")
    if record.get("log_path")!=str(log_path.resolve()):
        raise ValueError("job watcher log path differs from the expected artifact")
    for key in ("command_sha256","log_sha256"):
        value=record.get(key)
        if not isinstance(value,str) or len(value)!=64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"job watcher {key} is malformed")
    pid=record.get("pid")
    elapsed=record.get("elapsed_seconds")
    if (type(pid) is not int or pid<=0 or type(elapsed) not in (int,float)
            or not math.isfinite(elapsed) or not 0<=elapsed<=deadline_seconds):
        raise ValueError("job watcher pid or completion time is invalid")
    if not log_path.is_file() or _sha256(log_path)!=record["log_sha256"]:
        raise ValueError("job watcher command log is missing or its SHA-256 differs")
    return record


def run_watched(command, *, record_path, log_path, deadline_seconds,
                poll_seconds=15, graceful_seconds=30, cwd=None):
    """Run one child process with heartbeat, persistent logs and a cooperative deadline.

    A timeout terminates only the child process group. It never stops a VM or
    Colab session. Existing records/logs are preserved and reject retries.
    """
    if not isinstance(command,(list,tuple)) or not command or any(not isinstance(x,str) for x in command):
        raise ValueError("command must be a nonempty sequence of strings")
    for value,name in ((deadline_seconds,"deadline_seconds"),(poll_seconds,"poll_seconds"),
                       (graceful_seconds,"graceful_seconds")):
        if type(value) is not int or value<1:
            raise ValueError(f"{name} must be a positive integer")
    record_path=Path(record_path)
    log_path=Path(log_path)
    if record_path.resolve()==log_path.resolve():
        raise ValueError("watch record and command log must be different files")
    record_path.parent.mkdir(parents=True,exist_ok=True)
    log_path.parent.mkdir(parents=True,exist_ok=True)
    if record_path.exists() or log_path.exists():
        raise FileExistsError("watch record or log already exists; preserve it and choose a fresh attempt")

    started_wall=time.time()
    started=time.monotonic()
    record={"schema":1,"state":"starting","command_sha256":hashlib.sha256(
        json.dumps(list(command),separators=(",",":"),ensure_ascii=False).encode("utf-8")).hexdigest(),
        "started_at_utc":_utc_now(),"deadline_seconds":deadline_seconds,
        "log_path":str(log_path.resolve()),"pid":None}
    _write_record(record_path,record)
    timed_out=False
    interrupted=False
    forced_kill=False
    process=None
    try:
        with log_path.open("xb") as output:
            process=subprocess.Popen(command,stdout=output,stderr=subprocess.STDOUT,cwd=cwd,
                                     start_new_session=(os.name!="nt"))
            record.update(state="running",pid=process.pid)
            _write_record(record_path,record)
            next_log_position=0
            termination_deadline=None
            while process.poll() is None:
                elapsed=time.monotonic()-started
                if elapsed>=deadline_seconds and not timed_out:
                    timed_out=True
                    record.update(state="terminating",deadline_reached_at_utc=_utc_now())
                    _write_record(record_path,record)
                    print("Job watcher: cooperative deadline reached; terminating this job process only.",flush=True)
                    _signal_process(process,signal.SIGTERM)
                    termination_deadline=time.monotonic()+graceful_seconds
                elif timed_out and termination_deadline is not None and time.monotonic()>=termination_deadline:
                    _signal_process(process,signal.SIGKILL)
                    forced_kill=True
                    termination_deadline=None
                wait_for=min(poll_seconds,1 if timed_out else max(.05,deadline_seconds-elapsed))
                try:
                    process.wait(timeout=wait_for)
                except subprocess.TimeoutExpired:
                    pass
                try:
                    with log_path.open("rb") as current:
                        current.seek(next_log_position)
                        chunk=current.read()
                        next_log_position=current.tell()
                    if chunk:
                        print(chunk.decode("utf-8",errors="replace"),end="",flush=True)
                except OSError:
                    pass
                if process.poll() is None:
                    state="deadline_terminating" if timed_out else "running"
                    record.update(state=state,elapsed_seconds=time.monotonic()-started,
                                  heartbeat_at_utc=_utc_now())
                    _write_record(record_path,record)
                    print(f"Job watcher: state={state}, elapsed={time.monotonic()-started:.0f}s / {deadline_seconds}s.",flush=True)
            return_code=process.wait()
            command_finished=time.monotonic()
    except KeyboardInterrupt:
        interrupted=True
        if process is not None and process.poll() is None:
            _signal_process(process,signal.SIGTERM)
            try:
                process.wait(timeout=graceful_seconds)
            except subprocess.TimeoutExpired:
                _signal_process(process,signal.SIGKILL)
                forced_kill=True
                process.wait()
        return_code=process.returncode if process is not None else 130
        command_finished=time.monotonic()
    except BaseException as exc:
        if process is not None and process.poll() is None:
            _signal_process(process,signal.SIGTERM)
            try:
                process.wait(timeout=graceful_seconds)
            except subprocess.TimeoutExpired:
                _signal_process(process,signal.SIGKILL)
                forced_kill=True
                process.wait()
        record.update(state="watcher_error",watcher_error=f"{type(exc).__name__}: {exc}")
        record.update(ended_at_utc=_utc_now(),elapsed_seconds=time.monotonic()-started)
        if log_path.is_file():
            record["log_sha256"]=_sha256(log_path)
        _write_record(record_path,record)
        raise

    if not timed_out and command_finished-started>deadline_seconds:
        timed_out=True
        record["deadline_overrun_observed_after_exit"]=True

    if timed_out:
        state="timed_out"
    elif interrupted:
        state="interrupted"
    else:
        state="complete" if return_code==0 else "failed"
    record.update(state=state,command_exit_code=return_code,
                  ended_at_utc=_utc_now(),elapsed_seconds=command_finished-started,
                  elapsed_wall_seconds=max(0,time.time()-started_wall),
                  forced_kill=forced_kill,
                  log_sha256=_sha256(log_path) if log_path.is_file() else None)
    _write_record(record_path,record)
    print("Job output tail:\n"+_tail(log_path),flush=True)
    print(f"Job watcher: {state}; command exit={return_code}; runtime/session left untouched.",flush=True)
    if state!="complete":
        return 124 if timed_out else (130 if interrupted else (return_code or 1))
    return 0


def main(argv=None):
    """CLI entry point for supervised F1/profile jobs on Linux GPU VMs."""
    import argparse

    parser=argparse.ArgumentParser(description=__doc__)
    subparsers=parser.add_subparsers(dest="action",required=True)
    run_parser=subparsers.add_parser("run",help="run one command under a cooperative deadline")
    run_parser.add_argument("--record-path",required=True)
    run_parser.add_argument("--log-path",required=True)
    run_parser.add_argument("--deadline-seconds",required=True,type=int)
    run_parser.add_argument("--poll-seconds",type=int,default=15)
    run_parser.add_argument("--graceful-seconds",type=int,default=30)
    run_parser.add_argument("--cwd")
    run_parser.add_argument("command",nargs=argparse.REMAINDER,
                            help="command argv after --; no shell is used")
    verify_parser=subparsers.add_parser("verify",help="verify a completed watch record and exact log")
    verify_parser.add_argument("--record-path",required=True)
    verify_parser.add_argument("--log-path",required=True)
    verify_parser.add_argument("--deadline-seconds",required=True,type=int)
    args=parser.parse_args(argv)
    if args.action=="verify":
        record=verify_watched_job(args.record_path,args.log_path,
                                  deadline_seconds=args.deadline_seconds)
        print(json.dumps(record,ensure_ascii=False,sort_keys=True))
        return 0
    command=args.command[1:] if args.command[:1]==["--"] else args.command
    if not command:
        parser.error("run requires a command argv after --")
    return run_watched(command,record_path=args.record_path,log_path=args.log_path,
                       deadline_seconds=args.deadline_seconds,poll_seconds=args.poll_seconds,
                       graceful_seconds=args.graceful_seconds,cwd=args.cwd)


if __name__=="__main__":
    raise SystemExit(main())
