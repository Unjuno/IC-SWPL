import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from src.distribution import Controller
from src.run import (atomic_torch_save, file_sha, load_training_state,
                     make_adamw, metrics_chain_digest, metrics_chain_next, rng_for,
                     save_training_state, audit_training_checkpoint, persist_training_checkpoint_audit, code_tree_sha,
                     git_head, training_data_sha, rng_state, restore_rng_state)
from src.data import digest, read_json, write_json
import src.run as run_module


def test_train_cli_records_failed_status_on_sigterm(tmp_path,monkeypatch):
    monkeypatch.setattr(sys,"argv",["src.run","train","--config","fixture.json",
        "--data","fixture-data","--out",str(tmp_path),"--arm","swpl_corr",
        "--seed","3","--device","cpu","--approval-reference","fixture",
        "--approved-total-runtime-seconds","14400","--approved-command-budget-seconds","9000",
        "--approval-scope-started-unix-seconds",str(int(time.time())),
        "--approval-ledger",str(tmp_path/"approval.json"),"--approval-job","minimum_train",
        "--profile-results","profile.json",
        "--optimization-decision","decision.json"])
    import src.approval_budget as approval_budget
    monkeypatch.setattr(approval_budget,"reserve",lambda *args,**kwargs:"fixture-entry")
    monkeypatch.setattr(approval_budget,"finish",lambda *args,**kwargs:None)
    monkeypatch.setattr(run_module,"read_config",lambda _: {"max_job_seconds":2700})
    monkeypatch.setattr(run_module,"guard",lambda config,args: None)
    monkeypatch.setattr(run_module,"initialize_run",lambda args,config: tmp_path)
    monkeypatch.setattr(run_module,"check_deadline",lambda args: None)
    def request_sigterm(args,config,out):
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM,None)
    monkeypatch.setattr(run_module,"train",request_sigterm)
    previous=signal.getsignal(signal.SIGTERM)
    with pytest.raises(KeyboardInterrupt,match="preserving completed checkpoints"):
        run_module.main()
    assert read_json(tmp_path/"status.json")=={
        "state":"failed","error":"KeyboardInterrupt",
        "message":"SIGTERM received; finalizing the approved job and preserving completed checkpoints"}
    assert signal.getsignal(signal.SIGTERM)==previous
    assert read_json(tmp_path/"checkpoint_audit.json")["state"]=="failed"


def test_train_cli_audits_checkpoint_after_terminal_status_and_budget_finish(tmp_path,monkeypatch):
    import src.approval_budget as approval_budget
    out=tmp_path/"train_run"
    events=[]
    monkeypatch.setattr(sys,"argv",["src.run","train","--config","fixture.json",
        "--data","fixture-data","--out",str(out),"--arm","swpl_corr",
        "--seed","101","--device","cuda","--approval-reference","fixture",
        "--approved-total-runtime-seconds","14400","--approved-command-budget-seconds","9000",
        "--approval-scope-started-unix-seconds",str(int(time.time())),
        "--approval-ledger",str(tmp_path/"approval.json"),"--approval-job","minimum_train",
        "--profile-results","profile.json","--optimization-decision","decision.json"])
    monkeypatch.setattr(approval_budget,"reserve",lambda *args,**kwargs:"fixture-entry")
    monkeypatch.setattr(approval_budget,"finish",lambda *args,**kwargs:events.append("budget-finished"))
    monkeypatch.setattr(run_module,"read_config",lambda _: {"max_job_seconds":2700})
    monkeypatch.setattr(run_module,"guard",lambda config,args:None)
    def initialize(args,config):
        out.mkdir()
        return out
    monkeypatch.setattr(run_module,"initialize_run",initialize)
    monkeypatch.setattr(run_module,"check_deadline",lambda args:None)
    monkeypatch.setattr(run_module,"train",lambda args,config,folder:None)
    def persist(folder):
        folder=Path(folder)
        assert read_json(folder/"status.json")["state"]=="complete"
        events.append("checkpoint-audited")
        record={"state":"passed"}
        write_json(folder/"checkpoint_audit.json",record)
        return record
    monkeypatch.setattr(run_module,"persist_training_checkpoint_audit",persist)

    run_module.main()
    assert events==["budget-finished","checkpoint-audited"]
    assert read_json(out/"checkpoint_audit.json")["state"]=="passed"


@pytest.mark.skipif(os.name=="nt",reason="Windows terminate() bypasses Python SIGTERM handlers")
def test_train_cli_survives_delivered_process_sigterm(tmp_path):
    repo=Path(__file__).resolve().parents[3]
    out=tmp_path/"signal_run"
    script='''
import os, signal, sys
from pathlib import Path
import src.run as run
import src.approval_budget as budget
budget.reserve=lambda *args,**kwargs:"fixture-entry"
budget.finish=lambda *args,**kwargs:None
out=Path(sys.argv.pop())
out.mkdir()
sys.argv=["src.run","train","--config","fixture.json","--data","fixture-data",
 "--out",str(out),"--arm","swpl_corr","--seed","3","--device","cpu",
 "--approval-reference","fixture","--approved-total-runtime-seconds","14400",
 "--approved-command-budget-seconds","9000","--approval-ledger",str(out.parent/"approval.json"),
 "--approval-scope-started-unix-seconds",str(int(__import__("time").time())),
 "--approval-job","minimum_train",
 "--profile-results","profile.json","--optimization-decision","decision.json"]
run.read_config=lambda _: {"max_job_seconds":2700}
run.guard=lambda config,args: None
run.initialize_run=lambda args,config: out
run.check_deadline=lambda args: None
def interrupt(args,config,destination):
 print("READY",flush=True)
 os.kill(os.getpid(),signal.SIGTERM)
run.train=interrupt
run.main()
'''
    process=subprocess.Popen([sys.executable,"-c",script,str(out)],cwd=repo/"experiments"/"qwen",
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    ready=process.stdout.readline().strip()
    assert ready=="READY"
    _,stderr=process.communicate(timeout=15)
    assert process.returncode!=0
    status=read_json(out/"status.json")
    assert status["state"]=="failed"
    assert status["error"]=="KeyboardInterrupt"
    assert "preserving completed checkpoints" in status["message"]


def test_streaming_checkpoint_hash_matches_bytes_and_failed_write_preserves_old(tmp_path,monkeypatch):
    path=tmp_path/"checkpoint.pt"
    sha=atomic_torch_save({"step":1,"tensor":torch.arange(32)},path)
    assert sha==file_sha(path)
    original=path.read_bytes()
    def fail_save(payload,writer):
        writer.write(b"partial checkpoint")
        raise OSError("simulated checkpoint write failure")
    monkeypatch.setattr(torch,"save",fail_save)
    with pytest.raises(OSError,match="simulated checkpoint write failure"):
        atomic_torch_save({"step":2},path)
    assert path.read_bytes()==original
    assert not path.with_name(path.name+".tmp").exists()


def _advance(model, optimizer, count, order_rng, order, cursor,*,step_start=0,metrics=None):
    for offset in range(count):
        if cursor == len(order):
            order_rng.shuffle(order)
            cursor = 0
        optimizer.zero_grad(set_to_none=True)
        index = order[cursor]
        cursor += 1
        x = torch.randn(5, 3) + random.random() + float(np.random.random()) + index / 10
        loss = model(x).square().mean()
        loss.backward()
        optimizer.step()
        if metrics is not None:
            metrics.append((json.dumps({"step":step_start+offset+1,"row":index,
                "loss":float(loss.detach())},sort_keys=True,separators=(",",":"))+"\n").encode())
    return order_rng, order, cursor


@pytest.mark.parametrize("backend", ["default", "fused"])
def test_interrupted_resume_matches_uninterrupted(tmp_path, backend):
    torch.manual_seed(17)
    random.seed(17)
    np.random.seed(17)
    full = nn.Linear(3, 2)
    full_opt = make_adamw(full.parameters(), lr=0.003, weight_decay=0.01, backend=backend)
    full_rng = random.Random(23)
    full_order = list(range(8))
    full_rng.shuffle(full_order)
    full_metrics=[]
    full_rng, full_order, full_cursor = _advance(
        full, full_opt, 19, full_rng, full_order, 0,metrics=full_metrics)
    full_global_rng_state=run_module.rng_state()

    torch.manual_seed(17)
    random.seed(17)
    np.random.seed(17)
    partial = nn.Linear(3, 2)
    partial_opt = make_adamw(partial.parameters(), lr=0.003, weight_decay=0.01, backend=backend)
    order_rng = random.Random(23)
    order = list(range(8))
    order_rng.shuffle(order)
    partial_metrics=[]
    order_rng, order, cursor = _advance(
        partial, partial_opt, 7, order_rng, order, 0,metrics=partial_metrics)
    log = tmp_path / "train_metrics.jsonl"
    partial_prefix=b"".join(partial_metrics)
    assert partial_prefix==b"".join(full_metrics[:7])
    log.write_bytes(partial_prefix)
    base = tmp_path / "training_state.pt"
    checkpoint_sha,checkpoint_bytes = save_training_state(base, controller=partial, optimizer=partial_opt, step=7,
                        order=order, cursor=cursor, skipped=0, tokens=9,
                        order_rng=order_rng, metrics_offset=len(partial_prefix),
                        metrics_sha=metrics_chain_digest(partial_prefix),
                        config_sha="c"*64, base_sha="b"*64,
                        data_sha="d"*64, code_sha="e"*64)
    generation = next(tmp_path.glob("training_state.step00000007.*.pt"))
    assert checkpoint_bytes == generation.stat().st_size
    assert checkpoint_sha == file_sha(generation)
    # Simulate complete uncheckpointed records followed by a torn write after
    # the durable checkpoint prefix. Resume must use only the recorded prefix.
    log.write_bytes(partial_prefix+b"".join(full_metrics[7:9])+b'{"step":10,"partial":')

    # Fresh initialization deliberately consumes RNG; restoring the snapshot must undo it.
    resumed = nn.Linear(3, 2)
    resumed_opt = make_adamw(resumed.parameters(), lr=0.003, weight_decay=0.01, backend=backend)
    state = load_training_state(base, controller=resumed, optimizer=resumed_opt,
                                config_sha="c"*64, base_sha="b"*64,
                                data_sha="d"*64, code_sha="e"*64,
                                device=torch.device("cpu"))
    resumed_order_rng = random.Random()
    resumed_order_rng.setstate(state["order_rng"])
    assert state["metrics_offset"]==len(partial_prefix)
    assert state["metrics_sha"]==metrics_chain_digest(partial_prefix)
    recovered_prefix=log.read_bytes()[:state["metrics_offset"]]
    assert recovered_prefix==partial_prefix
    assert metrics_chain_digest(recovered_prefix)==state["metrics_sha"]
    resumed_metrics=[]
    resumed_order_rng, resumed_order, resumed_cursor = _advance(
        resumed, resumed_opt, 12, resumed_order_rng, state["order"], state["cursor"],
        step_start=state["step"],metrics=resumed_metrics)
    for a, b in zip(full.parameters(), resumed.parameters()):
        assert torch.equal(a, b)
    assert full_cursor == resumed_cursor
    assert full_order == resumed_order
    assert full_rng.getstate() == resumed_order_rng.getstate()
    resumed_log=recovered_prefix+b"".join(resumed_metrics)
    expected_log=b"".join(full_metrics)
    assert resumed_log==expected_log
    assert len(resumed_log)==len(expected_log)
    assert metrics_chain_digest(resumed_log)==metrics_chain_digest(expected_log)
    for full_parameter,resumed_parameter in zip(full.parameters(),resumed.parameters()):
        for key,value in full_opt.state[full_parameter].items():
            restored=resumed_opt.state[resumed_parameter][key]
            if isinstance(value,torch.Tensor):
                assert torch.equal(value,restored)
            else:
                assert value==restored
    resumed_global_rng_state=run_module.rng_state()
    assert random.getstate()==full_global_rng_state["python"]==resumed_global_rng_state["python"]
    numpy_state=np.random.get_state()
    for actual,expected in ((numpy_state,full_global_rng_state["numpy"]),
                            (numpy_state,resumed_global_rng_state["numpy"])):
        assert actual[0]==expected[0] and np.array_equal(actual[1],expected[1])
        assert actual[2:]==expected[2:]
    assert torch.equal(torch.get_rng_state(),full_global_rng_state["torch_cpu"])
    assert torch.equal(torch.get_rng_state(),resumed_global_rng_state["torch_cpu"])
    if full_global_rng_state["torch_cuda"] is not None:
        assert all(torch.equal(actual,expected) for actual,expected in zip(
            full_global_rng_state["torch_cuda"],resumed_global_rng_state["torch_cuda"]))


def test_metrics_chain_is_incremental_and_rejects_partial_or_tampered_lines():
    import hashlib
    first=b'{"step":1}\n'
    second=b'{"step":2}\n'
    chain=metrics_chain_next(hashlib.sha256(b"").hexdigest(),first)
    chain=metrics_chain_next(chain,second)
    assert chain==metrics_chain_digest(first+second)
    assert chain!=metrics_chain_digest(first+b'{"step":3}\n')
    with pytest.raises(ValueError,match="complete line"):
        metrics_chain_digest(first+b'{"step":2}')
    with pytest.raises(ValueError,match="invalid metrics chain input"):
        metrics_chain_next(chain,b"incomplete")


def test_checkpoint_restore_reproduces_controller_mean_and_sampled_weights(tmp_path):
    torch.manual_seed(29)
    base = torch.randn(4, 5)
    prompt = torch.randn(3)
    controller = Controller(4, 5, 3, d=2, chunk=4)
    optimizer = torch.optim.AdamW(controller.parameters(), lr=1e-3)
    sampled = controller.effective(base, prompt, .08, rng_for("cpu", 101, "train", 1))
    sampled.square().mean().backward()
    optimizer.step()

    expected_sample = controller.effective(base, prompt, .08, rng_for("cpu", 101, "eval", "example", 0))
    expected_mean = controller.effective(base, prompt, .08, rng_for("cpu", 101, "mean"), mode="mean")
    metrics_sha = __import__("hashlib").sha256(b"").hexdigest()
    checkpoint = tmp_path / "controller.pt"
    checkpoint_sha,checkpoint_bytes = save_training_state(checkpoint, controller=controller, optimizer=optimizer, step=1,
                        order=[0, 1], cursor=1, skipped=0, tokens=2,
                        order_rng=random.Random(3), metrics_offset=0, metrics_sha=metrics_sha,
                        config_sha="c"*64, base_sha="b"*64, data_sha="d"*64, code_sha="e"*64)
    generation = next(tmp_path.glob("controller.step00000001.*.pt"))
    assert len(checkpoint_sha)==64 and checkpoint_bytes == generation.stat().st_size

    restored = Controller(4, 5, 3, d=2, chunk=4)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    state = load_training_state(checkpoint, controller=restored, optimizer=restored_optimizer,
                                config_sha="c"*64, base_sha="b"*64, data_sha="d"*64,
                                code_sha="e"*64, device=torch.device("cpu"))
    assert state["step"] == 1
    actual_sample = restored.effective(base, prompt, .08, rng_for("cpu", 101, "eval", "example", 0))
    actual_mean = restored.effective(base, prompt, .08, rng_for("cpu", 101, "mean"), mode="mean")
    assert torch.equal(actual_sample, expected_sample)
    assert torch.equal(actual_mean, expected_mean)


def test_resume_rejects_corruption_and_provenance_mismatch(tmp_path):
    model = nn.Linear(2, 1)
    opt = torch.optim.AdamW(model.parameters())
    order_rng = random.Random(1)
    path = tmp_path / "training_state.pt"
    save_training_state(path, controller=model, optimizer=opt, step=1,
                        order=[0, 1], cursor=1, skipped=0, tokens=2,
                        order_rng=order_rng, metrics_offset=0,
                        metrics_sha=__import__("hashlib").sha256(b"").hexdigest(),
                        config_sha="c"*64, base_sha="b"*64,
                        data_sha="d"*64, code_sha="e"*64)
    save_training_state(path, controller=model, optimizer=opt, step=2,
                        order=[0, 1], cursor=2, skipped=0, tokens=4,
                        order_rng=order_rng, metrics_offset=0,
                        metrics_sha=__import__("hashlib").sha256(b"").hexdigest(),
                        config_sha="c"*64, base_sha="b"*64,
                        data_sha="d"*64, code_sha="e"*64)
    with pytest.raises(ValueError, match="provenance"):
        load_training_state(path, controller=model, optimizer=opt,
                            config_sha="x"*64, base_sha="b"*64,
                            data_sha="d"*64, code_sha="e"*64,
                            device=torch.device("cpu"))
    latest = (tmp_path / "training_state.pt.latest").read_text().strip()
    with (tmp_path / latest).open("ab") as f:
        f.write(b"corrupt")
    restored = load_training_state(path, controller=model, optimizer=opt,
                                   config_sha="c"*64, base_sha="b"*64,
                                   data_sha="d"*64, code_sha="e"*64,
                                   device=torch.device("cpu"))
    assert restored["step"] == 1


@pytest.mark.parametrize("corruption", ["unreadable", "controller", "optimizer", "rng", "provenance"])
def test_resume_falls_back_from_checksum_valid_but_unrestorable_latest(tmp_path, corruption):
    model=nn.Linear(2,1)
    optimizer=torch.optim.AdamW(model.parameters())
    order_rng=random.Random(13)
    path=tmp_path/"training_state.pt"
    kwargs=dict(controller=model,optimizer=optimizer,order=[0,1],cursor=0,skipped=0,tokens=2,
        order_rng=order_rng,metrics_offset=0,metrics_sha=hashlib.sha256(b"").hexdigest(),
        config_sha="c"*64,base_sha="b"*64,data_sha="d"*64,code_sha="e"*64)
    save_training_state(path,step=1,**kwargs)
    save_training_state(path,step=2,**kwargs)
    latest=(tmp_path/"training_state.pt.latest").read_text(encoding="ascii").strip()
    generation=tmp_path/latest
    if corruption=="unreadable":
        generation.write_bytes(b"not a torch checkpoint")
    else:
        payload=torch.load(generation,map_location="cpu",weights_only=False)
        if corruption=="controller":
            payload["controller"]={}
        elif corruption=="optimizer":
            payload["optimizer"]["param_groups"]=[]
        elif corruption=="rng":
            payload["rng"]["python"]="invalid RNG state"
        elif corruption=="provenance":
            payload["config_sha"]="f"*64
        torch.save(payload,generation)
    Path(str(generation)+".sha256").write_text(
        f"{file_sha(generation)}  {generation.name}\n",encoding="ascii")

    state=load_training_state(path,controller=model,optimizer=optimizer,
        config_sha="c"*64,base_sha="b"*64,data_sha="d"*64,code_sha="e"*64,
        device=torch.device("cpu"))
    assert state["step"]==1
    restored=state["_restored_checkpoint"]
    assert restored["generation"].startswith("training_state.step00000001.")
    assert restored["sha256"]==file_sha(tmp_path/restored["generation"])


def test_resume_falls_back_when_latest_checkpoint_log_prefix_is_invalid(tmp_path):
    run_dir=tmp_path/"run"
    run_dir.mkdir()
    model=nn.Linear(2,1)
    optimizer=torch.optim.AdamW(model.parameters())
    order_rng=random.Random(14)
    path=run_dir/"training_state.pt"
    first=(json.dumps({"step":1})+"\n").encode()
    second=(json.dumps({"step":2})+"\n").encode()
    (run_dir/"train_metrics.jsonl").write_bytes(first+second)
    (run_dir/"run.json").write_text("{}",encoding="utf-8")
    kwargs=dict(controller=model,optimizer=optimizer,order=[0,1],skipped=0,tokens=2,
        order_rng=order_rng,config_sha="c"*64,base_sha="b"*64,
        data_sha="d"*64,code_sha="e"*64)
    save_training_state(path,step=1,cursor=1,metrics_offset=len(first),
        metrics_sha=metrics_chain_digest(first),**kwargs)
    save_training_state(path,step=2,cursor=2,metrics_offset=len(first+second),
        metrics_sha=metrics_chain_digest(first+second),**kwargs)
    (run_dir/"train_metrics.jsonl").write_bytes(first+b'{"step":2,"tampered":true}\n')

    state=load_training_state(path,controller=model,optimizer=optimizer,
        config_sha="c"*64,base_sha="b"*64,data_sha="d"*64,code_sha="e"*64,
        device=torch.device("cpu"))
    assert state["step"]==1
    assert state["_restored_checkpoint"]["generation"].startswith("training_state.step00000001.")


def test_resume_recovers_when_latest_pointer_is_missing_corrupt_or_stale(tmp_path):
    model = nn.Linear(2, 1)
    opt = torch.optim.AdamW(model.parameters())
    order_rng = random.Random(9)
    path = tmp_path / "training_state.pt"
    for step in (1, 2):
        save_training_state(path, controller=model, optimizer=opt, step=step,
                            order=[0, 1], cursor=step, skipped=0, tokens=2*step,
                            order_rng=order_rng, metrics_offset=0,
                            metrics_sha=__import__("hashlib").sha256(b"").hexdigest(),
                            config_sha="c"*64, base_sha="b"*64,
                            data_sha="d"*64, code_sha="e"*64)
    latest = tmp_path / "training_state.pt.latest"

    def resume():
        return load_training_state(path, controller=model, optimizer=opt,
                                  config_sha="c"*64, base_sha="b"*64,
                                  data_sha="d"*64, code_sha="e"*64,
                                  device=torch.device("cpu"))

    latest.unlink()
    assert resume()["step"] == 2
    latest.write_text("../outside.pt\n", encoding="ascii")
    assert resume()["step"] == 2
    latest.write_text("training_state.step00000001.pt\n", encoding="ascii")
    assert resume()["step"] == 2
    generation = next(tmp_path.glob("training_state.step00000002.*.pt"))
    Path(str(generation)+".sha256").write_text("", encoding="ascii")
    assert resume()["step"] == 1


def test_failed_new_generation_publication_preserves_previous_resume(tmp_path, monkeypatch):
    model = nn.Linear(2, 1)
    opt = torch.optim.AdamW(model.parameters())
    order_rng = random.Random(4)
    path = tmp_path / "training_state.pt"
    kwargs = dict(controller=model, optimizer=opt, order=[0, 1], cursor=1,
                  skipped=0, tokens=2, order_rng=order_rng, metrics_offset=0,
                  metrics_sha=__import__("hashlib").sha256(b"").hexdigest(),
                  config_sha="c"*64, base_sha="b"*64,
                  data_sha="d"*64, code_sha="e"*64)
    save_training_state(path, step=1, **kwargs)
    original_replace = run_module.os.replace

    def fail_checksum_publish(source, destination):
        if str(destination).endswith(".sha256"):
            raise OSError("simulated checksum publication failure")
        return original_replace(source, destination)

    monkeypatch.setattr(run_module.os, "replace", fail_checksum_publish)
    with pytest.raises(OSError, match="checksum publication failure"):
        save_training_state(path, step=1, **kwargs)
    monkeypatch.setattr(run_module.os, "replace", original_replace)

    # A later successful update must not let the checksum-less orphan consume
    # the fallback slot; damage the newest generation to exercise that slot.
    save_training_state(path, step=2, **kwargs)
    newest = next(tmp_path.glob("training_state.step00000002.*.pt"))
    newest.write_bytes(newest.read_bytes()+b"damaged")

    state = load_training_state(path, controller=model, optimizer=opt,
                                config_sha="c"*64, base_sha="b"*64,
                                data_sha="d"*64, code_sha="e"*64,
                                device=torch.device("cpu"))
    assert state["step"] == 1
    assert not any(p.exists() for p in tmp_path.glob("training_state.step00000001.*.pt")
                   if not Path(str(p)+".sha256").exists())


def test_save_preserves_latest_payload_when_sidecar_visibility_lags(tmp_path,monkeypatch):
    model=nn.Linear(2,1)
    optimizer=torch.optim.AdamW(model.parameters())
    order_rng=random.Random(17)
    path=tmp_path/"training_state.pt"
    (tmp_path/"train_metrics.jsonl").write_bytes(b"")
    kwargs=dict(controller=model,optimizer=optimizer,order=[0,1],skipped=0,tokens=0,
        order_rng=order_rng,metrics_offset=0,metrics_sha=hashlib.sha256(b"").hexdigest(),
        config_sha="c"*64,base_sha="b"*64,data_sha="d"*64,code_sha="e"*64)
    save_training_state(path,step=0,cursor=0,**kwargs)

    original_replace=run_module.os.replace
    original_is_file=Path.is_file
    lagged_sidecar={"path":None,"hide_new":False}
    def delayed_visibility_replace(source,destination):
        result=original_replace(source,destination)
        if str(destination).endswith(".sha256") and lagged_sidecar["hide_new"]:
            lagged_sidecar["path"]=Path(destination)
        return result
    def lagged_is_file(candidate):
        if candidate==lagged_sidecar["path"]:
            return False
        return original_is_file(candidate)
    monkeypatch.setattr(run_module.os,"replace",delayed_visibility_replace)
    monkeypatch.setattr(Path,"is_file",lagged_is_file)
    lagged_sidecar["hide_new"]=True
    first_record=b'{"step":1}\n'
    (tmp_path/"train_metrics.jsonl").write_bytes(first_record)
    kwargs.update(metrics_offset=len(first_record),metrics_sha=metrics_chain_digest(first_record))
    save_training_state(path,step=1,cursor=1,**kwargs)
    previous=(tmp_path/"training_state.pt.latest").read_text(encoding="ascii").strip()
    assert previous.startswith("training_state.step00000001.")
    lagged_sidecar["path"]=Path(str(tmp_path/previous)+".sha256")
    lagged_sidecar["hide_new"]=False
    second_record=first_record+b'{"step":2}\n'
    (tmp_path/"train_metrics.jsonl").write_bytes(second_record)
    kwargs.update(metrics_offset=len(second_record),metrics_sha=metrics_chain_digest(second_record))
    save_training_state(path,step=2,cursor=0,**kwargs)
    monkeypatch.setattr(Path,"is_file",original_is_file)
    monkeypatch.setattr(run_module.os,"replace",original_replace)

    latest=(tmp_path/"training_state.pt.latest").read_text(encoding="ascii").strip()
    assert latest.startswith("training_state.step00000002.")
    previous_generation=tmp_path/previous
    assert previous_generation.is_file() and Path(str(previous_generation)+".sha256").is_file()
    newest=tmp_path/latest
    assert newest.is_file() and Path(str(newest)+".sha256").is_file()
    newest.write_bytes(newest.read_bytes()+b"simulated corruption after publication")
    state=load_training_state(path,controller=model,optimizer=optimizer,
        config_sha="c"*64,base_sha="b"*64,data_sha="d"*64,code_sha="e"*64,
        device=torch.device("cpu"))
    assert state["step"]==1


def test_restore_after_checkpoint_retention_delete_failure(tmp_path,monkeypatch):
    model=nn.Linear(2,1)
    optimizer=torch.optim.AdamW(model.parameters())
    path=tmp_path/"training_state.pt"
    log=tmp_path/"train_metrics.jsonl"
    order_rng=random.Random(19)
    records=b""
    kwargs=dict(controller=model,optimizer=optimizer,order=[0,1],cursor=0,skipped=0,tokens=0,
        order_rng=order_rng,metrics_offset=0,metrics_sha=metrics_chain_digest(records),
        config_sha="c"*64,base_sha="b"*64,data_sha="d"*64,code_sha="e"*64)
    log.write_bytes(records)
    save_training_state(path,step=0,**kwargs)
    for step in (1,2):
        record=(json.dumps({"step":step})+"\n").encode()
        records+=record
        log.write_bytes(records)
        kwargs.update(metrics_offset=len(records),metrics_sha=metrics_chain_digest(records),
                      cursor=step)
        if step==2:
            old=next(tmp_path.glob("training_state.step00000000.*.pt"))
            original_unlink=Path.unlink
            def fail_old_generation(candidate,*args,**options):
                if candidate==old:
                    raise OSError("simulated retention cleanup failure")
                return original_unlink(candidate,*args,**options)
            monkeypatch.setattr(Path,"unlink",fail_old_generation)
            with pytest.raises(OSError,match="retention cleanup failure"):
                save_training_state(path,step=step,**kwargs)
            monkeypatch.setattr(Path,"unlink",original_unlink)
        else:
            save_training_state(path,step=step,**kwargs)

    def restore():
        return load_training_state(path,controller=model,optimizer=optimizer,
            config_sha="c"*64,base_sha="b"*64,data_sha="d"*64,code_sha="e"*64,
            device=torch.device("cpu"))
    assert restore()["step"]==2
    latest=(tmp_path/"training_state.pt.latest").read_text(encoding="ascii").strip()
    newest=tmp_path/latest
    newest.write_bytes(newest.read_bytes()+b"corrupt after cleanup error")
    assert restore()["step"]==1


def _make_auditable_run(folder, *, status="failed", complete_artifact=False, log_tail=b"",
                       checkpoint_step=1, record_step=None):
    folder.mkdir()
    config={"steps":1,"shape":[2,3],"copula_dim":1,"chunk":4,
            "initial_support_fraction":.25,"lora_rank":2,"lr":.003,
            "sft_lr":.001,"weight_decay":.01,"optimizer_backend":"default"}
    manifest={"source":{"dataset":"synthetic"},"files":{"train":"a"*64,"dev":"b"*64}}
    model=Controller(2,3,2,d=1,chunk=4)
    optimizer=make_adamw(model.parameters(),lr=config["lr"],weight_decay=config["weight_decay"],backend="default")
    if checkpoint_step:
        optimizer.zero_grad(set_to_none=True)
        sum(parameter.square().mean() for parameter in model.parameters()).backward()
        optimizer.step()
    record=(json.dumps({"step":checkpoint_step if record_step is None else record_step})+"\n").encode() if checkpoint_step else b""
    (folder/"train_metrics.jsonl").write_bytes(record+log_tail)
    config_sha=digest(config)
    data_sha=training_data_sha(manifest)
    code_sha=code_tree_sha()
    base_sha="c"*64
    save_training_state(folder/"training_state.pt",controller=model,optimizer=optimizer,
        step=checkpoint_step,order=[0],cursor=0,skipped=0,tokens=2*checkpoint_step,order_rng=random.Random(5),
        metrics_offset=len(record),metrics_sha=metrics_chain_digest(record),
        config_sha=config_sha,base_sha=base_sha,data_sha=data_sha,code_sha=code_sha)
    write_json(folder/"config.json",config)
    write_json(folder/"data_manifest.json",manifest)
    write_json(folder/"run.json",{"command":"train","arm":"swpl_corr","seed":7,
        "config_sha":config_sha,"git_commit":git_head(),"code_tree_sha":code_sha,
        "base_sha":base_sha})
    write_json(folder/"status.json",{"state":status})
    if complete_artifact:
        artifact=folder/"controller.safetensors"
        artifact.write_bytes(b"synthetic inference artifact")
        write_json(folder/"checkpoint.json",{"arm":"swpl_corr","seed":7,
            "config_sha":config_sha,"git_commit":git_head(),"code_tree_sha":code_sha,
            "base_sha":base_sha,"artifact_sha":file_sha(artifact)})
    return model,optimizer,manifest,config


def test_pre_shutdown_audit_verifies_checkpoint_log_and_completed_artifact(tmp_path):
    initial=tmp_path/"initial"
    model,optimizer,manifest,config=_make_auditable_run(initial,checkpoint_step=0)
    audit=audit_training_checkpoint(initial)
    assert audit["status"]=="failed" and audit["step"]==0
    restored=Controller(2,3,2,d=1,chunk=4)
    restored_optimizer=make_adamw(restored.parameters(),lr=config["lr"],weight_decay=config["weight_decay"],backend="default")
    rng_before=rng_state()
    try:
        state=load_training_state(initial/"training_state.pt",controller=restored,
            optimizer=restored_optimizer,config_sha=digest(config),base_sha="c"*64,
            data_sha=training_data_sha(manifest),code_sha=code_tree_sha(),device=torch.device("cpu"))
        assert state["step"]==audit["step"]==0
        for expected,actual in zip(model.parameters(),restored.parameters()):
            assert torch.equal(expected,actual)
    finally:
        restore_rng_state(rng_before)

    failed=tmp_path/"failed"
    _make_auditable_run(failed,log_tail=b'{"step":2,"uncommitted":true}\n')
    audit=audit_training_checkpoint(failed)
    assert audit["status"]=="failed" and audit["step"]==1
    assert audit["uncheckpointed_log_bytes"]>0
    assert audit["fallback_generation"] is False

    complete=tmp_path/"complete"
    _make_auditable_run(complete,status="complete",complete_artifact=True)
    audit=audit_training_checkpoint(complete)
    assert audit["status"]=="complete" and audit["step"]==1
    assert audit["inference_artifact_sha256"]==file_sha(complete/"controller.safetensors")


def test_training_cli_shutdown_audit_record_is_persisted(tmp_path):
    run_dir=tmp_path/"audited"
    _make_auditable_run(run_dir,status="failed")
    record=persist_training_checkpoint_audit(run_dir)
    assert record["state"]=="passed"
    assert record["result"]["step"]==1
    assert read_json(run_dir/"checkpoint_audit.json")==record

    generation=(run_dir/"training_state.pt.latest").read_text(encoding="ascii").strip()
    (run_dir/generation).write_bytes(b"corrupted")
    record=persist_training_checkpoint_audit(run_dir)
    assert record["state"]=="failed"
    assert "checksum-valid optimizer checkpoint" in record["message"]


def test_pre_shutdown_audit_verifies_selected_resume_source_checkpoint(tmp_path):
    source=tmp_path/"source"
    _make_auditable_run(source,status="running")
    resumed=tmp_path/"resumed"
    _make_auditable_run(resumed,status="failed")
    generation=(source/"training_state.pt.latest").read_text(encoding="ascii").strip()
    source_artifact=source/generation
    run=read_json(resumed/"run.json")
    run["resume_from"]=str(source)
    run["resume_checkpoint"]={"generation":generation,"sha256":file_sha(source_artifact)}
    write_json(resumed/"run.json",run)

    audit=audit_training_checkpoint(resumed)
    assert audit["status"]=="failed" and audit["step"]==1

    source_artifact.write_bytes(source_artifact.read_bytes()+b"changed after resume")
    with pytest.raises(ValueError,match="selected resume checkpoint artifact"):
        audit_training_checkpoint(resumed)


def test_checkpoint_restores_in_independent_process(tmp_path):
    repo=Path(__file__).resolve().parents[3]
    run_dir=tmp_path/"cross_process"
    model, optimizer, _, _ = _make_auditable_run(run_dir, status="failed",checkpoint_step=1)
    expected_sha=hashlib.sha256(b"".join(
        parameter.detach().cpu().numpy().tobytes() for parameter in model.parameters())).hexdigest()
    expected_optimizer_steps=sorted(int(state["step"].item())
                                    for state in optimizer.state.values())
    script=r'''import hashlib, json, sys
from pathlib import Path
import torch
from torch import nn
from src.data import digest, read_json
from src.run import (audit_training_checkpoint, code_tree_sha, load_training_state,
    make_adamw, training_data_sha)
folder=Path(sys.argv[1]); audit=audit_training_checkpoint(folder)
config=read_json(folder/"config.json"); manifest=read_json(folder/"data_manifest.json")
from src.distribution import Controller
model=Controller(2,3,2,d=1,chunk=4)
torch.manual_seed(123)
optimizer=make_adamw(model.parameters(),lr=0.003,weight_decay=0.01,backend="default")
state=load_training_state(folder/"training_state.pt",controller=model,optimizer=optimizer,
    config_sha=digest(config),base_sha="c"*64,data_sha=training_data_sha(manifest),
    code_sha=code_tree_sha(),device=torch.device("cpu"))
optimizer_steps=sorted(int(state["step"].item()) for state in optimizer.state.values())
assert len(optimizer_steps)==8 and optimizer_steps==[1]*8
actual=hashlib.sha256(b"".join(
    parameter.detach().cpu().numpy().tobytes() for parameter in model.parameters())).hexdigest()
print(json.dumps({"audit_status":audit["status"],"audit_step":audit["step"],
    "restored_step":state["step"],"controller_tensor_sha256":actual,
    "optimizer_steps":optimizer_steps},sort_keys=True))
'''
    restored = subprocess.run([sys.executable, "-c", script, str(run_dir)],
        cwd=repo/"experiments/qwen", check=True, capture_output=True, text=True, timeout=90)
    result = json.loads(restored.stdout)
    assert result["audit_status"]=="failed"
    assert result["audit_step"]==result["restored_step"]==1
    assert result["controller_tensor_sha256"]==expected_sha
    assert result["optimizer_steps"]==expected_optimizer_steps==[1]*8


def test_pre_shutdown_audit_refuses_live_run_and_log_tampering(tmp_path):
    running=tmp_path/"running"
    _make_auditable_run(running,status="running")
    with pytest.raises(ValueError,match="not terminal"):
        audit_training_checkpoint(running)

    failed=tmp_path/"failed"
    _make_auditable_run(failed)
    (failed/"train_metrics.jsonl").write_bytes(b'{"step":1,"tampered":true}\n')
    with pytest.raises(ValueError,match="no restorable checkpoint generation"):
        audit_training_checkpoint(failed)

    mismatched=tmp_path/"mismatched"
    _make_auditable_run(mismatched,record_step=2)
    with pytest.raises(ValueError,match="no restorable checkpoint generation"):
        audit_training_checkpoint(mismatched)

    malformed_rng=tmp_path/"malformed_rng"
    _make_auditable_run(malformed_rng)
    generation_name=(malformed_rng/"training_state.pt.latest").read_text(encoding="ascii").strip()
    generation=malformed_rng/generation_name
    payload=torch.load(generation,map_location="cpu",weights_only=False)
    payload["rng"]["python"]="not a Python random state"
    torch.save(payload,generation)
    (Path(str(generation)+".sha256")).write_text(
        f"{file_sha(generation)}  {generation.name}\n",encoding="ascii")
    with pytest.raises(ValueError,match="no restorable checkpoint generation"):
        audit_training_checkpoint(malformed_rng)


def test_pre_shutdown_audit_falls_back_from_corrupt_latest_generation(tmp_path):
    failed=tmp_path/"failed"
    model,optimizer,manifest,config=_make_auditable_run(failed)
    record=(failed/"train_metrics.jsonl").read_bytes()+b'{"step":2}\n'
    with (failed/"train_metrics.jsonl").open("ab") as handle:
        handle.write(b'{"step":2}\n')
    save_training_state(failed/"training_state.pt",controller=model,optimizer=optimizer,
        step=2,order=[0],cursor=0,skipped=0,tokens=4,order_rng=random.Random(5),
        metrics_offset=len(record),metrics_sha=metrics_chain_digest(record),
        config_sha=digest(config),base_sha="c"*64,
        data_sha=training_data_sha(manifest),
        code_sha=code_tree_sha())
    latest=(failed/"training_state.pt.latest").read_text(encoding="ascii").strip()
    newest=failed/latest
    newest.write_bytes(newest.read_bytes()+b"corrupt")
    (failed/"training_state.pt.latest").write_bytes(b"\xff\xfe")
    audit=audit_training_checkpoint(failed)
    assert audit["status"]=="failed" and audit["step"]==1
    assert audit["fallback_generation"] is True


@pytest.mark.parametrize("corruption",["controller_shape","optimizer_shape","base_sha"])
def test_pre_shutdown_audit_and_resume_loader_choose_same_restorable_generation(
        tmp_path,corruption):
    run_dir=tmp_path/corruption
    model,optimizer,manifest,config=_make_auditable_run(run_dir)
    log=run_dir/"train_metrics.jsonl"
    first=log.read_bytes()
    records=first+b'{"step":2}\n'
    log.write_bytes(records)
    save_training_state(run_dir/"training_state.pt",controller=model,optimizer=optimizer,
        step=2,order=[0],cursor=0,skipped=0,tokens=4,order_rng=random.Random(7),
        metrics_offset=len(records),metrics_sha=metrics_chain_digest(records),
        config_sha=digest(config),base_sha="c"*64,
        data_sha=training_data_sha(manifest),code_sha=code_tree_sha())
    latest=(run_dir/"training_state.pt.latest").read_text(encoding="ascii").strip()
    newest=run_dir/latest
    payload=torch.load(newest,map_location="cpu",weights_only=False)
    if corruption=="controller_shape":
        payload["controller"]["prompt.weight"]=torch.zeros((15,2))
    elif corruption=="optimizer_shape":
        parameter_id=payload["optimizer"]["param_groups"][0]["params"][0]
        payload["optimizer"]["state"][parameter_id]["exp_avg"]=torch.zeros((99,))
    else:
        payload["base_sha"]="d"*64
    torch.save(payload,newest)
    Path(str(newest)+".sha256").write_text(
        f"{file_sha(newest)}  {newest.name}\n",encoding="ascii")

    audit=audit_training_checkpoint(run_dir)
    restored=Controller(2,3,2,d=1,chunk=4)
    restored_optimizer=make_adamw(restored.parameters(),lr=config["lr"],
        weight_decay=config["weight_decay"],backend="default")
    rng_before=rng_state()
    try:
        state=load_training_state(run_dir/"training_state.pt",controller=restored,
            optimizer=restored_optimizer,config_sha=digest(config),base_sha="c"*64,
            data_sha=training_data_sha(manifest),code_sha=code_tree_sha(),device=torch.device("cpu"))
    finally:
        restore_rng_state(rng_before)
    assert audit["step"]==state["step"]==1
    assert audit["path"].name==state["_restored_checkpoint"]["generation"]
    assert audit["fallback_generation"] is True


@pytest.mark.skipif(os.name=="nt",reason="Windows terminate() bypasses Python SIGTERM handlers")
def test_sigterm_run_audit_retains_last_restorable_checkpoint(tmp_path):
    repo=Path(__file__).resolve().parents[3]
    run_dir=tmp_path/"interrupted_training"
    _make_auditable_run(run_dir,status="running")
    script='''
import os, signal, sys
from pathlib import Path
import src.run as run
import src.approval_budget as budget
budget.reserve=lambda *args,**kwargs:"fixture-entry"
budget.finish=lambda *args,**kwargs:None
out=Path(sys.argv.pop())
sys.argv=["src.run","train","--config","fixture.json","--data","fixture-data",
 "--out",str(out),"--arm","swpl_corr","--seed","5","--device","cpu",
 "--approval-reference","fixture","--approved-total-runtime-seconds","14400",
 "--approved-command-budget-seconds","9000","--approval-ledger",str(out.parent/"approval.json"),
 "--approval-scope-started-unix-seconds",str(int(__import__("time").time())),
 "--approval-job","minimum_train",
 "--profile-results","profile.json","--optimization-decision","decision.json"]
run.read_config=lambda _: {"max_job_seconds":2700}
run.guard=lambda config,args: None
run.initialize_run=lambda args,config: out
run.check_deadline=lambda args: None
def interrupt(args,config,destination):
 print("READY",flush=True)
 os.kill(os.getpid(),signal.SIGTERM)
run.train=interrupt
run.main()
'''
    process=subprocess.Popen([sys.executable,"-c",script,str(run_dir)],
        cwd=repo/"experiments"/"qwen",stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    assert process.stdout.readline().strip()=="READY"
    _,stderr=process.communicate(timeout=15)
    assert process.returncode!=0
    audit=audit_training_checkpoint(run_dir)
    assert audit["status"]=="failed" and audit["step"]==1
    assert audit["fallback_generation"] is False
