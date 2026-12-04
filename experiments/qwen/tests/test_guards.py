"""Offline tests: no model/tokenizer/data downloads, no training."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from src.run import read_config, guard, plan_payload
from src.data import digest, manifest_key, make_row, write_json, write_jsonl, digest_bytes
from src.matrix import commands

CONFIG=Path(__file__).resolve().parents[1]/"configs"


def test_config_and_matrix():
    c=read_config(CONFIG/"f3.json")
    cmd=list(commands(c,"configs/f3.json","runs/data","runs/f3","cuda",arms=["swpl_corr","swpl_corr_ind_eval","frozen"],seeds=[101]))
    assert len(cmd)==4
    assert [x[3] for x in cmd]==["train","eval","eval","eval"]
    assert all("--execute" in x for x in cmd)
    assert "--checkpoint" not in cmd[-1]
    assert "runs/f3/train/swpl_corr_101" in cmd[2]
    with pytest.raises(ValueError):
        list(commands(c,"c","d","o","cuda",seeds=[999]))
    train_only=list(commands(c,"cfg","data","out","cuda",arms=["swpl_corr","swpl_corr_ind_eval","frozen"],seeds=[101],phase="train"))
    eval_only=list(commands(c,"cfg","data","out","cuda",arms=["swpl_corr","swpl_corr_ind_eval","frozen"],seeds=[101],phase="eval"))
    assert [x[3] for x in train_only]==["train"]
    assert [x[3] for x in eval_only]==["eval"]*3
    with pytest.raises(ValueError,match="phase"):
        list(commands(c,"cfg","data","out","cuda",phase="unknown"))


def test_no_execution_by_default():
    c=read_config(CONFIG/"f3.json")
    with pytest.raises(SystemExit):
        guard(c,SimpleNamespace(execute=False))
    with pytest.raises(ValueError):
        guard(c,SimpleNamespace(execute=True,split="test"))
    with pytest.raises(ValueError):
        guard(c,SimpleNamespace(execute=True,seed=999))


def test_execute_requires_clean_committed_checkout(monkeypatch):
    import src.run as run
    monkeypatch.setattr(run.subprocess, "check_output", lambda *a, **k: " M experiments/qwen/configs/f3.json\n")
    with pytest.raises(RuntimeError, match="dirty checkout"):
        run.require_clean_checkout()
    monkeypatch.setattr(run.subprocess, "check_output", lambda *a, **k: "")
    monkeypatch.setattr(run, "git_head", lambda: "a" * 40)
    assert run.require_clean_checkout() == "a" * 40


def test_confirm_guard(tmp_path,monkeypatch):
    import src.run as run
    c=read_config(CONFIG/"f5.template.json")
    c["confirmation_budget"]={"timing_source":"synthetic guard test","test_examples":2491,
             "train_step_seconds":.01,"eval_draw_seconds":.001,"job_overhead_seconds":1,"max_hours":100}
    monkeypatch.setattr(run,"git_head",lambda:"a"*40)
    monkeypatch.setattr(run,"code_tree_sha",lambda:"b"*64)
    for i,s in enumerate(("train","dev")):
        row=make_row("gsm8k","train",i,{"question":str(i),"answer":"#### 1"})
        write_jsonl(tmp_path/f"{s}.jsonl",[row])
    m={"source":manifest_key(c),"files":{s:digest_bytes((tmp_path/f"{s}.jsonl").read_bytes()) for s in ("train","dev")}}
    write_json(tmp_path/"manifest.json",m)
    plan=plan_payload(c,tmp_path)
    f=tmp_path/"plan.json"
    write_json(f,plan)
    args=SimpleNamespace(execute=True,data=tmp_path,plan=f,confirm_plan_sha=digest(plan),split="test")
    guard(c,args)
    c["alpha"]=.01
    with pytest.raises(ValueError):
        guard(c,args)
    c["alpha"]=.05
    (tmp_path/"train.jsonl").write_text("tampered")
    with pytest.raises(ValueError):
        guard(c,args)



def test_matrix_uses_shard_paths():
    c=read_config(CONFIG/"f3.json")
    c["eval_shards"]=3
    cmd=list(commands(c,"cfg","data","out","cuda",arms=["swpl_corr","swpl_corr_ind_eval"],seeds=[101]))
    assert len(cmd)==7
    evals=cmd[1:]
    assert all("--shard-index" in x for x in evals)
    assert [x[x.index("--shard-index")+1] for x in evals]==["0","1","2","0","1","2"]
    assert len({x[x.index("--out")+1] for x in evals})==6
    assert all("out/train/swpl_corr_101" in x for x in evals)
