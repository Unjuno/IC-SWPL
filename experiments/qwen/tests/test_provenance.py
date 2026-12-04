"""Exercise actual analyze orchestration with toy logs; statistical kernel is stubbed."""
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
from src import run
from src.data import make_row, digest, digest_bytes, manifest_key, write_json, write_jsonl, read_json
from src.sharding import select_shard

CONFIG=Path(__file__).resolve().parents[1]/"configs/f3.minimum.json"


def setup_logs(tmp_path, monkeypatch):
    c=run.read_config(CONFIG)
    c["eval_shards"]=2
    c["dev_per_task"]=2
    monkeypatch.setattr(run,"git_head",lambda:"a"*40)
    monkeypatch.setattr(run,"code_tree_sha",lambda:"b"*64)
    # No model or numerical backend: this tests provenance, not the already tested statistics.
    fake=SimpleNamespace(
        paired_bootstrap=lambda a,b,**kw:{"seed_count":len(a),"observations":[sum(map(len,a.values())),sum(map(len,b.values()))],"confidence":kw["confidence"]},
        decision=lambda *a:"TEST_FIXTURE",
        summarize=lambda rows:{"draws":len(rows)})
    monkeypatch.setitem(sys.modules,"src.analysis",fake)
    data=tmp_path/"data"
    data.mkdir()
    rows=[]
    for task in ("gsm8k", "arc"):
        for i in range(2):
            raw=({"question":f"example {task} {i}","answer":"#### 1"} if task=="gsm8k" else
                 {"question":f"example {task} {i}","choices":{"label":["A","B"],"text":["x","y"]},"answerKey":"A"})
            rows.append(make_row(task,"train",i,raw))
    write_jsonl(data/"dev.jsonl",rows)
    manifest={"source":manifest_key(c),"files":{"dev":digest_bytes((data/"dev.jsonl").read_bytes())}}
    write_json(data/"manifest.json",manifest)
    root=tmp_path/"eval"
    root.mkdir()
    for arm in c["arms"]:
        for index in range(2):
            d=root/f"{arm}_{index}"
            d.mkdir()
            n=c["draws"] if arm in {"swpl_corr","swpl_corr_ind_eval"} else 1
            items=[{"task":row["task"],"id":row["id"],"draw":k,"success":True}
                   for row in select_shard(rows,2,index) for k in range(n)]
            write_jsonl(d/"eval_items.jsonl",items)
            write_json(d/"status.json",{"state":"complete"})
            write_json(d/"run.json",{"command":"eval","split":"dev","config_sha":digest(c),
                      "git_commit":"a"*40,"code_tree_sha":"b"*64,"arm":arm,"seed":101,
                      "shard_index":index,"eval_shards":2})
            write_json(d/"summary.json",{"shard_index":index,"eval_shards":2,
                      "eval_items_sha256":run.file_sha(d/"eval_items.jsonl"),"base_sha":"c"*64,
                      "checkpoint_artifact_sha":None if arm=="frozen" else "d"*64})
            write_json(d/"data_manifest.json",manifest)
            write_json(d/"environment.json",{"torch":"toy","device":"cpu"})
    out=tmp_path/"report"
    out.mkdir()
    args=SimpleNamespace(data=data,split="dev",input=root,confirm_plan_sha=None)
    return c, args, out, root


def test_complete_shard_orchestration(tmp_path,monkeypatch):
    c,args,out,root=setup_logs(tmp_path,monkeypatch)
    run.analyze(args,c,out)
    s=read_json(out/"summary.json")
    assert s["missing_shards"]=={}
    assert s["prespecified"]["frozen"]["observations"]==[8,4]
    assert s["prespecified"]["swpl_corr_ind_eval"]["observations"]==[8,8]
    assert s["prespecified"]["frozen"]["confidence"]==.95
    assert s["prespecified"]["frozen"]["comparison_family"]=="primary_H-F1_95pct"
    assert s["prespecified"]["swpl_corr_ind_eval"]["confidence"]==.975
    assert s["prespecified"]["swpl_corr_ind_eval"]["comparison_family"]=="secondary_H-F2_H-F3_Bonferroni_FWER_95pct"
    assert s["prespecified"]["swpl_corr_mean_eval"]["stochasticity_attribution"]=="UNCERTAIN"
    assert all(x["decision"]=="DEVELOPMENT_ONLY" for x in s["prespecified"].values())


def test_missing_shard_is_uncertain(tmp_path,monkeypatch):
    c,args,out,root=setup_logs(tmp_path,monkeypatch)
    write_json(root/"swpl_corr_ind_eval_1"/"status.json",{"state":"failed"})
    run.analyze(args,c,out)
    s=read_json(out/"summary.json")
    assert s["missing_shards"]["swpl_corr_ind_eval:101"]==[1]
    assert s["prespecified"]["swpl_corr_ind_eval"]["decision"]=="UNCERTAIN"
    assert s["prespecified"]["frozen"]["decision"]=="DEVELOPMENT_ONLY"


def test_intervention_checkpoint_and_base_mismatch_rejected(tmp_path,monkeypatch):
    c,args,out,root=setup_logs(tmp_path,monkeypatch)
    for index in range(2):
        p=root/f"swpl_corr_mean_eval_{index}"/"summary.json"
        summary=read_json(p)
        summary["checkpoint_artifact_sha"]="e"*64
        write_json(p,summary)
    with pytest.raises(ValueError,match="same correlated checkpoint"):
        run.analyze(args,c,out)
    p=root/"frozen_0"/"summary.json"
    summary=read_json(p)
    summary["base_sha"]="f"*64
    write_json(p,summary)
    with pytest.raises(ValueError,match="different frozen base"):
        run.analyze(args,c,out)
