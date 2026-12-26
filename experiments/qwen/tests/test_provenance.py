"""Exercise actual analyze orchestration with toy logs; statistical kernel is stubbed."""
import sys
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from src import run
from src.analysis import repeat_deterministic_rows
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
        paired_bootstrap=lambda a,b,**kw:{"seeds":len(a),"observations":[sum(map(len,a.values())),sum(map(len,b.values()))],"confidence":kw["confidence"]},
        decision=lambda report,threshold,required_seeds:(
            "UNCERTAIN" if report["seeds"]<required_seeds else "TEST_FIXTURE"),
        repeat_deterministic_rows=repeat_deterministic_rows,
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
            (d/"eval_items.jsonl").write_text("".join(json.dumps(x)+"\n" for x in items),encoding="utf-8")
            write_json(d/"status.json",{"state":"complete"})
            write_json(d/"run.json",{"command":"eval","split":"dev","config_sha":digest(c),
                      "git_commit":"a"*40,"code_tree_sha":"b"*64,"arm":arm,"seed":101,
                      "shard_index":index,"eval_shards":2,"evaluation_dtype":c["dtype"]})
            write_json(d/"summary.json",{"shard_index":index,"eval_shards":2,
                      "eval_items_sha256":run.file_sha(d/"eval_items.jsonl"),"base_sha":"c"*64,
                      "evaluation_dtype":c["dtype"],"evaluation_base_sha":"e"*64,
                      "checkpoint_artifact_sha":None if arm=="frozen" else "d"*64})
            write_json(d/"data_manifest.json",manifest)
            write_json(d/"environment.json",{"torch":"toy","device":"cpu"})
    out=tmp_path/"report"
    out.mkdir()
    args=SimpleNamespace(data=data,split="dev",input=root,confirm_plan_sha=None)
    return c, args, out, root


def test_complete_shard_orchestration(tmp_path,monkeypatch):
    c,args,out,root=setup_logs(tmp_path,monkeypatch)
    # The analyzer can be committed after all arm runs if the runs themselves
    # share one source revision; both revisions are recorded in the report.
    monkeypatch.setattr(run,"git_head",lambda:"f"*40)
    monkeypatch.setattr(run,"code_tree_sha",lambda:"e"*64)
    run.analyze(args,c,out)
    s=read_json(out/"summary.json")
    assert s["missing_shards"]=={}
    assert s["provenance"]["evaluation_git_commit"]=="a"*40
    assert s["provenance"]["analysis_git_commit"]=="f"*40
    assert s["prespecified"]["frozen"]["observations"]==[8,8]
    assert "no new baseline observations" in s["prespecified"]["frozen"]["paired_draw_policy"]
    assert s["prespecified"]["swpl_corr_ind_eval"]["observations"]==[8,8]
    assert s["prespecified"]["frozen"]["confidence"]==.95
    assert s["prespecified"]["frozen"]["comparison_family"]=="primary_H-F1_95pct"
    assert s["prespecified"]["swpl_corr_ind_eval"]["confidence"]==.975
    assert s["prespecified"]["swpl_corr_ind_eval"]["comparison_family"]=="secondary_H-F2_H-F3_Bonferroni_FWER_95pct"
    assert s["prespecified"]["swpl_corr_mean_eval"]["stochasticity_attribution"]=="UNCERTAIN"
    assert s["prespecified"]["swpl_corr_mean_eval"]["statistical_decision"]=="DEVELOPMENT_ONLY"
    assert all(x["decision"]=="DEVELOPMENT_ONLY" for x in s["prespecified"].values())


def test_legacy_runs_without_precision_fields_use_the_configured_dtype(tmp_path,monkeypatch):
    c,args,out,root=setup_logs(tmp_path,monkeypatch)
    for directory in root.iterdir():
        if not directory.is_dir():
            continue
        run_path=directory/"run.json"
        run_record=read_json(run_path)
        run_record.pop("evaluation_dtype")
        write_json(run_path,run_record)
        summary_path=directory/"summary.json"
        summary=read_json(summary_path)
        summary.pop("evaluation_dtype")
        summary.pop("evaluation_base_sha")
        write_json(summary_path,summary)
    run.analyze(args,c,out)
    assert read_json(out/"summary.json")["missing_shards"]=={}


def test_bf16_confirmation_keeps_statistical_result_but_withholds_f3_attribution(tmp_path,monkeypatch):
    c,args,out,root=setup_logs(tmp_path,monkeypatch)
    c["seeds"]=[101]
    c["minimum_decision_seeds"]=2
    c["stage"]="confirm"
    c["confirmation_budget"]={"test_examples_by_task":{"gsm8k":2,"arc":2},"test_examples":4}
    args.split="test"
    args.confirm_plan_sha="unused-fixture"
    args._confirmation_approval={"plan_sha256":args.confirm_plan_sha,"approval_reference":"fixture"}
    monkeypatch.setattr(run,"guard",lambda *a,**kw:None)
    rows=[]
    for task in ("gsm8k", "arc"):
        for i in range(2):
            raw=({"question":f"example {task} {i}","answer":"#### 1"} if task=="gsm8k" else
                 {"question":f"example {task} {i}","choices":{"label":["A","B"],"text":["x","y"]},"answerKey":"A"})
            rows.append(make_row(task,"test",i,raw))
    write_jsonl(args.data/"test.jsonl",rows)
    manifest=read_json(args.data/"manifest.json")
    manifest["files"]["test"]=digest_bytes((args.data/"test.jsonl").read_bytes())
    write_json(args.data/"manifest.json",manifest)
    for arm in c["arms"]:
        for index in range(2):
            d=root/f"{arm}_{index}"
            items=[{"task":row["task"],"id":row["id"],"draw":k,"success":True,
                    "answer":row["reference"],"prompt_tokens":4,"request_fits":True,"length_failure":False}
                   for row in select_shard(rows,2,index)
                   for k in (range(c["draws"]) if arm in {"swpl_corr","swpl_corr_ind_eval"} else range(1))]
            (d/"eval_items.jsonl").write_text("".join(json.dumps(x)+"\n" for x in items),encoding="utf-8")
            summary=read_json(d/"summary.json")
            summary["eval_items_sha256"]=run.file_sha(d/"eval_items.jsonl")
            summary["endpoint"]=run.CONFIRMATION_ENDPOINT
            write_json(d/"summary.json",summary)
            write_json(d/"data_manifest.json",manifest)
            run_json=read_json(d/"run.json")
            run_json["config_sha"]=digest(c)
            run_json["split"]="test"
            run_json["confirmation_sha"]=args.confirm_plan_sha
            run_json["confirmation_approval"]=args._confirmation_approval
            write_json(d/"run.json",run_json)
    run.analyze(args,c,out)
    report=read_json(out/"summary.json")["prespecified"]["swpl_corr_mean_eval"]
    assert report["statistical_decision"]=="UNCERTAIN"
    assert report["decision_reason"]=="insufficient prespecified seeds for decision"
    assert report["decision"]=="UNCERTAIN"
    assert "BF16 rounding confound" in report["attribution_limit"]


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
