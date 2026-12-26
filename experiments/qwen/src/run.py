"""Opt-in Phase F CLI. Import and --help never start model/data/GPU work."""
import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import tempfile
import time

from .data import checked_rows, digest, read_json, read_jsonl, write_json, prepare, prepare_scorer
from .guardrails import confirmation_budget, Deadline, check_deadline, positive
from .sharding import validate_index, select_shard, validate_shard, assemble_shards

ROOT = Path(__file__).resolve().parents[3]
TRAIN_ARMS = {"swpl_corr","swpl_ind","swpl_static","det","lora","sft"}
EVAL_ARMS = TRAIN_ARMS | {"frozen","swpl_corr_ind_eval","swpl_corr_mean_eval"}
QWEN3_4B_PARAMETER_COUNT_UPPER_ESTIMATE = 4_030_000_000
QWEN3_4B_HOST_MEMORY_HEADROOM_FRACTION = 0.10
QWEN3_4B_HOST_MEMORY_HEADROOM_MIN_BYTES = 1_000_000_000


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda:f.read(1024*1024),b""):
            h.update(buf)
    return h.hexdigest()


def git_head():
    return subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()


def require_clean_checkout():
    status = subprocess.check_output(
        ["git", "-C", str(ROOT), "status", "--porcelain"], text=True
    )
    if status.strip():
        raise RuntimeError(
            "refusing --execute from a dirty checkout; commit code, config, and dependency locks first"
        )
    return git_head()


def code_tree_sha():
    root=Path(__file__).resolve().parents[1]
    files=code_tree_files(root)
    return digest({p.relative_to(root).as_posix():code_tree_file_sha(p) for p in files})


def code_tree_file_sha(path):
    """Hash source text with canonical LF newlines; artifact hashes stay byte-exact."""
    data=Path(path).read_bytes().replace(b"\r\n",b"\n")
    return hashlib.sha256(data).hexdigest()


def code_tree_files(root):
    """List hashed source artifacts while pruning generated/large directories."""
    root=Path(root)
    suffixes={".py",".json",".md",".sh",".in",".lock"}
    files=[]
    for current,dirs,names in os.walk(root,topdown=True):
        dirs[:]=sorted(name for name in dirs if not name.startswith((".venv",".resolver"))
                       and name not in {"runs","__pycache__",".pytest_cache"})
        files.extend(Path(current)/name for name in names
                     if Path(name).suffix in suffixes and (Path(current)/name).is_file())
    return sorted(files)


def training_code_sha():
    """Hash executable training sources and dependency locks, excluding configs/docs."""
    root=Path(__file__).resolve().parents[1]
    paths=[p for p in (root/"src").rglob("*.py")
           if p.is_file() and p.name not in {"checkpoint_watch.py","job_watch.py"}]
    paths += [p for p in root.glob("setup_env.sh") if p.is_file()]
    paths += [p for p in root.glob("requirements*.lock") if p.is_file()]
    paths += [p for p in root.glob("requirements*.in") if p.is_file()]
    # Use the same canonical LF representation as the full tree fingerprint.
    # Training commonly runs on Colab/Linux while local evaluation runs on
    # Windows, where Git may check out CRLF bytes for the very same commit.
    return digest({p.relative_to(root).as_posix():code_tree_file_sha(p)
                   for p in sorted(paths)})


def training_data_sha(manifest):
    """Fingerprint source provenance and the exact train split used by profiles."""
    try:
        source=manifest["source"]
        train_sha=manifest["files"]["train"]
    except (KeyError,TypeError) as exc:
        raise ValueError("data manifest lacks source provenance or train split hash") from exc
    if not isinstance(source,dict) or not isinstance(train_sha,str) or not re.fullmatch(r"[0-9a-f]{64}",train_sha):
        raise ValueError("data manifest source or train split hash is invalid")
    return digest({"source":source,"train_sha256":train_sha})


def read_config(path):
    c=read_json(path)
    if c["stage"] not in {"smoke","dev","confirm"}:
        raise ValueError("invalid stage")
    for spec in [c["model"],c["tokenizer"],*c["datasets"].values()]:
        if not re.fullmatch(r"[0-9a-f]{40}",spec["revision"]):
            raise ValueError("exact 40-hex revision required")
    if set(c["datasets"])!={"gsm8k","arc"}:
        raise ValueError("invalid tasks")
    if c["dtype"] not in {"float32","bfloat16"} or c["sft_dtype"] not in {"float32","bfloat16"}:
        raise ValueError("invalid dtype")
    if c.get("optimizer_backend") not in {"default","fused"}:
        raise ValueError("optimizer_backend must be default or fused")
    if type(c.get("compute_nll", False)) is not bool:
        raise ValueError("compute_nll must be boolean")
    if c.get("attention_backend") not in {"sdpa","eager"}:
        raise ValueError("attention_backend must be sdpa or eager")
    if not 0<=c["alpha"]<=.5 or c["chunk"]<=0 or c["copula_dim"]<=0:
        raise ValueError("invalid distribution configuration")
    for k in ("steps","grad_accum","max_tokens","max_new_tokens","draws","train_per_task","dev_per_task"):
        if type(c[k]) is not int or c[k]<1:
            raise ValueError(k)
    if not c["seeds"] or len(set(c["seeds"]))!=len(c["seeds"]) or not set(c["arms"])<=EVAL_ARMS:
        raise ValueError("invalid seeds/arms")
    if c["max_tokens"]<=c["max_new_tokens"] or c["lora_rank"]<=0:
        raise ValueError("invalid token budget or rank")
    if not 0 < c.get("initial_support_fraction", .25) < 1:
        raise ValueError("invalid support initialization")
    validate_index(c.get("eval_shards",1),0)
    validate_index(c.get("eval_shards_per_process",1),0)
    if c.get("eval_shards_per_process",1)>c.get("eval_shards",1):
        raise ValueError("eval_shards_per_process cannot exceed eval_shards")
    if c.get("max_job_seconds") is not None:
        positive(c["max_job_seconds"],"max_job_seconds")
    if c["stage"]=="confirm" and len(c["seeds"])<2:
        raise ValueError("confirmation requires at least two prespecified seeds for between-seed uncertainty")
    if c["stage"]=="confirm":
        minimum=c.get("minimum_decision_seeds")
        if type(minimum) is not int or minimum < 2 or minimum > len(c["seeds"]):
            raise ValueError("confirmation requires a prespecified minimum_decision_seeds between 2 and the configured seed count")
    return c


def normal_f3_config_match(config, *, allow_profiled_settings=False):
    """Keep the measured settings and the dedicated T4 timeout separate from trial design."""
    from .approval_budget import T4_F3_JOB_SECONDS
    root=Path(__file__).resolve().parents[1]/"configs"
    mutable={"chunk","recompute","optimizer_backend","attention_backend"}
    for name in ("f3.4b.json","f3.fp32.4b.json"):
        baseline=read_config(root/name)
        if (allow_profiled_settings and baseline["dtype"] == "bfloat16"
                and config.get("max_job_seconds") == T4_F3_JOB_SECONDS):
            baseline["max_job_seconds"] = T4_F3_JOB_SECONDS
        if set(config)!=set(baseline):
            continue
        if all(key in mutable and allow_profiled_settings
               or config[key]==value for key,value in baseline.items()):
            return True
    return False


CONFIRMATION_ENDPOINT = "bare_arc_label_or_normalized_gsm8k_number_v1"


def plan_payload(c,data):
    budget=confirmation_budget(c)
    m=read_json(Path(data)/"manifest.json")
    for split in ("train","dev"):
        checked_rows(data,split,c)
    return {"config_sha":digest(c),"git_commit":git_head(),"code_tree_sha":code_tree_sha(),
            "data_source":m["source"],"train_dev_sha":{s:m["files"][s] for s in ("train","dev")},
            "seeds":c["seeds"],"arms":c["arms"],"stage":c["stage"],"budget_estimate":budget,
            "endpoint":CONFIRMATION_ENDPOINT,"invalid_or_overlength_score":0,
            "contrasts":{"swpl_corr_minus_frozen":.95,"swpl_corr_minus_same_controller_ind":.975,
                         "swpl_corr_minus_same_controller_mean":.975},
            "decision_threshold":c["threshold"],"minimum_decision_seeds":c["minimum_decision_seeds"]}


def check_confirmation_device(c, args):
    """Require the same CPU execution settings used for local timing estimates."""
    b = c["confirmation_budget"]
    if b.get("evaluation_device", "cuda") == "cpu":
        if args.device != "cpu":
            raise ValueError("approved evaluation device is CPU")
        import torch
        from .timing_audit import _environment_identity_from_record
        measured = _environment_identity_from_record(environment(torch.device("cpu")), "current", allow_cpu=True)
        if digest(measured) != b.get("evaluation_environment_sha256"):
            raise ValueError("CPU evaluation environment differs from the approved timing source")
    elif not re.fullmatch(r"cuda(?::[0-9]+)?", args.device):
        raise ValueError("a CPU evaluation must use an explicit measured CPU budget")


def confirmation_attestation(c, data, plan, plan_sha, approval):
    from .confirmation_approval import verify_confirmation_approval
    expected = plan_payload(c, data)
    if not plan or read_json(plan) != expected or plan_sha != digest(expected):
        raise ValueError("confirmation plan/hash mismatch; explicit approval required")
    return verify_confirmation_approval(approval, expected_plan=expected)


def guard(c,args):
    from . import confirmation_4b as cf
    if not args.execute:
        raise SystemExit("not executed: explicit --execute required")
    if getattr(args,"split",None)=="test" or c["stage"]=="confirm":
        if c["stage"]!="confirm" or not getattr(args,"data",None):
            raise ValueError("test requires confirmation configuration")
        args._confirmation_approval=confirmation_attestation(
            c,args.data,args.plan,args.confirm_plan_sha,getattr(args,"confirmation_approval",None))
        if getattr(args,"command",None) in {"eval","eval-shards"}:
            check_confirmation_device(c,args)
    if getattr(args,"approval_scope_kind",None)==cf.CONFIRM_SCOPE and (
            getattr(args,"command",None)!="train" or not cf.is_4b(c)):
        raise ValueError("confirmation GPU scope requires a 4B confirmation training command")
    protected_dev_eval=(getattr(args,"command",None)=="eval" and getattr(args,"split",None)=="dev")
    protected_cpu_probe=getattr(args,"command",None)=="runtime-probe"
    if getattr(args,"command",None)=="eval-shards" and getattr(args,"split",None)=="dev":
        raise ValueError("development evaluation shards are not covered by an approved local scope")
    if getattr(args,"command",None) in {"smoke","profile","train"} or protected_dev_eval or protected_cpu_probe:
        approval_reference=getattr(args,"approval_reference",None)
        approved_seconds=getattr(args,"approved_total_runtime_seconds",None)
        if not isinstance(approval_reference,str) or not approval_reference.strip():
            raise ValueError("GPU execution requires a researcher approval reference")
        if type(approved_seconds) is not int or approved_seconds<=0:
            raise ValueError("GPU execution requires an approved total runtime ceiling in seconds")
        command_budget=getattr(args,"approved_command_budget_seconds",None)
        ledger=getattr(args,"approval_ledger",None)
        approval_job=getattr(args,"approval_job",None)
        scope_kind=getattr(args,"approval_scope_kind","development")
        scope_started=getattr(args,"approval_scope_started_unix_seconds",None)
        if (type(command_budget) is not int or command_budget<=0 or not ledger or not approval_job
                or type(scope_started) is not int or scope_started<=0):
            raise ValueError("GPU execution requires a persistent approval ledger, command budget, stage and scope start")
        command_seconds=(getattr(args,"max_seconds",None) if args.command=="profile"
                         else (getattr(args,"max_job_seconds",None) if protected_cpu_probe
                         else (resolved_evaluation_job_seconds(c,args) if args.command=="eval"
                               else c.get("max_job_seconds"))))
        if command_seconds is None or command_seconds<=0:
            raise ValueError("GPU execution requires a positive cooperative command deadline")
        if approved_seconds<command_seconds:
            raise ValueError("approved total runtime ceiling is below this command's cooperative deadline")
        if command_budget>approved_seconds or command_seconds>command_budget:
            raise ValueError("command deadline exceeds the approved cumulative command budget")
        stage=args.approval_job
        stage_matches={
            "f1_smoke":args.command=="smoke" and c.get("stage")=="smoke" and c.get("steps")==1,
            "minimum_profile":args.command=="profile" and c.get("steps")==10
                and c.get("grad_accum")==4 and getattr(args,"max_seconds",None)==1800,
            "f3_profile":args.command=="profile" and c.get("steps")==100
                and c.get("grad_accum")==16 and getattr(args,"max_seconds",None)==3600
                and normal_f3_config_match(c),
            "minimum_train":args.command=="train" and c.get("steps")==10
                and c.get("grad_accum")==4 and getattr(args,"arm",None)=="swpl_corr"
                and getattr(args,"seed",None)==101,
        }
        if protected_cpu_probe:
            from .approval_budget import (CPU_RUNTIME_PROBE_DEADLINE_SECONDS,
                CPU_RUNTIME_PROBE_JOB, CPU_RUNTIME_PROBE_SCOPE)
            import torch
            selected_threads=getattr(args,"thread_counts",None)
            stage_matches[CPU_RUNTIME_PROBE_JOB]=(scope_kind==CPU_RUNTIME_PROBE_SCOPE
                and c.get("stage")=="dev" and c.get("dtype")=="bfloat16"
                and c.get("model",{}).get("id")=="Qwen/Qwen3-4B"
                and c.get("model",{}).get("revision")=="1cfa9a7208912126459214e8b04321603b3df60c"
                and normal_f3_config_match(c) and args.device=="cpu" and args.seed==101
                and args.max_job_seconds==CPU_RUNTIME_PROBE_DEADLINE_SECONDS
                and args.approved_total_runtime_seconds==3600
                and args.approved_command_budget_seconds==1800
                and args.prompt_target_tokens==128 and args.max_new_tokens==32
                and args.warmup_repeats==1 and args.measurement_repeats==2
                and isinstance(selected_threads,list) and selected_threads==[1,4,8,16]
                and 16==torch.get_num_threads())
        if args.command=="train" and cf.is_4b(c):
            cf.check_attestation(args._confirmation_approval,approval_reference,args.confirm_plan_sha)
            cf.check_job(c,seed=args.seed,arm=args.arm,device=args.device,scope=scope_kind,
                         job=stage,total=approved_seconds,command=command_budget,out=args.out,
                         ledger=ledger,plan_sha=args.confirm_plan_sha)
            if getattr(args,"resume_from",None):
                raise ValueError("a fresh confirmation training job cannot reuse another checkpoint")
            stage_matches[cf.CONFIRM_JOB]=True
        if args.command=="train" and c.get("stage")=="dev" and c.get("steps")==100 and c.get("grad_accum")==16:
            arm=getattr(args,"arm",None)
            seed=getattr(args,"seed",None)
            from .approval_budget import check_normal_training_limits, normal_training_job
            t4 = check_normal_training_limits(scope_kind, seed, c, approved_seconds, command_budget)
            normal_stage=normal_training_job(arm, seed, t4)
            stage_matches[normal_stage]=(arm in {"swpl_corr","swpl_ind","swpl_static","det","lora"}
                and seed in {101,102,103} and normal_f3_config_match(c,allow_profiled_settings=True))
        if protected_dev_eval:
            expected_arms=["frozen","swpl_corr","swpl_corr_ind_eval","swpl_corr_mean_eval"]
            stage_to_arm={"dev_eval_frozen":"frozen","dev_eval_swpl_corr":"swpl_corr",
                          "dev_eval_swpl_corr_ind_eval":"swpl_corr_ind_eval",
                          "dev_eval_swpl_corr_mean_eval":"swpl_corr_mean_eval"}
            common_minimum=(c.get("stage")=="dev" and c.get("steps")==10
                and c.get("grad_accum")==4 and c.get("dev_per_task")==32
                and c.get("draws")==2 and c.get("eval_shards",1)==1
                and c.get("seeds")==[101] and c.get("arms")==expected_arms
                and getattr(args,"seed",None)==101 and getattr(args,"arm",None)==stage_to_arm.get(stage))
            exact_minimum=(common_minimum and c.get("max_job_seconds")==2700
                and getattr(args,"device",None)=="cuda"
                and getattr(args,"evaluation_dtype",None) is None
                and scope_kind=="local_minimum_dev_eval")
            precision_sensitivity=(common_minimum and c.get("dtype")=="bfloat16"
                and getattr(args,"device",None)=="cpu"
                and getattr(args,"evaluation_dtype",None)=="float32"
                and type(getattr(args,"max_job_seconds",None)) is int
                and args.max_job_seconds>=2700
                and scope_kind=="local_minimum_dev_eval")
            bf16_cpu_minimum=(common_minimum and c.get("dtype")=="bfloat16"
                and getattr(args,"device",None)=="cpu"
                and getattr(args,"evaluation_dtype",None)=="bfloat16"
                and type(getattr(args,"max_job_seconds",None)) is int
                and args.max_job_seconds>=2700
                and scope_kind=="local_minimum_dev_eval_bf16")
            exact_minimum=exact_minimum or precision_sensitivity or bf16_cpu_minimum
            stage_matches={**stage_matches,**{name:exact_minimum for name in stage_to_arm}}
            from .approval_budget import NORMAL_LOCAL_EVAL_ARMS, NORMAL_LOCAL_EVAL_METHOD_ARMS
            normal_eval_stages={"normal_dev_eval_frozen_101":("frozen",101)}
            normal_eval_stages.update({
                f"normal_dev_eval_{arm}_{seed}":(arm,seed)
                for seed in (101,102,103) for arm in NORMAL_LOCAL_EVAL_METHOD_ARMS
            })
            normal_bf16_eval_stages={"normal_bf16_dev_eval_frozen_101":("frozen",101)}
            normal_bf16_eval_stages.update({
                f"normal_bf16_dev_eval_{arm}_{seed}":(arm,seed)
                for seed in (101,102,103) for arm in NORMAL_LOCAL_EVAL_METHOD_ARMS
            })
            normal_stage=normal_eval_stages.get(approval_job)
            normal_bf16_stage=normal_bf16_eval_stages.get(approval_job)
            selected_normal_stage=normal_stage or normal_bf16_stage
            if selected_normal_stage is not None:
                normal_arm,normal_seed=selected_normal_stage
                expected_eval_dtype="bfloat16" if normal_bf16_stage is not None else "float32"
                normal_common=(c.get("stage")=="dev" and c.get("steps")==100
                    and c.get("grad_accum")==16 and c.get("dev_per_task")==128
                    and c.get("draws")==4 and c.get("eval_shards",1)==1
                    and normal_f3_config_match(c,allow_profiled_settings=True)
                    and [arm for arm in c.get("arms",[]) if arm!="sft"]==list(NORMAL_LOCAL_EVAL_ARMS)
                    and normal_seed in c.get("seeds",[]) and args.seed==normal_seed
                    and args.arm==normal_arm and args.device=="cpu"
                    and getattr(args,"evaluation_dtype",None)==expected_eval_dtype
                    and type(getattr(args,"max_job_seconds",None)) is int
                    and args.max_job_seconds>=2700
                    and ((normal_arm=="frozen" and not getattr(args,"checkpoint",None))
                         or (normal_arm!="frozen" and isinstance(getattr(args,"checkpoint",None),str))))
                stage_matches[approval_job]=normal_common
        from .approval_budget import JOB_SEQUENCES
        local_scope=(scope_kind in {"local_minimum_dev_eval","local_minimum_dev_eval_bf16"}
                     or scope_kind.startswith("local_normal_dev_eval_"))
        probe_scope=(scope_kind=="local_cpu_runtime_probe_bf16")
        if (scope_kind not in JOB_SEQUENCES
                or approval_job not in JOB_SEQUENCES.get(scope_kind,())
                or (scope_kind=="minimum_train_resume"
                    and args.command!="train")
                or (scope_kind.startswith("normal_f3_seed_") and args.command!="train")
                or (local_scope and not protected_dev_eval)
                or (protected_dev_eval and not local_scope)
                or (probe_scope != protected_cpu_probe)):
            raise ValueError("approval scope kind does not permit this GPU job")
        if not stage_matches.get(stage,False):
            raise ValueError("command/config does not match this approved job stage")
        if scope_started > int(time.time()) + 5:
            raise ValueError("approved runtime scope start is in the future")
        from .approval_budget import SHUTDOWN_RESERVE_SECONDS
        if (time.time()+command_seconds
                > scope_started+approved_seconds-SHUTDOWN_RESERVE_SECONDS):
            raise ValueError("approved wall-clock scope cannot fit this job and shutdown reserve")
    if getattr(args,"seed",None) is not None and args.seed not in c["seeds"]:
        raise ValueError("seed outside plan")
    if getattr(args,"arm",None) is not None and args.arm not in c["arms"]:
        raise ValueError("arm outside plan")
    if getattr(args,"command",None)=="eval":
        validate_index(c.get("eval_shards",1),args.shard_index)
    elif getattr(args,"command",None)=="eval-shards":
        indices=getattr(args,"shard_indices",None) or range(c.get("eval_shards",1))
        if not indices or len(set(indices))!=len(indices):
            raise ValueError("shard indices must be nonempty and unique")
        if args.arm=="sft" or len(indices)>c.get("eval_shards_per_process",1):
            raise ValueError("eval-shards exceeds the configured process batch size")
        for index in indices:
            validate_index(c.get("eval_shards",1),index)
    if getattr(args,"command",None)=="train":
        decision_path=getattr(args,"optimization_decision",None)
        profile_path=getattr(args,"profile_results",None)
        if not decision_path or not profile_path:
            raise ValueError("training requires reviewed pre-training profile results and decision")
        from .profiling import validate_profile_decision
        profile=read_json(profile_path)
        decision=read_json(decision_path)
        validate_profile_decision(profile,decision)
        provenance=profile["provenance"]
        if provenance.get("training_code_sha")!=training_code_sha():
            raise ValueError("profiled training implementation or dependency lock changed")
        data_dir=Path(getattr(args,"data","") or "")
        manifest_path=data_dir/"manifest.json"
        if not manifest_path.is_file():
            raise ValueError("training requires a verified data manifest")
        current_manifest=read_json(manifest_path)
        if profile.get("profile_inputs",{}).get("training_data_sha")!=training_data_sha(current_manifest):
            raise ValueError("profiled training data differs from current train split")
        if git_head()==provenance.get("git_commit"):
            raise ValueError("optimization config/decision must be committed after the profile run")
        from .profiling import same_profile_hardware
        profile_environment=read_json(Path(profile_path).parent/"environment.json")
        import torch
        current_environment=environment(torch.device(getattr(args,"device","cuda")))
        same_profile_hardware(profile_environment,current_environment)
        if c.get("stage")=="dev" and c.get("steps")==100:
            from .approval_budget import require_training_profile_device
            require_training_profile_device(scope_kind, current_environment)
        if profile.get("profile_inputs",{}).get("total_vram_bytes")!=profile_environment.get("vram_bytes"):
            raise ValueError("profile total VRAM evidence differs from its environment record")
        for key in ("model","tokenizer","layer","shape","dtype","alpha","copula_dim",
                    "initial_support_fraction","lr","weight_decay","grad_clip","grad_accum",
                    "max_tokens"):
            if profile.get("profile_config",{}).get(key)!=c.get(key):
                raise ValueError(f"profiled training-relevant setting differs: {key}")
        if cf.is_4b(c):
            cf.check_profile(c,profile,decision,profile_environment)
            cf.check_profile(c,profile,decision,current_environment)
        elif provenance.get("seed") not in c["seeds"]:
            raise ValueError("profile seed is outside training configuration")
        if (c.get("chunk"),c.get("recompute"),c.get("optimizer_backend"),
                c.get("attention_backend")) != (
                decision["selected_chunk"],decision["selected_recompute"],
                decision["selected_optimizer_backend"],decision["selected_attention_backend"]):
            raise ValueError("training config does not use the reviewed profile selection")



def seed_all(seed):
    import torch
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_for(device,*parts):
    import torch
    return torch.Generator(device=device).manual_seed(int(digest(list(parts))[:16],16)%(2**63-1))


def make_adamw(parameters,lr,weight_decay,backend):
    """Construct the requested AdamW kernel without silently falling back."""
    import torch
    if backend not in {"default","fused"}:
        raise ValueError("unsupported AdamW backend")
    kwargs={"lr":lr,"weight_decay":weight_decay}
    if backend=="fused":
        kwargs["fused"]=True
    return torch.optim.AdamW(parameters,**kwargs)


def checkpoint_validation_components(cfg,arm):
    """Build the small expected controller/optimizer layout for non-SFT audits."""
    if arm=="sft":
        return None,None
    import torch
    from .distribution import Controller,LowRank
    rows,cols=cfg["shape"]
    with torch.random.fork_rng(devices=[]):
        if arm=="lora":
            controller=LowRank(rows,cols,cfg.get("lora_rank",8))
        elif arm in {"swpl_corr","swpl_ind","swpl_static","det"}:
            d=0 if arm in {"swpl_ind","det"} else cfg["copula_dim"]
            controller=Controller(rows,cols,rows,d,cfg["chunk"],
                initial_support_fraction=cfg.get("initial_support_fraction",.25))
        else:
            raise ValueError("training run has an unknown arm")
    optimizer=torch.optim.AdamW(controller.parameters(),lr=cfg["lr"],
                                weight_decay=cfg["weight_decay"])
    return controller,optimizer


def validate_checkpoint_controller_optimizer(payload,controller,optimizer):
    """Check saved tensor keys/shapes and AdamW parameter mapping without loading state."""
    import torch
    controller_state=payload.get("controller")
    current_controller=controller.state_dict()
    if (not isinstance(controller_state,dict)
            or set(controller_state)!=set(current_controller)
            or any(not isinstance(value,torch.Tensor)
                   or value.shape!=current_controller[key].shape
                   for key,value in controller_state.items())):
        raise ValueError("resume controller state is incompatible")
    optimizer_state=payload.get("optimizer")
    current_optimizer=optimizer.state_dict()
    groups=optimizer_state.get("param_groups") if isinstance(optimizer_state,dict) else None
    saved_states=optimizer_state.get("state") if isinstance(optimizer_state,dict) else None
    current_groups=current_optimizer["param_groups"]
    if (not isinstance(groups,list) or len(groups)!=len(current_groups)
            or not isinstance(saved_states,dict)):
        raise ValueError("resume optimizer state is malformed")
    parameter_ids=[]
    for saved_group,current_group,live_group in zip(groups,current_groups,optimizer.param_groups):
        if (not isinstance(saved_group,dict)
                or not isinstance(saved_group.get("params"),list)
                or len(saved_group["params"])!=len(current_group["params"])
                or len(saved_group["params"])!=len(live_group["params"])
                or any(type(parameter_id) is not int for parameter_id in saved_group["params"])):
            raise ValueError("resume optimizer parameter groups are incompatible")
        parameter_ids.extend(saved_group["params"])
        for parameter_id,parameter in zip(saved_group["params"],live_group["params"]):
            parameter_state=saved_states.get(parameter_id,{})
            if not isinstance(parameter_state,dict):
                raise ValueError("resume optimizer parameter state is malformed")
            for key,value in parameter_state.items():
                if not isinstance(value,(torch.Tensor,int,float)):
                    raise ValueError("resume optimizer state value is malformed")
                if (isinstance(value,torch.Tensor) and key in
                        {"exp_avg","exp_avg_sq","max_exp_avg_sq"}
                        and value.shape!=parameter.shape):
                    raise ValueError("resume optimizer tensor shape is incompatible")
    if len(parameter_ids)!=len(set(parameter_ids)):
        raise ValueError("resume optimizer parameter ids are duplicated")
    if not set(saved_states).issubset(set(parameter_ids)):
        raise ValueError("resume optimizer state references an unknown parameter")


def environment(device):
    import platform
    import importlib.metadata as im
    import torch
    d={"python":platform.python_version(),"platform":platform.platform(),"torch":torch.__version__,
       "cuda":torch.version.cuda,"device":str(device),"git_commit":git_head(),"code_tree_sha":code_tree_sha(),
       "packages":{k:im.version(k) for k in ("torch","transformers","datasets","numpy","safetensors","huggingface-hub")}}
    if device.type=="cpu":
        d.update(cpu_capability=torch.backends.cpu.get_cpu_capability(),
                 torch_num_threads=torch.get_num_threads(),
                 torch_num_interop_threads=torch.get_num_interop_threads(),
                 mkldnn_available=torch.backends.mkldnn.is_available(),
                 mkldnn_enabled=torch.backends.mkldnn.enabled,
                 torch_parallel_info=torch.__config__.parallel_info())
    elif device.type=="cuda":
        p=torch.cuda.get_device_properties(device)
        capability=(getattr(p,"major",None),getattr(p,"minor",None))
        d.update(gpu=p.name,vram_bytes=p.total_memory,
                 gpu_compute_capability=(None if None in capability else list(capability)),
                 cuda_arch_list=sorted(torch.cuda.get_arch_list()),
                 bf16_supported=torch.cuda.is_bf16_supported())
        try:
            d["nvidia_smi"]=subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,clocks.sm,clocks.mem,memory.total","--format=csv,noheader"],text=True).strip()
        except (OSError,subprocess.CalledProcessError):
            d["nvidia_smi"]=None
    return d


def process_memory():
    """Return current and lifetime high-water RSS where the OS exposes it."""
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE,
                                                   ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                                                   wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(),
                                            ctypes.byref(counters), counters.cb)
            if not ok:
                raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")
            return {"source": "Windows GetProcessMemoryInfo",
                    "rss_bytes": int(counters.WorkingSetSize),
                    "peak_rss_bytes": int(counters.PeakWorkingSetSize)}
        except (AttributeError, OSError, TypeError, ValueError):
            return {"source": "unavailable", "rss_bytes": None, "peak_rss_bytes": None}
    try:
        fields={}
        with open("/proc/self/status",encoding="ascii") as stream:
            for line in stream:
                name,separator,raw=line.partition(":")
                if separator and name in {"VmRSS","VmHWM"}:
                    fields[name]=int(raw.strip().split()[0])*1024
        if set(fields)!={"VmRSS","VmHWM"}:
            raise ValueError("process RSS fields are unavailable")
        return {"source":"/proc/self/status","rss_bytes":fields["VmRSS"],
                "peak_rss_bytes":fields["VmHWM"]}
    except (OSError,ValueError,IndexError):
        return {"source":"unavailable","rss_bytes":None,"peak_rss_bytes":None}


def host_memory():
    """Return host RAM and process RSS snapshots before model load."""
    if os.name == "nt":
        process = process_memory()
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(status)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
            kernel32.GlobalMemoryStatusEx.restype = ctypes.c_bool
            if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                raise OSError(ctypes.get_last_error(), "GlobalMemoryStatusEx failed")
            return {"source": "Windows GlobalMemoryStatusEx",
                    "total_bytes": int(status.ullTotalPhys),
                    "available_bytes": int(status.ullAvailPhys),
                    "available_commit_bytes": int(status.ullAvailPageFile),
                    "process": process}
        except (AttributeError, OSError, TypeError, ValueError):
            return {"source": "unavailable", "total_bytes": None,
                    "available_bytes": None, "available_commit_bytes": None,
                    "process": process}
    try:
        fields={}
        with open("/proc/meminfo",encoding="ascii") as stream:
            for line in stream:
                name,raw=line.split(":",1)
                if name in {"MemTotal","MemAvailable"}:
                    fields[name]=int(raw.strip().split()[0])*1024
        if set(fields)!={"MemTotal","MemAvailable"}:
            return {"source":"/proc/meminfo","total_bytes":None,"available_bytes":None,
                    "available_commit_bytes":None,"process":process_memory()}
        return {"source":"/proc/meminfo","total_bytes":fields["MemTotal"],
                "available_bytes":fields["MemAvailable"],
                "available_commit_bytes":None,"process":process_memory()}
    except (OSError,ValueError,IndexError):
        return {"source":"unavailable","total_bytes":None,"available_bytes":None,
                "available_commit_bytes":None,"process":process_memory()}


def model_hash(model):
    import torch
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        h.update(name.replace(".down_proj.base.",".down_proj.").encode())
        h.update(str(tuple(p.shape)).encode())
        h.update(str(p.dtype).encode())
        h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def metrics_chain_next(previous,record):
    """Advance a line-chained SHA-256 checksum for append-only training logs."""
    try:
        prior=bytes.fromhex(previous)
    except (TypeError,ValueError) as exc:
        raise ValueError("invalid prior metrics chain digest") from exc
    if len(prior)!=32 or not record.endswith(b"\n"):
        raise ValueError("invalid metrics chain input")
    return hashlib.sha256(b"IC-SWPL-metrics-v1\0"+prior+record).hexdigest()


def metrics_chain_digest(contents):
    """Recompute a metrics chain once when validating a resume prefix."""
    digest=hashlib.sha256(b"").hexdigest()
    if contents and not contents.endswith(b"\n"):
        raise ValueError("metrics prefix is not a complete line")
    for record in contents.splitlines(keepends=True):
        digest=metrics_chain_next(digest,record)
    return digest


def local_checkpoint(cfg):
    spec=cfg["model"]
    if not spec.get("local_checkpoint"):
        return None
    path=Path(spec["local_checkpoint"]).resolve()
    m=read_json(path/"model_manifest.json")
    if digest(m)!=spec["local_manifest_sha"] or m["model_id"]!=spec["id"] or m["model_revision"]!=spec["revision"]:
        raise ValueError("local SFT checkpoint provenance mismatch")
    for rel,sha in m["files"].items():
        p=(path/rel).resolve()
        if not p.is_relative_to(path) or file_sha(p)!=sha:
            raise ValueError("local SFT checkpoint checksum mismatch")
    return path/"model"


def require_cuda_weight_memory_floor(torch, model_id, dtype, device):
    """Fail before model download when estimated raw Qwen3-4B weights cannot fit."""
    if model_id != "Qwen/Qwen3-4B":
        return None
    dtype_bytes={torch.bfloat16:2,torch.float32:4}
    if dtype not in dtype_bytes:
        return None
    free,total=torch.cuda.mem_get_info(device)
    required=QWEN3_4B_PARAMETER_COUNT_UPPER_ESTIMATE*dtype_bytes[dtype]
    record={"parameter_count_upper_estimate":QWEN3_4B_PARAMETER_COUNT_UPPER_ESTIMATE,
            "dtype":str(dtype),"required_weight_bytes_floor":required,
            "free_vram_bytes":free,"total_vram_bytes":total,
            "execution_fit_proven":False}
    if free<required:
        error=RuntimeError(
            f"Qwen3-4B {dtype} raw-weight floor is about {required} bytes, but only "
            f"{free} GPU bytes are free (total {total}); refusing model download/load. "
            "This floor is necessary, not sufficient, for inference or training."
        )
        error.memory_floor=record
        raise error
    return record


def require_host_weight_memory_floor(model_id, dtype):
    """Fail before Qwen3-4B download without a conservative host-memory headroom."""
    if model_id != "Qwen/Qwen3-4B":
        return None
    dtype_bytes = {"bfloat16": 2, "float32": 4}
    dtype_name = str(dtype).removeprefix("torch.")
    if dtype_name not in dtype_bytes:
        return None
    memory = host_memory()
    available = memory.get("available_bytes")
    total = memory.get("total_bytes")
    weight_floor = QWEN3_4B_PARAMETER_COUNT_UPPER_ESTIMATE * dtype_bytes[dtype_name]
    headroom = max(QWEN3_4B_HOST_MEMORY_HEADROOM_MIN_BYTES,
                   math.ceil(weight_floor * QWEN3_4B_HOST_MEMORY_HEADROOM_FRACTION))
    required = weight_floor + headroom
    available_commit = memory.get("available_commit_bytes")
    commit_short = (type(available_commit) is int and available_commit < required)
    record = {"parameter_count_upper_estimate": QWEN3_4B_PARAMETER_COUNT_UPPER_ESTIMATE,
              "dtype": dtype_name, "required_weight_bytes_floor": weight_floor,
              "required_host_bytes_with_headroom": required,
              "memory_headroom_bytes": headroom,
              "memory_headroom_fraction": QWEN3_4B_HOST_MEMORY_HEADROOM_FRACTION,
              "available_host_memory_bytes": available, "total_host_memory_bytes": total,
              "available_commit_bytes": available_commit,
              "commit_floor_checked": type(available_commit) is int,
              "execution_fit_proven": False}
    if type(available) is not int or available < required or commit_short:
        observed = "unavailable" if type(available) is not int else str(available)
        error = RuntimeError(
            f"Qwen3-4B {dtype_name} raw-weight floor is about {weight_floor} bytes and "
            f"the host gate requires {required} bytes including at least {headroom} bytes "
            "of headroom, but "
            f"available host RAM is {observed} (total {total}) and available process commit is "
            f"{available_commit}; refusing model download/load. "
            "The headroom is a conservative preflight heuristic, not proof of CPU inference fit."
        )
        error.memory_floor = record
        raise error
    return record


def load_model(cfg,device_name,arm,allow_cpu_bf16_staging=False,artifact_dir=None,
               required_host_dtype=None,local_files_only=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device=torch.device(device_name)
    dtype=getattr(torch,cfg["sft_dtype"] if arm=="sft" else cfg["dtype"])
    weight_floor=None
    host_weight_floor=None
    phase="device_preflight"
    try:
        if device.type=="cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")
            if dtype==torch.bfloat16 and not torch.cuda.is_bf16_supported():
                raise RuntimeError("BF16 unsupported")
            phase="weight_memory_preflight"
            weight_floor=require_cuda_weight_memory_floor(torch,cfg["model"]["id"],dtype,device)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        else:
            if device.type=="cpu":
                phase="weight_memory_preflight"
                host_weight_floor=require_host_weight_memory_floor(
                    cfg["model"]["id"], required_host_dtype or dtype)
            if dtype!=torch.float32 and not (allow_cpu_bf16_staging and dtype==torch.bfloat16):
                raise ValueError("CPU reference requires float32 configuration")
        phase="checkpoint_validation"
        local=local_checkpoint(cfg)
        phase="model_weights_load"
        model=AutoModelForCausalLM.from_pretrained(str(local) if local else cfg["model"]["id"],
                  **({"revision":cfg["model"]["revision"]} if not local else {}),
                  torch_dtype=dtype,attn_implementation=cfg["attention_backend"],trust_remote_code=False,
                  use_safetensors=True,local_files_only=local_files_only).to(device)
        if device.type=="cuda":
            torch.cuda.synchronize(device)
            model._ic_swpl_model_load_memory={**(weight_floor or {}),
                "peak_allocated_during_load_bytes":torch.cuda.max_memory_allocated(device),
                "peak_reserved_during_load_bytes":torch.cuda.max_memory_reserved(device),
                "allocated_after_load_bytes":torch.cuda.memory_allocated(device),
                "reserved_after_load_bytes":torch.cuda.memory_reserved(device)}
        elif host_weight_floor is not None:
            model._ic_swpl_model_load_memory=host_weight_floor
        phase="tokenizer_load"
        tok=AutoTokenizer.from_pretrained(cfg["tokenizer"]["id"],
            revision=cfg["tokenizer"]["revision"],trust_remote_code=False,
            local_files_only=local_files_only)
        phase="model_finalize"
        model.config.use_cache=False
        model.requires_grad_(False)
        model.eval()
        if tok.eos_token_id is None or len(tok)>model.get_input_embeddings().num_embeddings:
            raise ValueError("incompatible tokenizer")
        return model,tok,device
    except Exception as exc:
        if artifact_dir is not None:
            failure={"schema":1,"state":"failed","phase":phase,
                     "error_type":type(exc).__name__,"error":str(exc),
                     "model_id":cfg["model"]["id"],"dtype":str(dtype),
                     "weight_memory_floor":(weight_floor or host_weight_floor
                                             or getattr(exc,"memory_floor",None))}
            if device.type=="cuda":
                try:
                    torch.cuda.synchronize(device)
                    free,total=torch.cuda.mem_get_info(device)
                    failure["cuda_memory_after_failure"]={
                        "free_vram_bytes":free,"total_vram_bytes":total,
                        "allocated_bytes":torch.cuda.memory_allocated(device),
                        "reserved_bytes":torch.cuda.memory_reserved(device),
                        "peak_allocated_bytes":torch.cuda.max_memory_allocated(device),
                        "peak_reserved_bytes":torch.cuda.max_memory_reserved(device)}
                except Exception as memory_exc:
                    failure["cuda_memory_capture_error"]=(type(memory_exc).__name__+
                                                           ": "+str(memory_exc))
            try:
                write_json(Path(artifact_dir)/"model_load_failure.json",failure)
            except Exception as diagnostic_exc:
                if hasattr(exc,"add_note"):
                    exc.add_note("model_load_failure.json could not be persisted: "+
                                 type(diagnostic_exc).__name__+": "+str(diagnostic_exc))
        raise


def prepare_evaluation_precision(model,training_dtype,evaluation_dtype):
    """Keep the training-base fingerprint, then optionally cast for dev sensitivity runs."""
    import torch
    if training_dtype not in {"float32","bfloat16"} or evaluation_dtype not in {"float32","bfloat16"}:
        raise ValueError("unsupported evaluation precision")
    training_base_sha=model_hash(model)
    target=getattr(torch,evaluation_dtype)
    if next(model.parameters()).dtype==target:
        evaluation_base_sha=training_base_sha
    else:
        model.to(dtype=target)
        evaluation_base_sha=model_hash(model)
    return training_base_sha,evaluation_base_sha


def resolved_evaluation_dtype(cfg,args):
    requested=getattr(args,"evaluation_dtype",None)
    if requested is None:
        if getattr(args,"max_job_seconds",None) is not None:
            raise ValueError("evaluation job limit override requires an explicit CPU development precision mode")
        return cfg["sft_dtype"] if args.arm=="sft" else cfg["dtype"]
    if (args.command not in {"eval","eval-shards"} or args.split!="dev"
            or args.arm=="sft" or cfg["dtype"]!="bfloat16"
            or requested not in {"float32","bfloat16"} or str(args.device)!="cpu"):
        raise ValueError("evaluation precision override is restricted to CPU FP32 sensitivity or BF16 preservation from BF16 development configs")
    return requested


def resolved_evaluation_job_seconds(cfg,args):
    requested=getattr(args,"max_job_seconds",None)
    if requested is None:
        return positive(cfg.get("max_job_seconds"),"max_job_seconds")
    if (type(requested)is not int or requested<2700
            or getattr(args,"evaluation_dtype",None) not in {"float32","bfloat16"}
            or getattr(args,"command",None)!="eval" or getattr(args,"split",None)!="dev"
            or getattr(args,"device",None)!="cpu" or cfg.get("dtype")!="bfloat16"):
        raise ValueError("extended job limit is restricted to CPU FP32 sensitivity or BF16-preserving development evaluation")
    return requested


def ids_for(tok,row,device,training=False):
    import torch
    ids=tok.apply_chat_template([{"role":"user","content":row["prompt"]}],tokenize=True,
                               add_generation_prompt=True,enable_thinking=False)
    if not isinstance(ids,list) or not ids or not isinstance(ids[0],int):
        raise ValueError("unexpected tokenizer output")
    p=torch.tensor([ids],device=device,dtype=torch.long)
    if not training:
        return p
    ans=tok.encode(row["reference"],add_special_tokens=False)+[tok.eos_token_id]
    if len(ans)<2:
        raise ValueError("empty target")
    full=torch.tensor([ids+ans],device=device,dtype=torch.long)
    labels=full.clone()
    labels[:,:len(ids)]=-100
    return p,full,labels


def prompt_condition(model,prompt):
    """Frozen mean token embedding used by the controller; prompt only."""
    import torch
    with torch.no_grad():
        return model.get_input_embeddings()(prompt).float().mean(dim=1).squeeze(0)


PROMPT_CONDITION_BATCH_SIZE=8


def prompt_conditions(model,prompts,device,batch_size=PROMPT_CONDITION_BATCH_SIZE):
    """Build ordered prompt-only mean embeddings with bounded-size batches."""
    import torch
    if batch_size < 1:
        raise ValueError("prompt condition batch size must be positive")
    prompts=list(prompts)
    if any(item.ndim!=2 or item.shape[0]!=1 or item.shape[1]<1 for item in prompts):
        raise ValueError("each prompt must have shape [1, nonzero_length]")
    embedding=model.get_input_embeddings()
    conditions=[]
    with torch.no_grad():
        for start in range(0,len(prompts),batch_size):
            batch=prompts[start:start+batch_size]
            lengths=[item.shape[1] for item in batch]
            width=max(lengths)
            ids=torch.zeros((len(batch),width),dtype=batch[0].dtype,device="cpu")
            for row,item in enumerate(batch):
                ids[row,:lengths[row]]=item[0].to(device="cpu")
            ids=ids.to(device)
            mask=torch.arange(width,device=device)[None,:] < torch.tensor(lengths,device=device)[:,None]
            vectors=embedding(ids).float()
            means=(vectors*mask.unsqueeze(-1)).sum(dim=1)/mask.sum(dim=1,keepdim=True)
            conditions.extend(means.unbind(0))
    return conditions


def move_training_tensors(prompt,full,labels,device):
    """Return a cached example on the training device (a no-op when pre-staged)."""
    return prompt.to(device),full.to(device),labels.to(device)


def pack_training_examples(examples,device):
    """Pack prompt/full/label tensors into three device buffers."""
    import torch
    if not examples:
        return [],0,0
    offsets=[]
    for prompt,full,labels in examples:
        if any(t.ndim!=2 or t.shape[0]!=1 for t in (prompt,full,labels)):
            raise ValueError("training examples must be single-row token tensors")
        if full.shape!=labels.shape or prompt.shape[1]>full.shape[1]:
            raise ValueError("training token and label shapes differ")
        offsets.append((prompt.numel(),full.numel(),labels.numel()))
    buffers=[]
    for column in range(3):
        parts=[example[column].reshape(-1) for example in examples]
        if len({part.dtype for part in parts})!=1:
            raise ValueError("training token tensor dtypes differ")
        buffers.append(torch.cat(parts).to(device))
    staged=[]
    positions=[0,0,0]
    for example,lengths in zip(examples,offsets):
        views=[]
        for column,length in enumerate(lengths):
            views.append(buffers[column][positions[column]:positions[column]+length].view_as(example[column]))
            positions[column]+=length
        staged.append(tuple(views))
    payload_bytes=sum(buffer.numel()*buffer.element_size() for buffer in buffers)
    return staged,payload_bytes,len(buffers)


def require_finite_update(finite_loss,gradient_norm):
    """Transfer one combined finite-status scalar before an optimizer update."""
    import torch
    status=((~finite_loss).to(torch.int32)
            +2*(~torch.isfinite(gradient_norm)).to(torch.int32))
    failed=int(status.item())
    if failed & 1:
        raise RuntimeError("nonfinite loss")
    if failed & 2:
        raise RuntimeError("nonfinite gradient norm")


def update_diagnostic_values(losses,gradient_norm):
    """Copy the loss and gradient norm to the host in one device transfer."""
    import torch
    if not losses:
        raise ValueError("optimizer update has no micro losses")
    values=torch.stack((torch.stack(losses).mean(),gradient_norm.detach())).detach().cpu().tolist()
    return float(values[0]),float(values[1])


class Harness:
    def __init__(self,cfg,model,tok,device,arm):
        from .distribution import Controller,BoundLinear,LowRank
        self.cfg,self.model,self.tok,self.device,self.arm=cfg,model,tok,device,arm
        self.wrapper=self.controller=None
        self.cap=0.
        if arm=="sft":
            model.requires_grad_(True)
            model.train()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        elif arm!="frozen":
            layer=model.model.layers[cfg["layer"]].mlp
            base=layer.down_proj
            if list(base.weight.shape)!=cfg["shape"]:
                raise ValueError("unexpected target shape")
            self.wrapper=BoundLinear(base)
            layer.down_proj=self.wrapper
            self.cap=cfg["alpha"]*base.weight.detach().float().square().mean().sqrt().item()
            rows,cols=cfg["shape"]
            if arm=="lora":
                self.controller=LowRank(rows,cols,cfg["lora_rank"]).to(device)
            else:
                d=0 if arm in {"swpl_ind","det"} else cfg["copula_dim"]
                self.controller=Controller(rows,cols,model.config.hidden_size,d,cfg["chunk"],
                                           initial_support_fraction=cfg.get("initial_support_fraction",.25)).to(device)

    def parameters(self):
        if self.arm=="sft":
            return list(self.model.parameters())
        return list(self.controller.parameters()) if self.controller is not None else []

    def effective(self,prompt,rng,mode=None,cap=None,condition=None):
        import torch
        if self.wrapper is None:
            return None
        base=self.wrapper.base.weight
        if self.arm=="lora":
            return self.controller.effective(base)
        h=prompt_condition(self.model,prompt) if condition is None else condition
        if (tuple(h.shape)!=(self.model.config.hidden_size,) or h.dtype!=torch.float32
                or h.device!=base.device):
            raise ValueError("prompt condition shape, dtype, or device mismatch")
        if mode is None:
            mode={"swpl_ind":"ind","swpl_corr_ind_eval":"ind","swpl_corr_mean_eval":"mean","det":"mean"}.get(self.arm,"corr")
        return self.controller.effective(base,h,self.cap if cap is None else cap,rng,mode,
                                         static=self.arm=="swpl_static",recompute=self.cfg["recompute"])

    def precision_audit(self,prompt):
        import torch
        from .precision import controller_rounding_audit
        if self.wrapper is None or self.arm=="lora":
            return None
        h=prompt_condition(self.model,prompt)
        return controller_rounding_audit(self.controller,self.wrapper.base.weight,h,self.cap,
                                         static=self.arm=="swpl_static")

    def bind(self,eff):
        return self.wrapper.bind(eff) if self.wrapper is not None else nullcontext()

    def counts(self):
        base=list(self.model.parameters())
        extra=list(self.controller.parameters()) if self.controller is not None else []
        return {"base_parameters":sum(p.numel() for p in base),
                "additional_parameters":sum(p.numel() for p in extra),
                "trainable_parameters":sum(p.numel() for p in self.parameters() if p.requires_grad),
                "base_tensor_bytes":sum(p.numel()*p.element_size() for p in base),
                "additional_tensor_bytes":sum(p.numel()*p.element_size() for p in extra)}


def initialize_run(args,c):
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"config.json",c)
    write_json(out/"status.json",{"state":"running","command":args.command})
    optimization=None
    if args.command=="train":
        profile=read_json(args.profile_results)
        decision=read_json(args.optimization_decision)
        write_json(out/"optimization_profile.json",profile)
        write_json(out/"optimization_decision.json",decision)
        optimization={"profile_sha256":digest(profile),"decision_sha256":digest(decision),
            "profile_commit":profile["provenance"]["git_commit"],
            "selected_chunk":decision["selected_chunk"],
            "selected_recompute":decision["selected_recompute"],
            "selected_optimizer_backend":decision["selected_optimizer_backend"],
            "selected_attention_backend":decision["selected_attention_backend"]}
    write_json(out/"run.json",{"command":args.command,"arm":getattr(args,"arm",None),"seed":getattr(args,"seed",None),
         "split":getattr(args,"split",None),"config_sha":digest(c),"git_commit":git_head(),
         "code_tree_sha":code_tree_sha(),"confirmation_sha":args.confirm_plan_sha,
         "device":getattr(args,"device",None),
         "confirmation_approval":getattr(args,"_confirmation_approval",None),
         "checkpoint":getattr(args,"checkpoint",None),
         "evaluation_dtype":(resolved_evaluation_dtype(c,args) if args.command in {"eval","eval-shards"}
                             else ("bfloat16" if args.command=="runtime-probe" else None)),
         "job_deadline_seconds":((getattr(args,"max_job_seconds",None) or c.get("max_job_seconds"))
                                 if args.command in {"eval","eval-shards","runtime-probe"} else None),
         "runtime_probe_config":({"thread_counts":args.thread_counts,"prompt_target_tokens":128,
             "max_new_tokens":32,"warmup_repeats":1,"measurement_repeats":2,
             "local_files_only":True,"task_scoring":False,"development_data_accessed":False}
             if args.command=="runtime-probe" else None),
         "resume_from":getattr(args,"resume_from",None),
         "shard_index":getattr(args,"shard_index",0),"eval_shards":c.get("eval_shards",1),
         "eval_batch_id":getattr(args,"_eval_batch_id",None),
         "execution_approval":({"reference":getattr(args,"approval_reference",None),
             "approved_total_runtime_seconds":getattr(args,"approved_total_runtime_seconds",None),
             "approved_command_budget_seconds":getattr(args,"approved_command_budget_seconds",None),
             "scope_kind":getattr(args,"approval_scope_kind","development"),
             "scope_started_unix_seconds":getattr(args,"approval_scope_started_unix_seconds",None),
             "approval_job":getattr(args,"approval_job",None),
             "ledger_path":str(Path(args.approval_ledger).resolve()) if getattr(args,"approval_ledger",None) else None,
             "ledger_entry_id":getattr(args,"_approval_ledger_entry_id",None)}
             if (getattr(args,"command",None) in {"smoke","profile","train","runtime-probe"}
                 or (getattr(args,"command",None)=="eval" and getattr(args,"split",None)=="dev"))
             else None),
         "optimization":optimization})
    if getattr(args,"data",None) and (Path(args.data)/"manifest.json").is_file():
        write_json(out/"data_manifest.json",read_json(Path(args.data)/"manifest.json"))
    return out


def sync(device):
    import torch
    if device.type=="cuda":
        torch.cuda.synchronize(device)


def resource_start(device):
    import torch
    sync(device)
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)
    return time.perf_counter()


def resource_end(device,start,out,timing_components=None,model_load_memory=None,
                 checkpoint_load_memory=None):
    import torch
    sync(device)
    d={"elapsed_seconds":time.perf_counter()-start,"peak_cuda_allocated_bytes":None,
       "peak_cuda_reserved_bytes":None,"model_load_memory":model_load_memory,
       "checkpoint_load_memory":checkpoint_load_memory,
       "process_memory":process_memory()}
    if timing_components is not None:
        samples=timing_components.get("optimizer_update_checkpoint_seconds_samples")
        updates=timing_components.get("optimizer_updates")
        if (not isinstance(samples,list) or type(updates) is not int or len(samples)!=updates
                or any(not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0
                       for value in samples)):
            raise ValueError("per-update training/checkpoint timing samples are incomplete or invalid")
        d["timing_components"]=timing_components
    if device.type=="cuda":
        d.update(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device))
    write_json(out/"resource_metrics.json",d)


def save_checkpoint(h,out,c,seed,base_sha):
    from safetensors.torch import save_file
    if h.arm=="sft":
        h.model.save_pretrained(out/"model",safe_serialization=True)
        h.tok.save_pretrained(out/"model")
        files={str(p.relative_to(out)):file_sha(p) for p in sorted((out/"model").rglob("*")) if p.is_file()}
        m={"files":files,"model_id":c["model"]["id"],"model_revision":c["model"]["revision"]}
        write_json(out/"model_manifest.json",m)
        sha=digest(m)
    else:
        path=out/"controller.safetensors"
        save_file({k:v.detach().cpu().contiguous() for k,v in h.controller.state_dict().items()},str(path))
        sha=file_sha(path)
    run_record=read_json(out/"run.json")
    write_json(out/"checkpoint.json",{"arm":h.arm,"seed":seed,"config_sha":digest(c),"base_sha":base_sha,
               "artifact_sha":sha,"git_commit":git_head(),"code_tree_sha":code_tree_sha(),
               "optimization":run_record.get("optimization")})


def atomic_torch_save(payload,path):
    """Atomically write and hash a sequential torch checkpoint without rereading it."""
    import os
    import hashlib
    import torch
    path=Path(path)
    tmp=path.with_name(path.name+".tmp")
    try:
        with tmp.open("wb") as f:
            hasher=hashlib.sha256()

            class HashingWriter:
                def __init__(self,handle):
                    self.handle=handle
                    self.written=0
                def write(self,data):
                    if self.handle.tell()!=self.written:
                        raise OSError("checkpoint serializer attempted nonsequential write")
                    count=self.handle.write(data)
                    hasher.update(memoryview(data)[:count])
                    self.written+=count
                    return count
                def __getattr__(self,name):
                    return getattr(self.handle,name)

            writer=HashingWriter(f)
            torch.save(payload,writer)
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(tmp,path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return hasher.hexdigest()


def rng_state():
    import numpy as np
    import torch
    return {"python":random.getstate(),"numpy":np.random.get_state(),
            "torch_cpu":torch.get_rng_state(),
            "torch_cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng_state(state):
    import numpy as np
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] is not None:
        if not torch.cuda.is_available() or len(state["torch_cuda"])!=torch.cuda.device_count():
            raise ValueError("CUDA RNG topology differs from resume checkpoint")
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_training_state(path,*,controller,optimizer,step,order,cursor,skipped,tokens,
                        order_rng,metrics_offset,metrics_sha,config_sha,base_sha,data_sha,code_sha):
    payload={"schema":1,"controller":controller.state_dict(),"optimizer":optimizer.state_dict(),
             "step":step,"order":order,"cursor":cursor,"skipped":skipped,"tokens":tokens,
             "order_rng":order_rng.getstate(),"rng":rng_state(),"metrics_offset":metrics_offset,
             "metrics_sha":metrics_sha,
             "config_sha":config_sha,"base_sha":base_sha,"data_sha":data_sha,"code_sha":code_sha}
    path=Path(path)
    generation=path.with_name(f"{path.stem}.step{step:08d}.{time.time_ns():020d}{path.suffix}")
    checksum=Path(str(generation)+".sha256")
    # Serialize to a fresh generation first. Never replace the last valid
    # payload before its checksum is durable: interruption during a repeated
    # save at the same optimizer step must leave the old generation readable.
    fd, payload_tmp_name = tempfile.mkstemp(prefix=generation.name+".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    payload_tmp = Path(payload_tmp_name)
    try:
        sha=atomic_torch_save(payload,payload_tmp)
        checksum_tmp=checksum.with_name(checksum.name+".tmp")
        checksum_tmp.write_text(sha+"  "+generation.name+"\n",encoding="ascii")
        # Windows requires a writable descriptor for fsync; Colab/Linux also
        # accepts this mode. The file was just written and is not modified.
        with checksum_tmp.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(payload_tmp,generation)
        os.replace(checksum_tmp,checksum)
    finally:
        payload_tmp.unlink(missing_ok=True)
        checksum.with_name(checksum.name+".tmp").unlink(missing_ok=True)
    latest=path.with_suffix(path.suffix+".latest")
    try:
        previous_latest_name=latest.read_text(encoding="ascii").strip()
    except (OSError,UnicodeError):
        previous_latest_name=None
    latest_tmp=latest.with_suffix(latest.suffix+".tmp")
    latest_tmp.write_text(generation.name+"\n",encoding="ascii")
    os.replace(latest_tmp,latest)
    # Normally retain the two newest complete generations. A just-published
    # payload and the previous pointer are pinned below until their sidecars
    # are visible, so delayed remote metadata may temporarily retain extras.
    generation_re=re.compile(re.escape(path.stem)+r"\.step(\d{8})\.(\d{20})"+
                             re.escape(path.suffix)+r"$")
    all_generations=[p for p in path.parent.glob(f"{path.stem}.step*{path.suffix}")
                     if generation_re.fullmatch(p.name)]
    # A crash after publishing the payload but before its checksum leaves an
    # orphan. It is never resumable and must not consume one of the two
    # fallback slots, or a later successful save could evict the last good
    # generation while retaining that orphan.
    generations=sorted(
        (p for p in all_generations if Path(str(p)+".sha256").is_file()),
        key=lambda p:(int(generation_re.fullmatch(p.name).group(1)),
                      int(generation_re.fullmatch(p.name).group(2))), reverse=True)
    keep={p for p in generations[:2]}
    # The just-published payload is authoritative even if a remote filesystem
    # temporarily delays visibility of its checksum sidecar. The latest
    # pointer already names it; deleting it as an orphan would invalidate that
    # pointer and can discard the newest recoverable state on a mounted filesystem.
    keep.add(generation)
    # The previous pointer may name a generation whose sidecar is temporarily
    # invisible during this cleanup pass. Preserve that just-prior candidate
    # too, even though publishing the new pointer has already replaced it.
    if isinstance(previous_latest_name,str) and generation_re.fullmatch(previous_latest_name):
        keep.add(path.parent/previous_latest_name)
    for orphan in all_generations:
        if orphan not in keep and not Path(str(orphan)+".sha256").is_file():
            orphan.unlink(missing_ok=True)
    for old in generations[2:]:
        old.unlink(missing_ok=True)
        Path(str(old)+".sha256").unlink(missing_ok=True)
    return sha,generation.stat().st_size


def load_training_state(path,*,controller,optimizer,config_sha,base_sha,data_sha,code_sha,device):
    import torch
    path=Path(path)
    # Generation files are written and checksummed before the latest pointer is
    # atomically replaced. A runtime can stop in that gap, or the pointer itself
    # can be lost on a mounted filesystem; scan all retained generations and recover the newest
    # checksum-valid one instead of trusting the pointer as the only index.
    generation_re=re.compile(re.escape(path.stem)+r"\.step(\d{8})\.(\d{20})"+
                             re.escape(path.suffix)+r"$")
    generations=sorted(
        (p for p in path.parent.glob(f"{path.stem}.step*{path.suffix}")
         if generation_re.fullmatch(p.name)),
        key=lambda p:(int(generation_re.fullmatch(p.name).group(1)),
                      int(generation_re.fullmatch(p.name).group(2))), reverse=True)
    def verified_sha(candidate):
        checksum=Path(str(candidate)+".sha256")
        try:
            fields=checksum.read_text(encoding="ascii").split()
            if (len(fields)!=2 or fields[1]!=candidate.name
                    or not re.fullmatch(r"[0-9a-f]{64}",fields[0])):
                return None
            return fields[0] if fields[0]==file_sha(candidate) else None
        except (OSError, UnicodeError, ValueError):
            return None
    expected={"config_sha":config_sha,"base_sha":base_sha,"data_sha":data_sha,"code_sha":code_sha}
    errors=[]
    state=None
    selected=None
    selected_sha=None
    for candidate in generations+[path]:
        if not candidate.is_file():
            continue
        candidate_sha=verified_sha(candidate)
        if candidate_sha is None:
            errors.append(f"{candidate.name}: checksum mismatch")
            continue
        try:
            payload=torch.load(candidate,map_location="cpu",weights_only=False)
            if not isinstance(payload,dict) or payload.get("schema")!=1:
                raise ValueError("resume checkpoint schema is invalid")
            if any(payload.get(key)!=value for key,value in expected.items()):
                raise ValueError("resume checkpoint provenance mismatch")
            validate_checkpoint_controller_optimizer(payload,controller,optimizer)
            order=payload.get("order")
            cursor=payload.get("cursor")
            step=payload.get("step")
            if (type(step) is not int or step<0
                    or not isinstance(order,list) or any(type(index) is not int for index in order)
                    or sorted(order)!=list(range(len(order))) or type(cursor) is not int
                    or not 0<=cursor<=len(order)
                    or type(payload.get("skipped")) is not int or payload["skipped"]<0
                    or type(payload.get("tokens")) is not int or payload["tokens"]<0):
                raise ValueError("resume progress state is invalid")
            rng=payload.get("rng")
            if not isinstance(rng,dict) or set(rng)!={"python","numpy","torch_cpu","torch_cuda"}:
                raise ValueError("resume RNG state is malformed")
            random.Random().setstate(rng["python"])
            import numpy as np
            np.random.RandomState().set_state(rng["numpy"])
            if not isinstance(rng["torch_cpu"],torch.Tensor) or rng["torch_cpu"].dtype!=torch.uint8:
                raise ValueError("resume CPU RNG state is malformed")
            torch.Generator(device="cpu").set_state(rng["torch_cpu"])
            cuda_rng=rng["torch_cuda"]
            if cuda_rng is not None:
                if (not isinstance(cuda_rng,list) or not torch.cuda.is_available()
                        or len(cuda_rng)!=torch.cuda.device_count()):
                    raise ValueError("resume CUDA RNG topology differs")
                for device_index,rng_state in enumerate(cuda_rng):
                    if not isinstance(rng_state,torch.Tensor) or rng_state.dtype!=torch.uint8:
                        raise ValueError("resume CUDA RNG state is malformed")
                    torch.Generator(device=f"cuda:{device_index}").set_state(rng_state)
            order_rng_state=payload.get("order_rng")
            random.Random().setstate(order_rng_state)
            metrics_offset=payload.get("metrics_offset")
            metrics_sha=payload.get("metrics_sha")
            if (type(metrics_offset) is not int or metrics_offset<0
                    or not isinstance(metrics_sha,str)
                    or not re.fullmatch(r"[0-9a-f]{64}",metrics_sha)):
                raise ValueError("resume metrics boundary is invalid")
            log_path=path.parent/"train_metrics.jsonl"
            if log_path.exists() or (path.parent/"run.json").is_file():
                if not log_path.is_file():
                    raise ValueError("resume training log is missing")
                with log_path.open("rb") as handle:
                    prefix=handle.read(metrics_offset)
                if (len(prefix)!=metrics_offset or (prefix and not prefix.endswith(b"\n"))
                        or metrics_chain_digest(prefix)!=metrics_sha):
                    raise ValueError("resume training log checkpoint prefix mismatch")
                records=prefix.splitlines()
                if len(records)!=step:
                    raise ValueError("resume training log step count mismatch")
                for expected_step,record in enumerate(records,start=1):
                    try:
                        logged_step=json.loads(record.decode("utf-8")).get("step")
                    except (UnicodeError,json.JSONDecodeError,AttributeError) as exc:
                        raise ValueError("resume training log prefix is malformed") from exc
                    if logged_step!=expected_step:
                        raise ValueError("resume training log step sequence mismatch")
        except Exception as exc:
            errors.append(f"{candidate.name}: {exc}")
            continue
        state=payload
        selected=candidate
        selected_sha=candidate_sha
        break
    if state is None:
        if not errors:
            raise ValueError("resume checkpoint checksum mismatch")
        raise ValueError("no restorable resume checkpoint generation: "+"; ".join(errors))
    controller.load_state_dict(state["controller"],strict=True)
    optimizer.load_state_dict(state["optimizer"])
    for group in optimizer.param_groups:
        for key,value in group.items():
            if isinstance(value,torch.Tensor):
                group[key]=value.to(device)
    restore_rng_state(state["rng"])
    state["_restored_checkpoint"]={"generation":selected.name,"sha256":selected_sha}
    return state


def audit_training_checkpoint(run_dir):
    """Read-only CPU verification of a terminal training run before runtime shutdown."""
    import torch

    folder=Path(run_dir).resolve()
    status=read_json(folder/"status.json")
    state_name=status.get("state")
    if state_name not in {"complete","failed"}:
        raise ValueError("training process is not terminal; do not stop the runtime yet")
    run=read_json(folder/"run.json")
    config=read_json(folder/"config.json")
    manifest=read_json(folder/"data_manifest.json")
    if run.get("command")!="train":
        raise ValueError("run is not a training run")
    if run.get("git_commit")!=git_head():
        raise ValueError("training git commit differs from this checkout")
    if run.get("config_sha")!=digest(config):
        raise ValueError("training config checksum mismatch")
    if run.get("code_tree_sha")!=code_tree_sha():
        raise ValueError("training code tree differs from this checkout")
    if not isinstance(run.get("base_sha"),str) or not re.fullmatch(r"[0-9a-f]{64}",run["base_sha"]):
        raise ValueError("training run is missing its base-weight fingerprint")
    resume_from=run.get("resume_from")
    resume_checkpoint=run.get("resume_checkpoint")
    if resume_from is None:
        if resume_checkpoint is not None:
            raise ValueError("run records a resume checkpoint without a resume source")
    else:
        if (not isinstance(resume_from,str) or not resume_from
                or not isinstance(resume_checkpoint,dict)
                or set(resume_checkpoint)!={"generation","sha256"}):
            raise ValueError("resumed run is missing selected checkpoint provenance")
        generation=resume_checkpoint["generation"]
        expected_sha=resume_checkpoint["sha256"]
        if (not isinstance(generation,str)
                or not re.fullmatch(r"training_state\.step\d{8}\.\d{20}\.pt",generation)
                or not isinstance(expected_sha,str)
                or not re.fullmatch(r"[0-9a-f]{64}",expected_sha)):
            raise ValueError("resumed checkpoint provenance is malformed")
        source=Path(resume_from)
        artifact=source/generation
        sidecar=Path(str(artifact)+".sha256")
        try:
            sidecar_fields=sidecar.read_text(encoding="ascii").split()
        except (OSError,UnicodeError) as exc:
            raise ValueError("selected resume checkpoint sidecar is unavailable") from exc
        if (len(sidecar_fields)!=2 or sidecar_fields[0]!=expected_sha
                or sidecar_fields[1]!=generation or not artifact.is_file()
                or file_sha(artifact)!=expected_sha):
            raise ValueError("selected resume checkpoint artifact is unavailable or changed")

    base=folder/"training_state.pt"
    pattern=re.compile(r"^training_state\.step(\d{8})\.(\d{20})\.pt$")
    candidates=[]
    for artifact in folder.glob("training_state.step*.pt"):
        match=pattern.fullmatch(artifact.name)
        sidecar=Path(str(artifact)+".sha256")
        if not match or not sidecar.is_file():
            continue
        try:
            fields=sidecar.read_text(encoding="ascii").split()
        except (OSError,UnicodeError):
            continue
        if len(fields)!=2 or fields[1]!=artifact.name or not re.fullmatch(r"[0-9a-f]{64}",fields[0]):
            continue
        try:
            actual_sha=file_sha(artifact)
        except OSError:
            continue
        if actual_sha!=fields[0]:
            continue
        candidates.append((int(match.group(1)),int(match.group(2)),artifact,fields[0]))
    candidates.sort(key=lambda item:(item[0],item[1]),reverse=True)
    if not candidates:
        raise ValueError("no checksum-valid optimizer checkpoint generation")

    log_path=folder/"train_metrics.jsonl"
    if not log_path.is_file():
        raise ValueError("training metrics log is missing")
    # Match train() and load_training_state(), which bind the whole immutable
    # manifest so checkpoint restore and shutdown audit use the same digest.
    data_sha=digest(manifest)
    expected={"config_sha":digest(config),"data_sha":data_sha,
              "code_sha":run["code_tree_sha"],"base_sha":run["base_sha"]}
    audit_controller,audit_optimizer=checkpoint_validation_components(config,run.get("arm"))
    errors=[]
    selected=None
    for step,timestamp,artifact,sha in candidates:
        try:
            payload=torch.load(artifact,map_location="cpu",weights_only=False)
            if payload.get("schema")!=1 or payload.get("step")!=step:
                raise ValueError("checkpoint schema/step mismatch")
            if any(payload.get(key)!=value for key,value in expected.items()):
                raise ValueError("checkpoint config/data/code provenance mismatch")
            if not re.fullmatch(r"[0-9a-f]{64}",payload.get("base_sha", "")):
                raise ValueError("checkpoint base-weight fingerprint is invalid")
            if audit_controller is not None:
                validate_checkpoint_controller_optimizer(payload,audit_controller,audit_optimizer)
            else:
                controller_state=payload.get("controller")
                optimizer_state=payload.get("optimizer")
                if (not isinstance(controller_state,dict) or not controller_state
                        or any(not isinstance(value,torch.Tensor) for value in controller_state.values())):
                    raise ValueError("checkpoint is missing controller or optimizer state")
                if (not isinstance(optimizer_state,dict)
                        or not isinstance(optimizer_state.get("state"),dict)
                        or not isinstance(optimizer_state.get("param_groups"),list)
                        or not optimizer_state["param_groups"]
                        or any(not isinstance(group,dict) for group in optimizer_state["param_groups"])):
                    raise ValueError("checkpoint optimizer state is malformed")
            order=payload.get("order")
            cursor=payload.get("cursor")
            if (not isinstance(order,list) or any(type(index) is not int for index in order)
                    or sorted(order)!=list(range(len(order))) or type(cursor) is not int
                    or not 0<=cursor<=len(order)
                    or type(payload.get("skipped")) is not int or payload["skipped"]<0
                    or type(payload.get("tokens")) is not int or payload["tokens"]<0):
                raise ValueError("checkpoint is missing training progress or RNG state")
            rng=payload.get("rng")
            if not isinstance(rng,dict) or set(rng)!={"python","numpy","torch_cpu","torch_cuda"}:
                raise ValueError("checkpoint RNG state is malformed")
            random.Random().setstate(rng["python"])
            import numpy as np
            np.random.RandomState().set_state(rng["numpy"])
            if not isinstance(rng["torch_cpu"],torch.Tensor) or rng["torch_cpu"].dtype!=torch.uint8:
                raise ValueError("checkpoint CPU RNG state is malformed")
            torch.Generator(device="cpu").set_state(rng["torch_cpu"])
            cuda_rng=rng["torch_cuda"]
            if cuda_rng is not None:
                if (not isinstance(cuda_rng,list) or not torch.cuda.is_available()
                        or len(cuda_rng)!=torch.cuda.device_count()
                        or any(not isinstance(value,torch.Tensor) or value.dtype!=torch.uint8
                               for value in cuda_rng)):
                    raise ValueError("checkpoint CUDA RNG topology/state differs from this runtime")
                for device, state in enumerate(cuda_rng):
                    torch.Generator(device=f"cuda:{device}").set_state(state)
            if not isinstance(payload.get("order_rng"),tuple):
                raise ValueError("checkpoint data-order RNG state is malformed")
            random.Random().setstate(payload["order_rng"])
            offset=payload.get("metrics_offset")
            expected_metrics_sha=payload.get("metrics_sha")
            if not isinstance(offset,int) or offset<0 or not re.fullmatch(r"[0-9a-f]{64}",expected_metrics_sha or ""):
                raise ValueError("checkpoint metrics boundary is invalid")
            with log_path.open("rb") as handle:
                prefix=handle.read(offset)
            if len(prefix)!=offset or (prefix and not prefix.endswith(b"\n")):
                raise ValueError("training log is shorter than checkpoint boundary or boundary is torn")
            if metrics_chain_digest(prefix)!=expected_metrics_sha:
                raise ValueError("training log checkpoint prefix checksum mismatch")
            records=prefix.splitlines()
            if len(records)!=step:
                raise ValueError("training log record count does not match checkpoint step")
            for expected_step,record in enumerate(records,start=1):
                try:
                    logged_step=json.loads(record.decode("utf-8")).get("step")
                except (UnicodeError,json.JSONDecodeError,AttributeError) as exc:
                    raise ValueError("training metrics prefix contains an invalid record") from exc
                if logged_step!=expected_step:
                    raise ValueError("training metrics step sequence does not match checkpoint")
            selected={"step":step,"timestamp":timestamp,"path":artifact,"sha256":sha,
                      "metrics_offset":offset,"metrics_sha256":expected_metrics_sha,
                      "uncheckpointed_log_bytes":log_path.stat().st_size-offset,
                      "base_sha":payload["base_sha"]}
            break
        except Exception as exc:
            errors.append(f"{artifact.name}: {exc}")
    if selected is None:
        raise ValueError("no restorable checkpoint generation: "+"; ".join(errors))

    target=config.get("steps")
    if not isinstance(target,int) or target<1 or selected["step"]>target:
        raise ValueError("checkpoint step is outside the configured training range")
    if state_name=="complete":
        if selected["step"]!=target:
            raise ValueError("completed run does not have a checkpoint at its target step")
        checkpoint=read_json(folder/"checkpoint.json")
        expected_checkpoint={"arm":run.get("arm"),"seed":run.get("seed"),
                             "config_sha":digest(config),"git_commit":run.get("git_commit"),
                             "code_tree_sha":run.get("code_tree_sha")}
        if any(checkpoint.get(key)!=value for key,value in expected_checkpoint.items()):
            raise ValueError("inference checkpoint provenance mismatch")
        if run.get("arm")=="sft":
            model_manifest=read_json(folder/"model_manifest.json")
            if digest(model_manifest)!=checkpoint.get("artifact_sha"):
                raise ValueError("SFT model manifest checksum mismatch")
            for relative,sha in model_manifest.get("files",{}).items():
                artifact=(folder/relative).resolve()
                if not artifact.is_relative_to(folder) or not artifact.is_file() or file_sha(artifact)!=sha:
                    raise ValueError("SFT model file checksum mismatch")
        else:
            artifact=folder/"controller.safetensors"
            if not artifact.is_file() or file_sha(artifact)!=checkpoint.get("artifact_sha"):
                raise ValueError("controller inference artifact checksum mismatch")
        selected["inference_artifact_sha256"]=checkpoint["artifact_sha"]
    latest_path=base.with_suffix(base.suffix+".latest")
    try:
        latest_name=latest_path.read_text(encoding="ascii").strip() if latest_path.is_file() else None
    except (OSError,UnicodeError):
        latest_name=None
    return {"run_dir":str(folder),"status":state_name,"arm":run.get("arm"),
            "seed":run.get("seed"),"configured_steps":target,**selected,
            "fallback_generation":selected["path"].name!=latest_name}


def persist_training_checkpoint_audit(run_dir):
    """Write a terminal checkpoint audit record beside a training run."""
    folder=Path(run_dir)
    try:
        result=audit_training_checkpoint(folder)
        result=json.loads(json.dumps(result,default=os.fspath))
    except Exception as exc:
        record={"state":"failed","run_dir":str(folder.resolve()),
                "error":type(exc).__name__,"message":str(exc),
                "audited_unix_seconds":int(time.time())}
    else:
        record={"state":"passed","result":result,
                "audited_unix_seconds":int(time.time())}
    write_json(folder/"checkpoint_audit.json",record)
    return record


def validate_checkpoint_bundle(c,args,source,base_sha=None):
    """Validate transferred artifacts and data before loading a large model."""
    path=Path(args.checkpoint).resolve()
    info=read_json(path/"checkpoint.json")
    run=read_json(path/"run.json")
    if read_json(path/"status.json").get("state")!="complete":
        raise ValueError("incomplete training run")
    expected={"arm":source,"seed":args.seed,"config_sha":digest(c),
              "git_commit":git_head(),"code_tree_sha":code_tree_sha()}
    if any(info.get(key)!=value for key,value in expected.items()):
        raise ValueError("checkpoint provenance mismatch")
    if (run.get("command")!="train" or any(run.get(key)!=value for key,value in expected.items())):
        raise ValueError("training run metadata mismatch")
    optimization=run.get("optimization")
    if not isinstance(optimization,dict) or info.get("optimization")!=optimization:
        raise ValueError("checkpoint optimization evidence metadata mismatch")
    profile=read_json(path/"optimization_profile.json")
    decision=read_json(path/"optimization_decision.json")
    if (digest(profile)!=optimization.get("profile_sha256")
            or digest(decision)!=optimization.get("decision_sha256")
            or profile.get("provenance",{}).get("git_commit")!=optimization.get("profile_commit")
            or profile.get("provenance",{}).get("training_code_sha")!=training_code_sha()
            or decision.get("profile_results_sha256")!=optimization.get("profile_sha256")
            or (decision.get("selected_chunk"),decision.get("selected_recompute"))!=
               (optimization.get("selected_chunk"),optimization.get("selected_recompute"))
            or decision.get("selected_optimizer_backend")!=optimization.get("selected_optimizer_backend")
            or decision.get("selected_attention_backend")!=optimization.get("selected_attention_backend")
            or (decision.get("selected_chunk"),decision.get("selected_recompute"))!=
               (c.get("chunk"),c.get("recompute"))):
        raise ValueError("checkpoint optimization evidence checksum or selection mismatch")
    if c.get("optimizer_backend")!=optimization.get("selected_optimizer_backend"):
        raise ValueError("checkpoint AdamW backend differs from reviewed optimization selection")
    if c.get("attention_backend")!=optimization.get("selected_attention_backend"):
        raise ValueError("checkpoint attention backend differs from reviewed optimization selection")
    from .profiling import validate_profile_decision
    validate_profile_decision(profile,decision)
    if base_sha is not None and info.get("base_sha")!=base_sha:
        raise ValueError("checkpoint base weight mismatch")

    old=read_json(path/"data_manifest.json")
    data_root=Path(args.data)
    now=read_json(data_root/"manifest.json")
    if old.get("source")!=now.get("source"):
        raise ValueError("checkpoint data source mismatch")
    for split in ("train","dev"):
        expected_sha=old.get("files",{}).get(split)
        actual_manifest_sha=now.get("files",{}).get(split)
        split_path=data_root/f"{split}.jsonl"
        if (not isinstance(expected_sha,str) or expected_sha!=actual_manifest_sha
                or not split_path.is_file() or file_sha(split_path)!=actual_manifest_sha):
            raise ValueError(f"checkpoint {split} data mismatch or corrupt split")

    from . import confirmation_4b as cf
    if cf.is_4b(c):
        cf.check_profile(c,profile,decision,read_json(path/"environment.json"))
        cf.verify_terminal(path,c,args,info,run)
    model_manifest=None
    if source=="sft":
        model_manifest=read_json(path/"model_manifest.json")
        if digest(model_manifest)!=info.get("artifact_sha"):
            raise ValueError("SFT manifest mismatch")
        for rel,sha in model_manifest["files"].items():
            artifact=(path/rel).resolve()
            if not artifact.is_relative_to(path) or not artifact.is_file() or file_sha(artifact)!=sha:
                raise ValueError("SFT file checksum mismatch")
    else:
        controller=path/"controller.safetensors"
        if not controller.is_file() or file_sha(controller)!=info.get("artifact_sha"):
            raise ValueError("controller checksum mismatch")
    return {"path":path,"info":info,"model_manifest":model_manifest}


def load_checkpoint(h,c,args,base_sha,bundle=None):
    import torch
    from safetensors.torch import load_file
    source="swpl_corr" if h.arm in {"swpl_corr_ind_eval","swpl_corr_mean_eval"} else h.arm
    bundle=bundle or validate_checkpoint_bundle(c,args,source,base_sha)
    path,info=bundle["path"],bundle["info"]
    if info.get("base_sha")!=base_sha:
        raise ValueError("checkpoint base weight mismatch")
    if source=="sft":
        del h.model
        from transformers import AutoModelForCausalLM
        h.model=AutoModelForCausalLM.from_pretrained(path/"model",torch_dtype=getattr(torch,c["dtype"]),
                 attn_implementation=c["attention_backend"],trust_remote_code=False,use_safetensors=True).to(h.device)
        h.model.requires_grad_(False)
    else:
        h.controller.load_state_dict(load_file(str(path/"controller.safetensors")),strict=True)


def summarize_training_input_cache(input_cache):
    """Count cached prompt conditions from the four-field training cache rows."""
    if any(not isinstance(entry, (tuple, list)) or len(entry) != 4 for entry in input_cache):
        raise ValueError("training input cache rows must contain exactly four fields")
    conditions=[entry[3] for entry in input_cache if entry[3] is not None]
    return len(conditions),sum(condition.numel()*condition.element_size() for condition in conditions)


def train(args,c,out):
    import torch
    setup_started=time.perf_counter()
    seed_all(args.seed)
    rows=checked_rows(args.data,"train",c)
    model,tok,device=load_model(c,args.device,args.arm,artifact_dir=out)
    model_load_memory=getattr(model,"_ic_swpl_model_load_memory",None)
    h=Harness(c,model,tok,device,args.arm)
    sync(device)
    cache_started=time.perf_counter()
    input_cache=[]
    cache_condition=h.wrapper is not None and args.arm!="lora"
    token_rows=[]
    for row in rows:
        check_deadline(args)
        prompt_cpu,full_cpu,labels_cpu=ids_for(tok,row,torch.device("cpu"),True)
        token_rows.append((prompt_cpu,full_cpu,labels_cpu))
    eligible_indices=[index for index,(_,full_cpu,_) in enumerate(token_rows)
                      if full_cpu.shape[1]<=c["max_tokens"]]
    eligible_index_set=set(eligible_indices)
    cached_conditions=(prompt_conditions(model,[token_rows[index][0] for index in eligible_indices],device,
                                         PROMPT_CONDITION_BATCH_SIZE)
                       if cache_condition else [])
    condition_by_index=dict(zip(eligible_indices,cached_conditions))
    token_stage_started=time.perf_counter()
    staged_token_rows,token_payload_bytes,token_buffer_count=pack_training_examples(
        [token_rows[index] for index in eligible_indices],device)
    staged_by_index=dict(zip(eligible_indices,staged_token_rows))
    for index,(prompt_cpu,full_cpu,labels_cpu) in enumerate(token_rows):
        if index in eligible_index_set:
            prompt_cpu,full_cpu,labels_cpu=staged_by_index[index]
        input_cache.append((prompt_cpu,full_cpu,labels_cpu,condition_by_index.get(index)))
    del token_rows,staged_token_rows,staged_by_index,condition_by_index,cached_conditions
    del eligible_indices,eligible_index_set
    sync(device)
    token_stage_seconds=time.perf_counter()-token_stage_started
    input_cache_seconds=time.perf_counter()-cache_started
    input_cache_bytes=sum(t.numel()*t.element_size() for entry in input_cache
                          for t in entry if isinstance(t,torch.Tensor))
    condition_cache_count,condition_cache_bytes=summarize_training_input_cache(input_cache)
    write_json(out/"input_cache.json",{
        "examples":len(input_cache),"tensor_bytes":input_cache_bytes,
        "prompt_conditions_cached":cache_condition,
        "prompt_condition_count":condition_cache_count,
        "prompt_condition_bytes":condition_cache_bytes,
        "device_staged_examples":sum(entry[0].device.type=="cuda" for entry in input_cache),
        "device_staged_token_bytes":token_payload_bytes if device.type=="cuda" else 0,
        "device_token_buffer_count":token_buffer_count if device.type=="cuda" else 0,
        "device_token_stage_seconds":token_stage_seconds,
        "prompt_condition_batch_size":PROMPT_CONDITION_BATCH_SIZE,
        "prompt_condition_lookup_batches":((condition_cache_count+PROMPT_CONDITION_BATCH_SIZE-1)
                                             // PROMPT_CONDITION_BATCH_SIZE),
        "preparation_seconds":input_cache_seconds,
        "conditioning_source":"prompt token IDs only"})
    base_sha=model_hash(model)
    write_json(out/"environment.json",environment(device))
    write_json(out/"parameter_counts.json",h.counts())
    opt=make_adamw(h.parameters(),lr=c["sft_lr"] if args.arm=="sft" else c["lr"],
                   weight_decay=c["weight_decay"],backend=c["optimizer_backend"])
    order_rng=random.Random(args.seed)
    order=list(range(len(rows)))
    order_rng.shuffle(order)
    cursor,skipped,tokens=0,0,0
    step_start=0
    resume_checkpoint=None
    metrics_sha=hashlib.sha256(b"").hexdigest()
    log_path=out/"train_metrics.jsonl"
    data_manifest=read_json(Path(args.data)/"manifest.json")
    data_sha=digest(data_manifest)
    checkpoint_path=out/"training_state.pt"
    run_code_sha=code_tree_sha()
    if read_json(out/"run.json").get("code_tree_sha")!=run_code_sha:
        raise RuntimeError("training source tree changed after run initialization")
    if args.resume_from:
        source=Path(args.resume_from)
        if read_json(source/"status.json").get("state")=="complete":
            raise ValueError("cannot resume a completed training run")
        source_state=source/"training_state.pt"
        state=load_training_state(source_state,controller=h.model if args.arm=="sft" else h.controller,
            optimizer=opt,config_sha=digest(c),base_sha=base_sha,data_sha=data_sha,
            code_sha=run_code_sha,device=device)
        resume_checkpoint=state["_restored_checkpoint"]
        step_start=state["step"]
        order=state["order"]
        cursor,skipped,tokens=state["cursor"],state["skipped"],state["tokens"]
        order_rng.setstate(state["order_rng"])
        if not 0<=step_start<=c["steps"] or len(order)!=len(rows) or sorted(order)!=list(range(len(rows))) or not 0<=cursor<=len(order):
            raise ValueError("invalid resume progress state")
        source_log=source/"train_metrics.jsonl"
        if not source_log.is_file() or source_log.stat().st_size<state["metrics_offset"]:
            raise ValueError("resume training log is missing or truncated")
        prefix=source_log.read_bytes()[:state["metrics_offset"]]
        if prefix and not prefix.endswith(b"\n"):
            raise ValueError("resume metric offset is not a record boundary")
        if metrics_chain_digest(prefix)!=state["metrics_sha"]:
            raise ValueError("resume training log checksum mismatch")
        metrics_sha=state["metrics_sha"]
        log_path.write_bytes(prefix)
    run_info=read_json(out/"run.json")
    run_info.update(base_sha=base_sha,training_step_start=step_start,training_steps_target=c["steps"],
                    resume_checkpoint=resume_checkpoint)
    write_json(out/"run.json",run_info)
    start=resource_start(device)
    with log_path.open("a" if args.resume_from else "x",encoding="utf-8",newline="\n") as log:
        initial_checkpoint_started=time.perf_counter()
        _,initial_checkpoint_bytes=save_training_state(checkpoint_path,
            controller=h.model if args.arm=="sft" else h.controller,optimizer=opt,
            step=step_start,order=order,cursor=cursor,skipped=skipped,tokens=tokens,
            order_rng=order_rng,metrics_offset=log.tell(),metrics_sha=metrics_sha,
            config_sha=digest(c),base_sha=base_sha,data_sha=data_sha,code_sha=run_code_sha)
        initial_checkpoint_seconds=time.perf_counter()-initial_checkpoint_started
        timing_components={"setup_seconds_before_training_loop":time.perf_counter()-setup_started,
                       "input_cache_preparation_seconds":input_cache_seconds,
                       "initial_checkpoint_io_seconds":initial_checkpoint_seconds,
                       "initial_checkpoint_bytes":initial_checkpoint_bytes,
                       "training_step_start":step_start,
                       "training_steps_target":c["steps"],
                       "optimizer_update_seconds_total":0.,
                       "optimizer_update_checkpoint_seconds_samples":[],
                       "update_checkpoint_io_seconds_total":0.,"update_checkpoint_bytes_total":0,
                       "update_checkpoint_bytes_max":0,
                       "update_checkpoint_hash_read_bytes_avoided_total":0,"optimizer_updates":0}
        for step in range(step_start,c["steps"]):
            opt.zero_grad(set_to_none=True)
            update_started=time.perf_counter()
            values=[]
            finite_loss=torch.ones((),dtype=torch.bool,device=device)
            for micro in range(c["grad_accum"]):
                check_deadline(args)
                for attempt in range(len(rows)*2):
                    if cursor==len(order):
                        order_rng.shuffle(order)
                        cursor=0
                    row_index=order[cursor]
                    row=rows[row_index]
                    cursor+=1
                    prompt_cpu,full_cpu,labels_cpu,condition_cache=input_cache[row_index]
                    if full_cpu.shape[1]<=c["max_tokens"]:
                        prompt,full,labels=move_training_tensors(
                            prompt_cpu,full_cpu,labels_cpu,device)
                        break
                    skipped+=1
                else:
                    raise RuntimeError("no eligible training examples")
                condition=condition_cache
                eff=h.effective(prompt,rng_for(device,args.seed,step,micro,"train"),condition=condition)
                with h.bind(eff):
                    # Each example is an unpadded sequence. Omitting an all-ones mask
                    # lets Qwen3 SDPA use is_causal directly without a GPU->CPU mask check.
                    loss=model(input_ids=full,labels=labels,use_cache=False).loss
                    finite_loss &= torch.isfinite(loss.detach())
                    (loss/c["grad_accum"]).backward()
                values.append(loss.detach())
                tokens+=full.shape[1]-prompt.shape[1]
            grad=torch.nn.utils.clip_grad_norm_(h.parameters(),c["grad_clip"],error_if_nonfinite=False)
            require_finite_update(finite_loss,grad)
            opt.step()
            sync(device)
            timing_components["optimizer_update_seconds_total"]+=time.perf_counter()-update_started
            timing_components["optimizer_updates"]+=1
            loss_mean,grad_norm_value=update_diagnostic_values(values,grad)
            record=(json.dumps({"step":step+1,"loss":loss_mean,"grad_norm":grad_norm_value,
                                "target_tokens":tokens,"length_skips":skipped})+"\n").encode("utf-8")
            checkpoint_started=time.perf_counter()
            log.write(record.decode("utf-8"))
            log.flush()
            os.fsync(log.fileno())
            metrics_sha=metrics_chain_next(metrics_sha,record)
            _,checkpoint_bytes=save_training_state(checkpoint_path,controller=h.model if args.arm=="sft" else h.controller,
                optimizer=opt,step=step+1,order=order,cursor=cursor,skipped=skipped,tokens=tokens,
                order_rng=order_rng,metrics_offset=log.tell(),
                metrics_sha=metrics_sha,config_sha=digest(c),base_sha=base_sha,
                data_sha=data_sha,code_sha=run_code_sha)
            timing_components["update_checkpoint_bytes_total"]+=checkpoint_bytes
            timing_components["update_checkpoint_hash_read_bytes_avoided_total"]+=checkpoint_bytes
            timing_components["update_checkpoint_bytes_max"] = max(
                timing_components["update_checkpoint_bytes_max"],checkpoint_bytes)
            timing_components["update_checkpoint_io_seconds_total"]+=time.perf_counter()-checkpoint_started
            timing_components["optimizer_update_checkpoint_seconds_samples"].append(
                time.perf_counter()-update_started)
            check_deadline(args)
    if args.arm!="sft" and model_hash(model)!=base_sha:
        raise RuntimeError("frozen base changed")
    final_artifact_started=time.perf_counter()
    save_checkpoint(h,out,c,args.seed,base_sha)
    timing_components["final_artifact_save_seconds"]=time.perf_counter()-final_artifact_started
    resource_end(device,start,out,timing_components,model_load_memory)


def profile_training(args,c,out):
    """Profile controller chunk/recompute, AdamW, and Qwen attention candidates."""
    import copy
    import torch
    from .profiling import (PROFILE_SAMPLING_METHOD, PROFILE_SCHEMA, PROFILE_VARIANTS,
                            controller_difference, controller_sha,
                            profile_config_record,
                            profile_order, same_profile_hardware, summarize_profile_variants,
                            sample_length_stratified_indices, validate_f1_artifacts)

    check_deadline(args)
    if c["optimizer_backend"]!="default":
        raise ValueError("profile reference config must use the default AdamW backend")
    f1=validate_f1_artifacts(args.f1_run,c,git_head(),code_tree_sha(),args.seed)
    seed_all(args.seed)
    data_load_started=time.perf_counter()
    rows=checked_rows(args.data,"train",c)
    train_data_load_seconds=time.perf_counter()-data_load_started
    model_load_started=time.perf_counter()
    model,tok,device=load_model(c,args.device,"swpl_corr",artifact_dir=out)
    model_load_memory=getattr(model,"_ic_swpl_model_load_memory",None)
    sync(device)
    model_load_seconds=time.perf_counter()-model_load_started
    if device.type!="cuda":
        raise ValueError("pre-training performance profile requires an explicitly approved CUDA device")
    if c["chunk"]!=65536:
        raise ValueError("profile reference requires the reviewed 65536 controller chunk")
    preparation_started=time.perf_counter()
    eligible=[]
    for row in rows:
        check_deadline(args)
        prompt,full,labels=ids_for(tok,row,torch.device("cpu"),True)
        if full.shape[1]<=c["max_tokens"]:
            eligible.append((row,prompt,full,labels))
    if len(eligible)<c["grad_accum"]:
        raise RuntimeError("training split lacks enough profile examples within max_tokens")
    fixed_indices=sample_length_stratified_indices(
        [int(item[2].shape[1]) for item in eligible],c["grad_accum"],args.seed)
    condition_started=time.perf_counter()
    eligible_conditions=prompt_conditions(model,[item[1] for item in eligible],device,
                                          PROMPT_CONDITION_BATCH_SIZE)
    sync(device)
    condition_preparation_seconds=time.perf_counter()-condition_started
    fixed_conditions=[eligible_conditions[index] for index in fixed_indices]
    condition_cache_bytes=sum(t.numel()*t.element_size() for t in eligible_conditions)
    token_stage_started=time.perf_counter()
    staged_token_rows,token_cache_device_bytes,token_buffer_count=pack_training_examples(
        [(prompt,full,labels) for _,prompt,full,labels in eligible],device)
    staged_eligible=[(row,*tokens) for (row,_,_,_),tokens in zip(eligible,staged_token_rows)]
    del staged_token_rows,eligible
    sync(device)
    token_cache_stage_seconds=time.perf_counter()-token_stage_started
    fixed=[staged_eligible[index] for index in fixed_indices]
    # This interval includes row tokenization, condition caching, and device staging.
    input_preparation_seconds=time.perf_counter()-preparation_started

    layer=model.model.layers[c["layer"]].mlp
    original=layer.down_proj
    base_sha=model_hash(model)
    if base_sha!=f1["base_sha"]:
        raise ValueError("F1 smoke frozen base weights differ from profile model")
    base_gradients_absent=not any(p.grad is not None for p in model.parameters())
    environment_record=environment(device)
    same_profile_hardware(f1["environment"],environment_record)
    write_json(out/"environment.json",environment_record)
    write_json(out/"profile_inputs.json",{
        "split":"train","data_manifest_sha":digest(read_json(Path(args.data)/"manifest.json")),
        "training_data_sha":training_data_sha(read_json(Path(args.data)/"manifest.json")),
        "sampling_method":PROFILE_SAMPLING_METHOD,
        "total_vram_bytes":environment_record["vram_bytes"],
        "sampling":"one train row sampled uniformly within each equal-rank full-sequence-length stratum using profile seed; no replacement",
        "f1_run":str(Path(args.f1_run).resolve()),"f1_run_sha256":f1["run_sha256"],
        "f1_summary_sha256":f1["summary_sha256"],"f1_base_sha":f1["base_sha"],
        "train_data_load_seconds":train_data_load_seconds,
        "model_load_seconds":model_load_seconds,
        "model_load_memory":model_load_memory,
        "input_preparation_seconds":input_preparation_seconds,
        "prompt_condition_preparation_seconds":condition_preparation_seconds,
        "prompt_condition_cache_examples":len(eligible_conditions),
        "prompt_condition_cache_bytes":condition_cache_bytes,
        "device_staged_token_examples":len(staged_eligible) if device.type=="cuda" else 0,
        "device_staged_token_bytes":token_cache_device_bytes if device.type=="cuda" else 0,
        "device_token_buffer_count":token_buffer_count if device.type=="cuda" else 0,
        "device_token_stage_seconds":token_cache_stage_seconds,
        "prompt_condition_batch_size":PROMPT_CONDITION_BATCH_SIZE,
        "prompt_condition_lookup_batches":((len(eligible_conditions)+PROMPT_CONDITION_BATCH_SIZE-1)
                                             // PROMPT_CONDITION_BATCH_SIZE),
        "row_ids":[str(item[0]["id"]) for item in fixed],
        "input_tokens":[int(item[1].shape[1]) for item in fixed],
        "target_tokens":[int((item[3]!=-100).sum().item()) for item in fixed],
        "official_test_read":False,"task_scores_computed":False,
        "measured_candidate_order":{str(repeat):[list(item) for item in profile_order(repeat)]
                                    for repeat in (0,1)}})

    initial_hash=None
    variant_states={}
    results=[]
    initial_controller_state=None
    initial_rng_state=None
    repeat_reference_states={}

    def build_harness(chunk,recompute):
        nonlocal initial_hash,initial_controller_state,initial_rng_state
        layer.down_proj=original
        variant=copy.deepcopy(c)
        variant["chunk"]=chunk
        variant["recompute"]=recompute
        seed_all(args.seed)
        harness=Harness(variant,model,tok,device,"swpl_corr")
        if initial_controller_state is None:
            initial_controller_state={k:v.detach().cpu().clone() for k,v in harness.controller.state_dict().items()}
            initial_rng_state=torch.cuda.get_rng_state_all() if device.type=="cuda" else torch.get_rng_state()
        else:
            harness.controller.load_state_dict(initial_controller_state)
        state_hash=controller_sha(harness.controller.state_dict())
        if initial_hash is None:
            initial_hash=state_hash
        elif state_hash!=initial_hash:
            raise RuntimeError("profile variants did not start from identical controller state")
        return harness,state_hash

    def one_micro(harness,item,condition,index):
        _,prompt_cpu,full_cpu,labels_cpu=item
        prompt,full,labels=move_training_tensors(prompt_cpu,full_cpu,labels_cpu,device)
        eff=harness.effective(prompt,rng_for(device,args.seed,"profile",index),condition=condition)
        with harness.bind(eff):
            loss=model(input_ids=full,labels=labels,use_cache=False).loss
            (loss/c["grad_accum"]).backward()
        return loss.detach()

    reference_attention_backend=model.config._attn_implementation

    def record_failure(chunk,recompute,optimizer_backend,attention_backend,repeat,phase,exc):
        if isinstance(exc,tuple) and len(exc)==3:
            error_type,error_message,is_oom=exc
        else:
            error_type,error_message,is_oom=type(exc).__name__,str(exc),isinstance(exc,torch.cuda.OutOfMemoryError)
        results.append({"chunk":chunk,"recompute":recompute,
            "optimizer_backend":optimizer_backend,"attention_backend":attention_backend,
            "repeat":repeat,
            "ok":False,
            "phase":phase,"oom":is_oom,
            "error_type":error_type,"error":error_message})
        write_json(out/"profile_results.json",{
            "schema":PROFILE_SCHEMA,"status":"partial","variants":results,
            "selection":"manual review required; no automatic winner"})

    failed_variants={}
    try:
        # Warm the exact gradient-accumulated optimizer-update shape used below.
        # These updates are discarded and excluded from measurements.
        for chunk,recompute,optimizer_backend,attention_backend in PROFILE_VARIANTS:
            check_deadline(args)
            h=optimizer=None
            try:
                model.config._attn_implementation=attention_backend
                h,_=build_harness(chunk,recompute)
                optimizer=make_adamw(h.parameters(),lr=c["lr"],weight_decay=c["weight_decay"],
                                     backend=optimizer_backend)
                optimizer.zero_grad(set_to_none=True)
                warmup_finite=torch.ones((),dtype=torch.bool,device=device)
                for index,item in enumerate(fixed):
                    check_deadline(args)
                    loss=one_micro(h,item,fixed_conditions[index],index)
                    warmup_finite &= torch.isfinite(loss)
                finite_gradients=torch.ones((),dtype=torch.bool,device=device)
                if any(p.grad is None for p in h.parameters()):
                    raise RuntimeError("invalid warmup controller gradient")
                for parameter in h.parameters():
                    finite_gradients &= torch.isfinite(parameter.grad).all()
                if any(p.grad is not None for p in model.parameters()):
                    raise RuntimeError("frozen base received a warmup gradient")
                warmup_norm=torch.nn.utils.clip_grad_norm_(
                    h.parameters(),c["grad_clip"],error_if_nonfinite=False)
                require_finite_update(warmup_finite & finite_gradients,warmup_norm)
                optimizer.step()
                sync(device)
            except BaseException as exc:
                record_failure(chunk,recompute,optimizer_backend,attention_backend,-1,"warmup",exc)
                failed_variants[(chunk,recompute,optimizer_backend,attention_backend)]=(type(exc).__name__,str(exc),
                    isinstance(exc,torch.cuda.OutOfMemoryError))
                if isinstance(exc,(TimeoutError,KeyboardInterrupt,SystemExit)):
                    raise
                exc.__traceback__=None
            finally:
                layer.down_proj=original
                if h is not None:
                    del h
                if optimizer is not None:
                    del optimizer
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()

        rounds=2
        for repeat in range(rounds):
            candidates=profile_order(repeat)
            for chunk,recompute,optimizer_backend,attention_backend in candidates:
                check_deadline(args)
                key=(chunk,recompute,optimizer_backend,attention_backend)
                if key in failed_variants:
                    record_failure(chunk,recompute,optimizer_backend,attention_backend,repeat,
                                   "skipped_after_warmup",failed_variants[key])
                    continue
                h=optimizer=None
                try:
                    model.config._attn_implementation=attention_backend
                    h,initial_state_sha=build_harness(chunk,recompute)
                    optimizer=make_adamw(h.parameters(),lr=c["lr"],weight_decay=c["weight_decay"],
                                         backend=optimizer_backend)
                    optimizer.zero_grad(set_to_none=True)
                    if device.type=="cuda":
                        torch.cuda.set_rng_state_all(initial_rng_state)
                    else:
                        torch.set_rng_state(initial_rng_state)
                    sync(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    started=time.perf_counter()
                    losses=[]
                    finite_losses=torch.ones((),dtype=torch.bool,device=device)
                    for index,item in enumerate(fixed):
                        check_deadline(args)
                        loss=one_micro(h,item,fixed_conditions[index],index)
                        losses.append(loss)
                        finite_losses &= torch.isfinite(loss)
                    if any(p.grad is not None for p in model.parameters()):
                        raise RuntimeError("frozen base received a profile gradient")
                    gradient_norm=torch.nn.utils.clip_grad_norm_(
                        h.parameters(),c["grad_clip"],error_if_nonfinite=False)
                    require_finite_update(finite_losses,gradient_norm)
                    optimizer.step()
                    # Match train() timing: CUDA optimizer kernels are async, so
                    # synchronize before recording the candidate's elapsed time.
                    sync(device)
                    loss_diagnostic,gradient_norm_diagnostic=update_diagnostic_values(
                        losses,gradient_norm)
                    elapsed=time.perf_counter()-started
                    result={"chunk":chunk,"recompute":recompute,
                        "optimizer_backend":optimizer_backend,"attention_backend":attention_backend,
                        "repeat":repeat,
                        "ok":True,"phase":"measurement_saved",
                        "initial_controller_sha":initial_state_sha,
                        "loss_mean_diagnostic_only":loss_diagnostic,
                        "gradient_norm":gradient_norm_diagnostic,
                        "elapsed_seconds":elapsed,
                        "peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated(device),
                        "peak_cuda_reserved_bytes":torch.cuda.max_memory_reserved(device),
                        "train_micro_forwards":len(fixed)}
                    results.append(result)
                    # Preserve the completed measurement before CPU-side analysis.
                    write_json(out/"profile_results.json",{
                        "schema":PROFILE_SCHEMA,"status":"partial","variants":results,
                        "selection":"manual review required; no automatic winner"})
                    updated={k:v.detach().cpu().clone() for k,v in h.controller.state_dict().items()}
                    result["updated_controller_sha"]=controller_sha(updated)
                    result["phase"]="measured_update"
                    repeat_reference_states.setdefault(repeat,{})[key]=updated
                    if repeat==0:
                        variant_states[key]=updated
                    elif key in variant_states:
                        result["repeat_update_difference"]=(
                            controller_difference(variant_states[key],updated))
                    write_json(out/"profile_results.json",{
                        "schema":PROFILE_SCHEMA,"status":"partial","variants":results,
                        "selection":"manual review required; no automatic winner"})
                except Exception as exc:
                    record_failure(chunk,recompute,optimizer_backend,attention_backend,repeat,
                                   "measured_update",exc)
                    if isinstance(exc,TimeoutError):
                        raise
                    exc.__traceback__=None
                finally:
                    layer.down_proj=original
                    model.zero_grad(set_to_none=True)
                    if optimizer is not None:
                        del optimizer
                    if h is not None:
                        del h
                    torch.cuda.empty_cache()
        for result in results:
            if not result.get("ok"):
                continue
            reference=repeat_reference_states.get(result["repeat"],{}).get(
                (65536,True,"default","sdpa"))
            if reference is None:
                continue
            candidate=repeat_reference_states[result["repeat"]][
                (result["chunk"],result["recompute"],result["optimizer_backend"],
                 result["attention_backend"])]
            result["update_difference_from_reference"]=controller_difference(reference,candidate)
    finally:
        layer.down_proj=original
        model.config._attn_implementation=reference_attention_backend

    if model_hash(model)!=base_sha or not base_gradients_absent:
        raise RuntimeError("profile mutated the frozen base or found unexpected gradients")
    expected=set(PROFILE_VARIANTS)
    all_succeeded=all((65536,True,"default","sdpa") in repeat_reference_states.get(repeat,{})
                      for repeat in (0,1)) and all(
        sum(1 for item in results if item.get("ok") and
            (item["chunk"],item["recompute"],item["optimizer_backend"],
             item["attention_backend"])==key)==2
        for key in expected)
    write_json(out/"profile_results.json",{
        "schema":PROFILE_SCHEMA,"status":"complete" if all_succeeded else "complete_with_failures","variants":results,
        "model_base_sha":base_sha,"controller_initial_sha":initial_hash,
        "provenance":{"git_commit":git_head(),"code_tree_sha":code_tree_sha(),
                      "training_code_sha":training_code_sha(),
                      "config_sha":digest(c),"seed":args.seed},
        "profile_config":profile_config_record(c),
        "model_load_seconds":model_load_seconds,
        "input_preparation_seconds":input_preparation_seconds,
        "profile_inputs":read_json(out/"profile_inputs.json"),
        "summary":summarize_profile_variants(results),
        "selection":"manual review required; no automatic winner",
        "scope":"one optimizer update on fixed train split rows; no dev/test reads or task scoring"})


@contextmanager
def qwen_unpadded_attention_context(model, enabled):
    """Skip redundant causal-mask checks only when the caller guarantees no padding."""
    if type(enabled) is not bool:
        raise ValueError("enabled must be boolean")
    if not enabled:
        yield
        return
    core=getattr(model,"model",None)
    original=getattr(core,"_update_causal_mask",None)
    if not callable(original):
        raise ValueError("unpadded generation optimization requires a Qwen3 causal-mask builder")
    missing=object()
    prior=core.__dict__.get("_update_causal_mask",missing)

    def omit_padding_mask(attention_mask,input_tensor,cache_position,past_key_values,
                          output_attentions=False):
        return original(None,input_tensor,cache_position,past_key_values,output_attentions)

    core._update_causal_mask=omit_padding_mask
    try:
        yield
    finally:
        if prior is missing:
            delattr(core,"_update_causal_mask")
        else:
            core._update_causal_mask=prior


def generate_timed(model, tok, prompt, device, max_new_tokens, detailed=False,
                   synchronize_after=True,attention_mask=None,assume_unpadded=False):
    """Measure generation; assume_unpadded enables a temporary Qwen3 mask fast path."""
    import torch
    times=[]
    started=[]
    use_cuda_events=detailed and device.type=="cuda"
    hooks=()
    if detailed:
        def pre(module,args):
            if use_cuda_events:
                event=torch.cuda.Event(enable_timing=True)
                event.record()
                started.append(event)
            else:
                started.append(time.perf_counter())
        def post(module,args,output):
            end=time.perf_counter() if not use_cuda_events else torch.cuda.Event(enable_timing=True)
            if use_cuda_events:
                end.record()
                times.append((started.pop(),end))
            else:
                times.append(end-started.pop())
        hooks=(model.register_forward_pre_hook(pre),model.register_forward_hook(post))
    try:
        generation_mask=torch.ones_like(prompt) if attention_mask is None else attention_mask
        with qwen_unpadded_attention_context(model,assume_unpadded):
            output=model.generate(input_ids=prompt,attention_mask=generation_mask,
                      max_new_tokens=max_new_tokens,do_sample=False,num_beams=1,
                      temperature=None,top_p=None,top_k=None,use_cache=True,
                      pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    finally:
        for hook in hooks:
            hook.remove()
    if synchronize_after:
        sync(device)
    if not detailed:
        return output,None,None,None
    if use_cuda_events:
        times=[begin.elapsed_time(end)/1000.0 for begin,end in times]
    if not times:
        raise RuntimeError("no generation forward observed")
    return output,times[0],sum(times[1:]),len(times)


def generate_wall_timed(model,tok,prompt,device,max_new_tokens,attention_mask=None,
                        assume_unpadded=False):
    """Return end-to-end wall latency only after generation work is synchronized."""
    started=time.perf_counter()
    result=generate_timed(model,tok,prompt,device,max_new_tokens,detailed=True,
                          synchronize_after=True,attention_mask=attention_mask,
                          assume_unpadded=assume_unpadded)
    elapsed=time.perf_counter()-started
    return result[0],elapsed,*result[1:]


def runtime_probe(args,c,out):
    """Measure frozen Qwen CPU generation at fixed thread counts; never scores task answers."""
    import statistics
    import torch
    device=torch.device("cpu")
    host_before=host_memory()
    write_json(out/"host_memory_preload.json",host_before)
    model_load_started=time.perf_counter()
    model,tok,device=load_model(c,"cpu","frozen",allow_cpu_bf16_staging=True,
        artifact_dir=out,required_host_dtype="bfloat16",local_files_only=True)
    model_load_seconds=time.perf_counter()-model_load_started
    model.eval()
    source_sha=model_hash(model)
    write_json(out/"environment.json",environment(device))

    prompt_text="Explain the following statement clearly: "
    prompt_ids=tok.apply_chat_template([{"role":"user","content":prompt_text}],
        tokenize=True,add_generation_prompt=True,enable_thinking=False)
    while isinstance(prompt_ids,list) and len(prompt_ids)<args.prompt_target_tokens:
        prompt_text+="A river passes through a broad valley and supports plants and animals. "
        prompt_ids=tok.apply_chat_template([{"role":"user","content":prompt_text}],
            tokenize=True,add_generation_prompt=True,enable_thinking=False)
    if not isinstance(prompt_ids,list) or not prompt_ids or not all(type(value)is int for value in prompt_ids):
        raise ValueError("runtime probe tokenizer returned an invalid chat prompt")
    if len(prompt_ids)<32:
        raise ValueError("runtime probe prompt is unexpectedly short")
    prompt=torch.tensor([prompt_ids],dtype=torch.long,device=device)
    mask=torch.ones_like(prompt)
    started=resource_start(device)
    record={"schema":2,"state":"running","purpose":"local CPU timing only; no task outcome",
        "model_id":c["model"]["id"],"model_revision":c["model"]["revision"],
        "tokenizer_id":c["tokenizer"]["id"],"tokenizer_revision":c["tokenizer"]["revision"],
        "dtype":"bfloat16","device":"cpu","model_weight_sha256_before":source_sha,
        "model_load_seconds":model_load_seconds,"prompt_target_tokens":args.prompt_target_tokens,
        "prompt_tokens":len(prompt_ids),"max_new_tokens":args.max_new_tokens,
        "warmup_repeats":args.warmup_repeats,"measurement_repeats":args.measurement_repeats,
        "default_torch_num_threads":torch.get_num_threads(),
        "torch_num_interop_threads":torch.get_num_interop_threads(),
        "development_data_accessed":False,"answer_scoring_performed":False,
        "generation_settings":{"do_sample":False,"num_beams":1,"use_cache":True},
        "candidate_results":[]}
    write_json(out/"runtime_probe.json",record)
    try:
        with torch.inference_mode():
            for thread_count in args.thread_counts:
                check_deadline(args)
                torch.set_num_threads(thread_count)
                candidate={"torch_num_threads":thread_count,"state":"running",
                           "warmup_seconds":None,"samples":[]}
                record["candidate_results"].append(candidate)
                write_json(out/"runtime_probe.json",record)
                warmup_started=time.perf_counter()
                warmup=generate_timed(model,tok,prompt,device,args.max_new_tokens,
                    synchronize_after=True,attention_mask=mask,assume_unpadded=True)
                candidate["warmup_seconds"]=time.perf_counter()-warmup_started
                del warmup
                write_json(out/"runtime_probe.json",record)
                for repeat in range(args.measurement_repeats):
                    check_deadline(args)
                    sample_started=time.perf_counter()
                    output,prefill_seconds,decode_seconds,forward_calls=generate_timed(
                        model,tok,prompt,device,args.max_new_tokens,detailed=True,
                        synchronize_after=True,attention_mask=mask,assume_unpadded=True)
                    elapsed=time.perf_counter()-sample_started
                    generated=output[0,prompt.shape[1]:].detach().cpu().contiguous()
                    generated_tokens=int(generated.numel())
                    sequence_sha=hashlib.sha256(generated.numpy().tobytes()).hexdigest()
                    candidate["samples"].append({"repeat":repeat,"wall_seconds":elapsed,
                        "prefill_forward_seconds":prefill_seconds,
                        "decode_forward_seconds":decode_seconds,
                        "forward_calls":forward_calls,"generated_tokens":generated_tokens,
                        "tokens_per_second":(generated_tokens/elapsed if elapsed>0 else None),
                        "token_sequence_sha256":sequence_sha})
                    del output,generated
                    # Publish completed work before checking the deadline again.
                    write_json(out/"runtime_probe.json",record)
                    check_deadline(args)
                med_seconds=statistics.median(item["wall_seconds"] for item in candidate["samples"])
                candidate.update(state="complete",median_wall_seconds=med_seconds,
                    median_tokens_per_second=statistics.median(
                        item["tokens_per_second"] for item in candidate["samples"]),
                    all_sample_token_sequences_identical=len({item["token_sequence_sha256"]
                        for item in candidate["samples"]})==1)
                write_json(out/"runtime_probe.json",record)
    except BaseException as exc:
        record.update(state="failed",failure={"type":type(exc).__name__,"message":str(exc)})
        write_json(out/"runtime_probe.json",record)
        try:
            resource_end(device,started,out,
                model_load_memory=getattr(model,"_ic_swpl_model_load_memory",None))
        except BaseException as metrics_exc:
            record["resource_metrics_failure"]={"type":type(metrics_exc).__name__,
                                                 "message":str(metrics_exc)}
            write_json(out/"runtime_probe.json",record)
        raise
    record["model_weight_sha256_after"]=model_hash(model)
    record["model_weights_unchanged"]=(record["model_weight_sha256_before"]==
                                        record["model_weight_sha256_after"])
    all_hashes={sample["token_sequence_sha256"]
        for candidate in record["candidate_results"] for sample in candidate["samples"]}
    record["all_measured_token_sequences_identical_across_candidates"]=len(all_hashes)==1
    record["state"]="complete"
    write_json(out/"runtime_probe.json",record)
    resource_end(device,started,out,model_load_memory=getattr(model,"_ic_swpl_model_load_memory",None))
    if not record["model_weights_unchanged"]:
        raise RuntimeError("frozen model weights changed during CPU runtime probe")


def write_eval_record(stream, result):
    """Append one JSONL result and let the buffered file flush at close."""
    stream.write(json.dumps(result,ensure_ascii=False)+"\n")


def summarize_evaluation_counts(task_success_counts,draw_count):
    """Summarize per-example draw means from per-task sufficient statistics."""
    import numpy as np
    if (not isinstance(draw_count,int) or isinstance(draw_count,bool) or draw_count<1
            or not isinstance(task_success_counts,dict) or not task_success_counts):
        raise ValueError("empty evaluation or invalid draw count")
    example_count=0
    for task,counts in task_success_counts.items():
        if (not isinstance(task,str) or not task or not isinstance(counts,(tuple,list))
                or len(counts)!=2 or any(not isinstance(value,int) or isinstance(value,bool)
                                          for value in counts)
                or counts[0]<0 or counts[1]<1):
            raise ValueError("invalid per-task evaluation counts")
        example_count+=counts[1]
    if draw_count%example_count:
        raise ValueError("empty evaluation or invalid draw count")
    draws_per_example=draw_count//example_count
    if draws_per_example<1 or any(successes>examples*draws_per_example
                                   for successes,examples in task_success_counts.values()):
        raise ValueError("success count exceeds available evaluation draws")
    task_acc={task:successes/(examples*draws_per_example)
              for task,(successes,examples) in task_success_counts.items()}
    return {"macro_accuracy":float(np.mean(list(task_acc.values()))),
            "task_accuracy":task_acc,"examples":example_count,
            "draws":draw_count}


def update_nll_totals(enabled,nll,target_tokens,weighted_sum,token_count,missing_draws):
    """Keep optional answer-NLL accounting inert when its extra forward is disabled."""
    if not enabled:
        return weighted_sum,token_count,missing_draws
    if nll is None:
        return weighted_sum,token_count,missing_draws+1
    return weighted_sum+nll*target_tokens,token_count+target_tokens,missing_draws


def summarize_eval_request_times(seconds):
    """Summarize end-to-end request wall samples for later budget review."""
    import numpy as np
    values=np.asarray(seconds,dtype=np.float64)
    if (values.ndim!=1 or values.size==0 or not np.isfinite(values).all()
            or np.any(values<0)):
        raise ValueError("evaluation request timings must be a nonempty finite nonnegative vector")
    return {"count":int(values.size),"mean_seconds":float(values.mean()),
            "median_seconds":float(np.median(values)),
            "p95_seconds":float(np.quantile(values,.95)),
            "max_seconds":float(values.max()),
            "note":"host wall time from before per-example tokenization on draw 0 through request scoring; excludes JSONL write time"}


def compare_generation_outputs(cached, uncached):
    """Compare greedy sequences and raw per-step logits from two generate calls."""
    import torch
    if not torch.equal(cached.sequences,uncached.sequences):
        raise RuntimeError("cached/uncached greedy sequences differ")
    left,right=getattr(cached,"logits",None),getattr(uncached,"logits",None)
    if left is None or right is None or len(left)==0 or len(left)!=len(right):
        raise RuntimeError("cached/uncached generation logits are missing or have different lengths")
    absolute,rms_parts,margins=[],[],[]
    element_count=0
    for a,b in zip(left,right):
        if a.shape!=b.shape or a.ndim<2 or a.shape[-1]<2:
            raise RuntimeError("cached/uncached generation logit shapes differ or have invalid vocabulary")
        a,b=a.float(),b.float()
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise RuntimeError("cached/uncached generation logits are nonfinite")
        if not torch.equal(a.argmax(dim=-1),b.argmax(dim=-1)):
            raise RuntimeError("cached/uncached greedy token differs at a generation step")
        difference=(a-b).abs()
        absolute.append(difference.max())
        rms_parts.append(difference.square().sum())
        element_count+=difference.numel()
        margins.append((a.topk(2,dim=-1).values.diff(dim=-1).abs()).min())
        margins.append((b.topk(2,dim=-1).values.diff(dim=-1).abs()).min())
    return {"greedy_sequence_equal":True,"argmax_steps":len(left),
            "logit_max_abs_diff":torch.stack(absolute).max().item(),
            "logit_rms_diff":torch.sqrt(torch.stack(rms_parts).sum()/element_count).item(),
            "minimum_top1_margin":torch.stack(margins).min().item(),
            "note":"raw generation logits compared in float32; no backend-independent tolerance is assumed"}


def validate_generation_weight_trace(binding_delta, forward_weight_ids, effective_weight):
    """Require one bind and a single unchanged effective tensor over several forwards."""
    expected=id(effective_weight)
    if binding_delta!=1 or len(forward_weight_ids)<2 or any(value!=expected for value in forward_weight_ids):
        raise RuntimeError("generation did not use one fixed effective weight for every forward")
    return {"bind_count_delta":binding_delta,"forward_calls":len(forward_weight_ids),
            "unique_effective_weight_objects":len(set(forward_weight_ids)),
            "same_effective_weight_every_forward":True}


def partial_flops(cfg,arm,prompt_tokens,forward_calls):
    """Analytic dense multiply-add estimates only; excludes nonlinearities, other layers, loss, and sampling."""
    rows,cols=cfg["shape"]
    m=rows*cols
    target=2*m*(prompt_tokens+max(forward_calls-1,0))
    if arm in {"frozen","sft"}:
        controller=0
    elif arm=="lora":
        controller=2*m*cfg["lora_rank"]
    else:
        d=0 if arm in {"swpl_ind","det"} else cfg["copula_dim"]
        # The down projection has one output row per model hidden feature.
        controller=2*rows*16+2*m*(25*16+16*(10+d))
    return {"target_linear_flops_est":target,"controller_dense_flops_est":controller}


def evaluate_shards(args,c):
    """Evaluate independent shards while reusing one frozen base-model load."""
    import copy
    batch_started=time.perf_counter()
    indices=list(args.shard_indices or range(c.get("eval_shards",1)))
    if not indices or len(set(indices))!=len(indices):
        raise ValueError("shard indices must be nonempty and unique")
    for index in indices:
        validate_index(c.get("eval_shards",1),index)
    if args.arm=="sft" or len(indices)>c.get("eval_shards_per_process",1):
        raise ValueError("eval-shards exceeds the configured process batch size")
    batch_deadline=Deadline(c.get("max_job_seconds"))

    root=Path(args.out)
    child_runs=[]
    for index in indices:
        name=f"{args.arm}_{args.seed}" if c.get("eval_shards",1)==1 else f"{args.arm}_{args.seed}_shard{index:03d}"
        destination=root/name
        if destination.exists():
            raise FileExistsError(f"evaluation shard output already exists: {destination}")
        child_runs.append((index,destination))

    root.mkdir(parents=True,exist_ok=True)
    batch_dir=root/"_batches"
    batch_dir.mkdir(exist_ok=True)
    batch_id=f"{args.arm}_{args.seed}_{time.time_ns()}"
    batch_path=batch_dir/f"{batch_id}.json"
    batch={"schema":1,"batch_id":batch_id,"status":"running","arm":args.arm,
        "seed":args.seed,"split":args.split,"shard_indices":indices,
        "config_sha":digest(c),"git_commit":git_head(),"code_tree_sha":code_tree_sha(),
        "checkpoint":args.checkpoint,"dataset_validation_seconds":None,
        "checkpoint_validation_seconds":None,"model_load_seconds":None,
        "base_hash_seconds":None,"base_sha":None,"evaluation_base_sha":None,
        "evaluation_dtype":resolved_evaluation_dtype(c,args),
        "host_memory_before_model_load":host_memory(),"elapsed_seconds":None,
        "process_elapsed_seconds":None,
        "completed_shards":[],"failed_shard":None}
    write_json(batch_path,batch)
    process_elapsed=lambda:time.perf_counter()-args._process_started

    child_args=[]
    model=None
    target_mlp=None
    original_projection=None
    try:
        bundle=None
        checkpoint_validation_seconds=0.0
        if args.arm!="frozen":
            source="swpl_corr" if args.arm in {"swpl_corr_ind_eval","swpl_corr_mean_eval"} else args.arm
            validation_started=time.perf_counter()
            bundle=validate_checkpoint_bundle(c,args,source)
            checkpoint_validation_seconds=time.perf_counter()-validation_started
        data_validation_started=time.perf_counter()
        rows=checked_rows(args.data,args.split,c)
        dataset_validation_seconds=time.perf_counter()-data_validation_started
        model_load_started=time.perf_counter()
        evaluation_dtype=resolved_evaluation_dtype(c,args)
        source_dtype=c["sft_dtype"] if args.arm=="sft" else c["dtype"]
        allow_staging=(str(args.device).startswith("cpu") and source_dtype=="bfloat16"
                       and evaluation_dtype in {"float32","bfloat16"})
        model,tok,device=load_model(c,args.device,args.arm,allow_cpu_bf16_staging=allow_staging,
                                    artifact_dir=args.out,required_host_dtype=evaluation_dtype)
        sync(device)
        model_load_seconds=time.perf_counter()-model_load_started
        model_load_memory=getattr(model,"_ic_swpl_model_load_memory",None)
        base_hash_started=time.perf_counter()
        base_sha,evaluation_base_sha=prepare_evaluation_precision(model,source_dtype,evaluation_dtype)
        base_hash_seconds=time.perf_counter()-base_hash_started
        target_mlp=model.model.layers[c["layer"]].mlp
        original_projection=target_mlp.down_proj
        environment_record=environment(device)
        batch.update(dataset_validation_seconds=dataset_validation_seconds,
                     checkpoint_validation_seconds=checkpoint_validation_seconds,
                     model_load_seconds=model_load_seconds,base_hash_seconds=base_hash_seconds,
                     model_load_memory=model_load_memory,
                     preparation_seconds=time.perf_counter()-batch_started,
                     base_sha=base_sha,evaluation_base_sha=evaluation_base_sha,
                     environment=environment_record)
        write_json(batch_path,batch)

        shared=(model,tok,device,evaluation_base_sha,batch["host_memory_before_model_load"])
        for index,destination in child_runs:
            current=copy.copy(args)
            current.command="eval"
            current.shard_index=index
            current.shard_indices=None
            current.out=str(destination)
            current._shared_model=shared
            current._shared_base_sha=base_sha
            current._shared_evaluation_base_sha=evaluation_base_sha
            current._checkpoint_bundle=bundle
            current._shared_rows=rows
            current._eval_batch_id=batch_id
            current._deadline=batch_deadline
            out=initialize_run(current,c)
            child_args.append((current,out))
            try:
                check_deadline(current)
                evaluate(current,c,out)
                check_deadline(current)
            except BaseException as exc:
                write_json(out/"status.json",{"state":"failed","error":type(exc).__name__,
                                               "message":str(exc)})
                batch.update(status="failed",failed_shard=index,
                             error_type=type(exc).__name__,error=str(exc),
                             elapsed_seconds=time.perf_counter()-batch_started,
                             process_elapsed_seconds=process_elapsed())
                write_json(batch_path,batch)
                raise
            else:
                write_json(out/"status.json",{"state":"complete"})
                batch["completed_shards"].append(index)
                write_json(batch_path,batch)
            finally:
                target_mlp.down_proj=original_projection

        if model_hash(model)!=evaluation_base_sha:
            message="frozen evaluation base model changed during sharded evaluation"
            for _,out in child_args:
                write_json(out/"status.json",{"state":"failed","error":"BaseModelMutation",
                                               "message":message})
            batch.update(status="failed",error_type="BaseModelMutation",error=message,
                         elapsed_seconds=time.perf_counter()-batch_started,
                         process_elapsed_seconds=process_elapsed())
            write_json(batch_path,batch)
            raise RuntimeError(message)
        batch.update(status="complete",finished_at_ns=time.time_ns(),
                     elapsed_seconds=time.perf_counter()-batch_started,
                     process_elapsed_seconds=process_elapsed())
        write_json(batch_path,batch)
    except BaseException as exc:
        if batch.get("status")=="running":
            batch.update(status="failed",error_type=type(exc).__name__,error=str(exc),
                         elapsed_seconds=time.perf_counter()-batch_started,
                         process_elapsed_seconds=process_elapsed())
            write_json(batch_path,batch)
        raise
    finally:
        if target_mlp is not None:
            target_mlp.down_proj=original_projection


def evaluate(args,c,out):
    import torch
    from .distribution import stats
    evaluation_started=time.perf_counter()
    seed_all(args.seed)
    bundle=getattr(args,"_checkpoint_bundle",None)
    checkpoint_validation_seconds=0.0
    if args.arm!="frozen":
        if not args.checkpoint:
            raise ValueError("checkpoint required")
        if bundle is None:
            source="swpl_corr" if args.arm in {"swpl_corr_ind_eval","swpl_corr_mean_eval"} else args.arm
            validation_started=time.perf_counter()
            bundle=validate_checkpoint_bundle(c,args,source)
            checkpoint_validation_seconds=time.perf_counter()-validation_started
    rows_all=getattr(args,"_shared_rows",None)
    dataset_validation_started=time.perf_counter()
    if rows_all is None:
        rows_all=checked_rows(args.data,args.split,c)
    dataset_validation_seconds=time.perf_counter()-dataset_validation_started
    rows=select_shard(rows_all,c.get("eval_shards",1),args.shard_index)
    shared=getattr(args,"_shared_model",None)
    evaluation_dtype=resolved_evaluation_dtype(c,args)
    host_memory_before_model_load=host_memory()
    if shared is None:
        write_json(out/"host_memory_preload.json",host_memory_before_model_load)
    if shared is None:
        model_load_started=time.perf_counter()
        source_dtype=c["sft_dtype"] if args.arm=="sft" else c["dtype"]
        allow_staging=(str(args.device).startswith("cpu") and source_dtype=="bfloat16"
                       and evaluation_dtype in {"float32","bfloat16"})
        model,tok,device=load_model(c,args.device,args.arm,allow_cpu_bf16_staging=allow_staging,
                                    artifact_dir=out,required_host_dtype=evaluation_dtype)
        sync(device)
        model_load_seconds=time.perf_counter()-model_load_started
        model_load_memory=getattr(model,"_ic_swpl_model_load_memory",None)
        base_hash_started=time.perf_counter()
        base_sha,evaluation_base_sha=prepare_evaluation_precision(model,source_dtype,evaluation_dtype)
        base_hash_seconds=time.perf_counter()-base_hash_started
    else:
        model,tok,device,evaluation_base_sha,host_memory_before_model_load=shared
        model_load_seconds=0.0
        model_load_memory=getattr(model,"_ic_swpl_model_load_memory",None)
        base_sha=getattr(args,"_shared_base_sha",None)
        base_hash_seconds=0.0
    h=Harness(c,model,tok,device,args.arm)
    del model
    checkpoint_load_seconds=0.0
    checkpoint_load_memory=None
    if bundle is not None:
        checkpoint_load_started=time.perf_counter()
        if device.type=="cuda":
            sync(device)
            torch.cuda.reset_peak_memory_stats(device)
        load_checkpoint(h,c,args,base_sha,bundle)
        if device.type=="cuda":
            sync(device)
            checkpoint_load_memory={
                "peak_allocated_during_load_bytes":torch.cuda.max_memory_allocated(device),
                "peak_reserved_during_load_bytes":torch.cuda.max_memory_reserved(device),
                "allocated_after_load_bytes":torch.cuda.memory_allocated(device),
                "reserved_after_load_bytes":torch.cuda.memory_reserved(device)}
        checkpoint_load_seconds=time.perf_counter()-checkpoint_load_started
    artifact_sha=bundle["info"]["artifact_sha"] if bundle is not None else None
    model=h.model
    model.eval()
    if h.controller is not None:
        h.controller.eval()
    write_json(out/"environment.json",environment(device))
    write_json(out/"parameter_counts.json",h.counts())
    stochastic=args.arm in {"swpl_corr","swpl_ind","swpl_static","swpl_corr_ind_eval"}
    draws=c["draws"] if stochastic else 1
    start=resource_start(device)
    setup_seconds=time.perf_counter()-evaluation_started
    task_success_counts={}
    draw_count=0
    length_failures=0
    nll_weighted_sum=0.0
    nll_token_count=0
    nll_missing_draws=0
    request_times=[]
    generation_request_times=[]
    diagnostics={}
    with torch.inference_mode(),(out/"eval_items.jsonl").open("x",encoding="utf-8") as log:
        for row in rows:
            row_started=time.perf_counter()
            prompt,full,labels=ids_for(tok,row,device,True)
            score_answer=prepare_scorer(row["task"],row["reference"],row["labels"],
                                        bare=args.split=="test")
            example_successes=0
            target_token_count=full.shape[1]-prompt.shape[1]
            request_fits=prompt.shape[1]+c["max_new_tokens"]<=c["max_tokens"]
            prompt_attention_mask=torch.ones_like(prompt) if request_fits else None
            for draw in range(draws):
                request_started=row_started if draw==0 else time.perf_counter()
                check_deadline(args)
                fail_length=not request_fits
                if fail_length:
                    answer=""
                    controller_s=generate_s=prefill_s=decode_s=nll=None
                    calls=target_tokens=0
                else:
                    sync(device)
                    t=time.perf_counter()
                    eff=h.effective(prompt,rng_for(device,args.seed,args.arm,row["id"],draw,"eval"))
                    sync(device)
                    controller_s=time.perf_counter()-t
                    if h.wrapper is not None and row["task"] not in diagnostics:
                        diagnostics[row["task"]]=stats(h.wrapper.base.weight,eff,h.cap)
                        if h.arm!="lora":
                            diagnostics[row["task"]]["rounding_audit"]=h.precision_audit(prompt)
                    t=time.perf_counter()
                    before=h.wrapper.bind_count if h.wrapper is not None else 0
                    with h.bind(eff):
                        generated,generate_s,prefill_s,decode_s,calls=generate_wall_timed(
                            model,tok,prompt,device,c["max_new_tokens"],
                            attention_mask=prompt_attention_mask,assume_unpadded=True)
                        answer=tok.decode(generated[0,prompt.shape[1]:],skip_special_tokens=True)
                        # Cached answer tokens are used only for post-generation NLL; the controller sees prompt alone.
                        if c.get("compute_nll",False) and full.shape[1]<=c["max_tokens"]:
                            nll=float(model(input_ids=full,labels=labels,use_cache=False).loss.item())
                            if not __import__("math").isfinite(nll):
                                raise RuntimeError("nonfinite evaluation loss")
                            target_tokens=target_token_count
                        else:
                            nll=None
                            target_tokens=0
                    if h.wrapper is not None and h.wrapper.bind_count-before!=1:
                        raise RuntimeError("weight binding count != 1")
                success=bool(not fail_length and score_answer(answer))
                request_seconds=time.perf_counter()-request_started
                request_times.append(request_seconds)
                result={"id":row["id"],"task":row["task"],"draw":draw,"answer":answer,
                        "success":success,
                        "length_failure":bool(fail_length),"controller_seconds":controller_s,"generation_seconds":generate_s,
                        "prompt_tokens":int(prompt.shape[1]),"request_fits":bool(request_fits),
                        "evaluation_request_seconds":request_seconds,
                        "prefill_forward_seconds":prefill_s,"decode_forward_seconds":decode_s,"generation_forward_calls":calls,
                        "answer_token_nll":nll,"answer_tokens":target_tokens,
                        "partial_flops":partial_flops(c,args.arm,prompt.shape[1],calls) if not fail_length else None}
                example_successes+=int(result["success"])
                draw_count+=1
                length_failures+=int(result["length_failure"])
                if not result["length_failure"]:
                    generation_request_times.append(request_seconds)
                nll_weighted_sum,nll_token_count,nll_missing_draws=update_nll_totals(
                    c.get("compute_nll",False),nll,target_tokens,nll_weighted_sum,
                    nll_token_count,nll_missing_draws)
                write_eval_record(log,result)
            counts=task_success_counts.setdefault(row["task"],[0,0])
            counts[0]+=example_successes
            counts[1]+=1
    evaluation_loop_seconds=time.perf_counter()-start
    check_deadline(args)
    summary=summarize_evaluation_counts(task_success_counts,draw_count)
    summary["base_sha"]=base_sha
    summary["evaluation_dtype"]=evaluation_dtype
    summary["evaluation_base_sha"]=evaluation_base_sha
    summary["host_memory_before_model_load"]=host_memory_before_model_load
    summary["checkpoint_artifact_sha"]=artifact_sha
    summary["shard_index"]=args.shard_index
    summary["eval_shards"]=c.get("eval_shards",1)
    summary["length_failures"]=length_failures
    if args.split=="test":
        summary["endpoint"]=CONFIRMATION_ENDPOINT
    summary["weight_diagnostic_first_example_per_task"]=diagnostics
    summary["token_weighted_nll"]=nll_weighted_sum/nll_token_count if nll_token_count else None
    summary["nll_missing_draws"]=nll_missing_draws
    summary["nll_enabled"]=c.get("compute_nll",False)
    summary["eval_items_sha256"]=file_sha(out/"eval_items.jsonl")
    summary["evaluation_setup_seconds"]=setup_seconds
    summary["evaluation_setup_components"]={
        "checkpoint_validation_seconds":checkpoint_validation_seconds,
        "dataset_validation_seconds":dataset_validation_seconds,
        "model_load_seconds":model_load_seconds,
        "base_hash_seconds":base_hash_seconds,
        "checkpoint_load_seconds":checkpoint_load_seconds}
    summary["evaluation_request_timing"]=summarize_eval_request_times(request_times)
    if not generation_request_times:
        raise RuntimeError("evaluation produced no length-eligible generation requests")
    summary["generation_request_count"]=len(generation_request_times)
    summary["generation_request_timing"]=summarize_eval_request_times(generation_request_times)
    summary["evaluation_loop_seconds"]=evaluation_loop_seconds
    summary["evaluation_loop_mean_seconds_per_request"]=evaluation_loop_seconds/draw_count
    summary["evaluation_loop_mean_seconds_per_generation_request"]=(
        evaluation_loop_seconds/len(generation_request_times))
    summary["evaluation_total_seconds"]=time.perf_counter()-evaluation_started
    summary["timing_note"]="evaluation_request_timing includes all requests, including length failures that skip generation. generation_request_timing includes only requests that actually generated; use it with evaluation_loop_mean_seconds_per_generation_request for conservative timing review. Request timers are synchronized host wall time through scoring and include per-example tokenization/scorer preparation on draw 0, but exclude JSONL writes. evaluation_loop_seconds includes the full loop and JSONL close. Prefill/decode event breakdown is omitted in normal evaluation to avoid instrumentation overhead. Partial FLOPs exclude most model operations."
    write_json(out/"summary.json",summary)
    resource_end(device,start,out,model_load_memory=model_load_memory,
                 checkpoint_load_memory=checkpoint_load_memory)


def smoke(args,c,out):
    """Future real-model smoke only; never invoked by unit tests."""
    import torch
    from types import SimpleNamespace
    from .distribution import stats
    from .precision import rounded_marginal_difference, stratified_coordinate_indices
    seed_all(args.seed)
    model,tok,device=load_model(c,args.device,"swpl_corr",artifact_dir=out)
    model_load_memory=getattr(model,"_ic_swpl_model_load_memory",None)
    row={"prompt":"Answer only the number: 2+2?","reference":"4"}
    prompt,full,labels=ids_for(tok,row,device,True)
    h=Harness(c,model,tok,device,"swpl_corr")
    base_sha=model_hash(model)
    start=resource_start(device)
    with torch.no_grad():
        alternate_prompt=ids_for(tok,{"prompt":"Answer only the number: 7*6?"},device)
        condition=prompt_condition(model,prompt)
        alternate_condition=prompt_condition(model,alternate_prompt)
        condition_delta=(condition-alternate_condition).abs().max().item()
        indices=stratified_coordinate_indices(h.wrapper.base.weight.shape,128,device=device)
        knots=h.controller.marginal_knots(h.wrapper.base.weight,condition,h.cap,indices)
        alternate_knots=h.controller.marginal_knots(
            h.wrapper.base.weight,alternate_condition,h.cap,indices)
        marginal_delta=(knots-alternate_knots).abs().max().item()
        rounded_marginal=rounded_marginal_difference(
            h.wrapper.base.weight.flatten()[indices],knots,alternate_knots,h.cap)
        if (not math.isfinite(condition_delta) or condition_delta<=0
                or not math.isfinite(marginal_delta) or marginal_delta<=0
                or rounded_marginal["changed_fraction"]<=0
                or rounded_marginal["max_abs_effective_weight_difference"]<=0):
            raise RuntimeError("different prompts did not produce different finite rounded controller marginals")
        ref=model(input_ids=prompt,use_cache=False).logits
        zero=h.effective(prompt,rng_for(device,args.seed,"zero"),cap=0)
        with h.bind(zero):
            zero_logits=model(input_ids=prompt,use_cache=False).logits
        if not torch.equal(zero_logits,ref):
            raise RuntimeError("zero perturbation differs from reference")
        eff=h.effective(prompt,rng_for(device,args.seed,"smoke"))
        stat=stats(h.wrapper.base.weight,eff,h.cap)
        if stat["delta_max"]>h.cap or stat["changed_fraction"]==0:
            raise RuntimeError("cap violation or all changes rounded away")
        # This is one unpadded prompt. Do not infer padding from an EOS ID.
        prompt_attention_mask=torch.ones_like(prompt)
        weight_ids=[]
        hook=h.wrapper.register_forward_pre_hook(
            lambda module,_:weight_ids.append(id(module._effective) if module._effective is not None else None))
        before=h.wrapper.bind_count
        try:
            with h.bind(eff):
                a=model.generate(input_ids=prompt,attention_mask=prompt_attention_mask,
                                 max_new_tokens=3,min_new_tokens=2,do_sample=False,use_cache=True,
                                 temperature=None,top_p=None,top_k=None,
                                 output_logits=True,return_dict_in_generate=True)
        finally:
            hook.remove()
        cached_weight_trace=validate_generation_weight_trace(h.wrapper.bind_count-before,weight_ids,eff)
        cached_snapshot=SimpleNamespace(
            sequences=a.sequences.detach().cpu(),
            logits=tuple(x.detach().float().cpu() for x in a.logits))
        del a
        weight_ids=[]
        hook=h.wrapper.register_forward_pre_hook(
            lambda module,_:weight_ids.append(id(module._effective) if module._effective is not None else None))
        before=h.wrapper.bind_count
        try:
            with h.bind(eff):
                b=model.generate(input_ids=prompt,attention_mask=prompt_attention_mask,
                                 max_new_tokens=3,min_new_tokens=2,do_sample=False,use_cache=False,
                                 temperature=None,top_p=None,top_k=None,
                                 output_logits=True,return_dict_in_generate=True)
        finally:
            hook.remove()
        uncached_weight_trace=validate_generation_weight_trace(h.wrapper.bind_count-before,weight_ids,eff)
        uncached_snapshot=SimpleNamespace(
            sequences=b.sequences.detach().cpu(),
            logits=tuple(x.detach().float().cpu() for x in b.logits))
        del b
        cache_audit=compare_generation_outputs(cached_snapshot,uncached_snapshot)
        generation_weight_fixed=True
    eff=h.effective(prompt,rng_for(device,args.seed,"grad"))
    with h.bind(eff):
        loss=model(input_ids=full,labels=labels,use_cache=False).loss
        loss.backward()
    grads=[p.grad for p in h.parameters()]
    if not all(g is not None and torch.isfinite(g).all() for g in grads) or not any(g.abs().sum()>0 for g in grads):
        raise RuntimeError("controller gradient invalid")
    if any(p.grad is not None for p in model.parameters()) or model_hash(model)!=base_sha:
        raise RuntimeError("base gradient or mutation")
    write_json(out/"environment.json",environment(device))
    precision=h.precision_audit(prompt)
    check_deadline(args)
    write_json(out/"summary.json",{"zero_exact":True,"cache_greedy_equal":True,"cache_logits":cache_audit,
               "input_conditioning_changes":True,
               "input_condition_max_abs_diff":condition_delta,
               "marginal_knots_max_abs_diff":marginal_delta,
               "rounded_marginal_difference":rounded_marginal,
               "generation_weight_fixed":generation_weight_fixed,
               "generation_weight_trace":{"cached":cached_weight_trace,"uncached":uncached_weight_trace},
               "controller_gradient_finite":True,
               "base_frozen":True,"base_sha":base_sha,"stats":stat,"rounding_audit":precision,
               "note":"smoke checks only; no optimizer or task evaluation"})
    resource_end(device,start,out,model_load_memory=model_load_memory)


def check_confirmation_scores(c, expected_rows, observed):
    """Reject stale scores even when both the raw log and its checksum were copied."""
    scorers = {(r["task"], r["id"]): prepare_scorer(r["task"], r["reference"], r["labels"], bare=True)
               for r in expected_rows}
    for row in observed:
        tokens, text = row.get("prompt_tokens"), row.get("answer")
        if type(tokens) is not int or tokens <= 0 or not isinstance(text, str):
            raise ValueError("invalid confirmation score inputs")
        fits = tokens + c["max_new_tokens"] <= c["max_tokens"]
        scorer = scorers.get((row["task"], row["id"]))
        if (scorer is None or row.get("request_fits") is not fits or row.get("length_failure") is not (not fits)
                or (not fits and text) or row.get("success") is not (fits and scorer(text))):
            raise ValueError("confirmation score or length does not replay")


def analyze(args,c,out):
    from .analysis import paired_bootstrap,decision,summarize,repeat_deterministic_rows
    from .planning import STOCHASTIC, PRIMARY
    expected_rows=checked_rows(args.data,args.split,c)
    data_manifest=read_json(Path(args.data)/"manifest.json")
    count=c.get("eval_shards",1)
    groups,partitions,provenance,missing_shards={},{},{},{}
    reference_base=None
    reference_evaluation_base=None
    reference_evaluation_dtype=None
    reference_eval_commit=None
    reference_eval_code_sha=None
    analysis_commit, analysis_code_sha = git_head(), code_tree_sha()
    all_evaluation_base=None
    all_evaluation_dtype=None
    reference_backend=None
    for path in sorted(Path(args.input).glob("*/run.json")):
        folder=path.parent
        info=read_json(path)
        if info["command"]!="eval" or info["split"]!=args.split:
            continue
        if read_json(folder/"status.json")["state"]!="complete":
            continue
        if info["config_sha"]!=digest(c):
            raise ValueError("mixed evaluation configuration")
        eval_commit=info.get("git_commit")
        eval_code_sha=info.get("code_tree_sha")
        if (not isinstance(eval_commit,str) or not re.fullmatch(r"[0-9a-f]{40}",eval_commit)
                or not isinstance(eval_code_sha,str) or not re.fullmatch(r"[0-9a-f]{64}",eval_code_sha)):
            raise ValueError("evaluation run source provenance is malformed")
        if reference_eval_commit is None:
            reference_eval_commit,reference_eval_code_sha=eval_commit,eval_code_sha
        elif eval_commit!=reference_eval_commit or eval_code_sha!=reference_eval_code_sha:
            raise ValueError("evaluation arms were produced by mixed code revisions")
        if args.split=="test" and info["confirmation_sha"]!=args.confirm_plan_sha:
            raise ValueError("different confirmation plan")
        if info["arm"] not in c["arms"] or info["seed"] not in c["seeds"] or info["eval_shards"]!=count:
            raise ValueError("run outside declared plan")
        m=read_json(folder/"data_manifest.json")
        if m["source"]!=data_manifest["source"] or m["files"][args.split]!=data_manifest["files"][args.split]:
            raise ValueError("mixed or incorrect data split")
        arm,seed,index=info["arm"],info["seed"],info["shard_index"]
        summary=read_json(folder/"summary.json")
        expected_evaluation_dtype=c["sft_dtype"] if arm=="sft" else c["dtype"]
        run_evaluation_dtype=info.get("evaluation_dtype",expected_evaluation_dtype)
        summary_evaluation_dtype=summary.get("evaluation_dtype",expected_evaluation_dtype)
        if (summary_evaluation_dtype!=run_evaluation_dtype
                or summary_evaluation_dtype not in {"float32","bfloat16"}
                or (args.split=="test" and summary_evaluation_dtype!=expected_evaluation_dtype)):
            raise ValueError("run/summary evaluation precision mismatch or unapproved test precision")
        current_evaluation_base=summary.get("evaluation_base_sha")
        if current_evaluation_base is None and summary_evaluation_dtype==expected_evaluation_dtype:
            # Historical runs predate the separate field and evaluated the configured dtype directly.
            current_evaluation_base=summary.get("base_sha")
        if not re.fullmatch(r"[0-9a-f]{64}",current_evaluation_base or ""):
            raise ValueError("run lacks an evaluation base fingerprint")
        if arm!="sft":
            if (all_evaluation_base is not None and current_evaluation_base!=all_evaluation_base):
                raise ValueError("runs use different evaluation base weights")
            if (all_evaluation_dtype is not None
                    and summary_evaluation_dtype!=all_evaluation_dtype):
                raise ValueError("runs use different evaluation precision")
            all_evaluation_base=current_evaluation_base
            all_evaluation_dtype=summary_evaluation_dtype
        if summary["shard_index"]!=index or summary["eval_shards"]!=count:
            raise ValueError("shard metadata mismatch")
        if file_sha(folder/"eval_items.jsonl")!=summary["eval_items_sha256"]:
            raise ValueError("evaluation file checksum mismatch")
        if arm in PRIMARY:
            base_sha=summary["base_sha"]
            if reference_base is not None and base_sha!=reference_base:
                raise ValueError("primary arms have different frozen base weights")
            reference_base=base_sha
            evaluation_base_sha=current_evaluation_base
            if (reference_evaluation_base is not None
                    and evaluation_base_sha!=reference_evaluation_base):
                raise ValueError("primary arms use different evaluation base weights")
            if (reference_evaluation_dtype is not None
                    and summary_evaluation_dtype!=reference_evaluation_dtype):
                raise ValueError("primary arms use different evaluation precision")
            reference_evaluation_base=evaluation_base_sha
            reference_evaluation_dtype=summary_evaluation_dtype
            environment_info=read_json(folder/"environment.json")
            backend={k:environment_info.get(k) for k in ("torch","cuda","device","gpu","packages")}
            if args.split=="test" and reference_backend is not None and backend!=reference_backend:
                raise ValueError("primary confirmation runs have mixed backends")
            reference_backend=backend
        key=(arm,seed)
        art=summary["checkpoint_artifact_sha"]
        if arm!="frozen" and not re.fullmatch(r"[0-9a-f]{64}",art or ""):
            raise ValueError("missing checkpoint digest")
        if key in provenance and provenance[key]!=art:
            raise ValueError("shards use different checkpoints")
        provenance[key]=art
        group=partitions.setdefault(key,{})
        if index in group:
            raise ValueError("duplicate arm/seed/shard")
        draws=c["draws"] if arm in STOCHASTIC else 1
        raw_items=read_jsonl(folder/"eval_items.jsonl")
        group[index]=validate_shard(expected_rows,raw_items,count,index,draws)
        if args.split=="test":
            if (summary.get("endpoint")!=CONFIRMATION_ENDPOINT or eval_commit!=analysis_commit
                    or eval_code_sha!=analysis_code_sha or info.get("confirmation_approval")!=args._confirmation_approval):
                raise ValueError("confirmation endpoint, approval or release mismatch")
            check_confirmation_scores(c,select_shard(expected_rows,count,index),raw_items)
    for arm in c["arms"]:
        for seed in c["seeds"]:
            key=(arm,seed)
            draws=c["draws"] if arm in STOCHASTIC else 1
            rows,missing=assemble_shards(expected_rows,partitions.get(key,{}),count,draws)
            if missing:
                missing_shards[f"{arm}:{seed}"]=missing
            else:
                groups.setdefault(arm,{})[seed]=rows
    for seed in c["seeds"]:
        parent=provenance.get(("swpl_corr",seed))
        for intervention in ("swpl_corr_ind_eval","swpl_corr_mean_eval"):
            art=provenance.get((intervention,seed))
            if art is not None and parent is not None and art!=parent:
                raise ValueError("intervention does not use the same correlated checkpoint")
    comparisons={}
    for target,baseline,confidence in [("swpl_corr","frozen",.95),
                 ("swpl_corr","swpl_corr_ind_eval",.975),("swpl_corr","swpl_corr_mean_eval",.975)]:
        if target not in groups or baseline not in groups:
            comparisons[baseline]={"decision":"UNCERTAIN","reason":"missing arm or shards"}
            continue
        if set(groups[target])!=set(c["seeds"]) or set(groups[baseline])!=set(c["seeds"]):
            comparisons[baseline]={"decision":"UNCERTAIN","reason":"missing seeds or shards"}
            continue
        paired_baseline=groups[baseline]
        paired_draw_policy="identical_draw_indices"
        if target in STOCHASTIC and baseline not in STOCHASTIC:
            paired_baseline={seed:repeat_deterministic_rows(
                groups[baseline][seed],groups[target][seed]) for seed in c["seeds"]}
            paired_draw_policy="deterministic outcome repeated across target draw indices; no new baseline observations"
        report=paired_bootstrap(groups[target],paired_baseline,
            repeats=c["bootstrap_reps"],confidence=confidence)
        report["paired_draw_policy"]=paired_draw_policy
        report["comparison_family"] = ("primary_H-F1_95pct" if baseline=="frozen"
                                       else "secondary_H-F2_H-F3_Bonferroni_FWER_95pct")
        report["decision_confidence"] = confidence
        statistical_decision=decision(
            report,c["threshold"],c["minimum_decision_seeds"]
        ) if args.split=="test" else "DEVELOPMENT_ONLY"
        report["statistical_decision"]=statistical_decision
        report["decision"]=statistical_decision
        if (args.split=="test" and statistical_decision=="UNCERTAIN"
                and report["seeds"]<c["minimum_decision_seeds"]):
            report["decision_reason"]="insufficient prespecified seeds for decision"
        if baseline=="swpl_corr_mean_eval":
            report["estimand"]="sampled effective weight versus rounded pre-cast mean weight"
            report["stochasticity_attribution"]="UNCERTAIN" if c["dtype"]=="bfloat16" else "requires numerical and experimental review"
            report["note"]="rounded marginal expectation need not equal rounded pre-cast mean; do not infer pure variance benefit from this comparison alone"
            if args.split=="test" and c["dtype"]=="bfloat16":
                # Preserve the CI-based contrast while preventing it from being
                # mistaken for evidence specific to stochasticity under a
                # known BF16 rounding mismatch.
                report["decision"]="UNCERTAIN"
                report["attribution_limit"]="BF16 rounding confound prevents stochasticity-specific attribution"
        comparisons[baseline]=report
    exploratory={}
    if "swpl_corr" in groups:
        for arm in ("det","lora","swpl_ind","swpl_static","sft"):
            if arm in groups and set(groups[arm])==set(groups["swpl_corr"])==set(c["seeds"]):
                exploratory[arm]=paired_bootstrap(groups["swpl_corr"],groups[arm],repeats=c["bootstrap_reps"])
                exploratory[arm]["decision"]="EXPLORATORY_ONLY"
    write_json(out/"summary.json",{"provenance":{"evaluation_git_commit":reference_eval_commit,
              "evaluation_code_tree_sha":reference_eval_code_sha,
              "analysis_git_commit":analysis_commit,"analysis_code_tree_sha":analysis_code_sha,
              "config_sha":digest(c),"data_manifest_sha":digest(data_manifest),
              "split":args.split,
              "endpoint":CONFIRMATION_ENDPOINT if args.split=="test" else "historical_development"},
              "prespecified":comparisons,"exploratory":exploratory,
              "missing_shards":missing_shards,
              "arms":{arm:{str(s):summarize(rows) for s,rows in seeds.items()} for arm,seeds in groups.items()}})


def install_training_sigterm_handler(message="SIGTERM received; finalizing the approved job and preserving completed checkpoints"):
    """Turn SIGTERM into a caught interruption so approved jobs finalize; train keeps its last checkpoint."""
    def stop_at_checkpoint_boundary(signum,frame):
        # Ignore repeated termination requests while the outer handler records
        # failure. Incomplete in-memory work is absent from disk; the last
        # completed optimizer-update generation remains eligible for resume.
        signal.signal(signum,signal.SIG_IGN)
        raise KeyboardInterrupt(message)
    return signal.signal(signal.SIGTERM,stop_at_checkpoint_boundary)


def main():
    from .approval_budget import JOB_COMMANDS, JOB_SEQUENCES
    process_started=time.perf_counter()
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    for command in ("data","plan","smoke","profile","train","eval","eval-shards","analyze","runtime-probe"):
        a=sub.add_parser(command)
        a.add_argument("--config",required=True)
        a.add_argument("--execute",action="store_true")
        a.add_argument("--plan")
        a.add_argument("--confirm-plan-sha")
        a.add_argument("--confirmation-approval",help="timestamped researcher attestation for this exact confirmation plan")
        if command in {"data","plan","train","eval","eval-shards","analyze","profile"}:
            a.add_argument("--data",required=True)
        if command in {"data","eval","eval-shards","analyze"}:
            a.add_argument("--split",choices=["dev","test"],default="dev")
        if command!="data":
            a.add_argument("--out",required=True)
        if command in {"train","eval","eval-shards","smoke","profile","runtime-probe"}:
            a.add_argument("--device",default="cuda")
            a.add_argument("--seed",type=int,required=True)
        if command in {"smoke","profile","train","eval","runtime-probe"}:
            required=command!="eval"
            a.add_argument("--approval-reference",required=required)
            a.add_argument("--approved-total-runtime-seconds",type=int,required=required)
            a.add_argument("--approved-command-budget-seconds",type=int,required=required)
            a.add_argument("--approval-ledger",required=required)
            a.add_argument("--approval-scope-started-unix-seconds",type=int,required=required)
            a.add_argument("--approval-scope-kind",choices=tuple(JOB_SEQUENCES),default="development")
            a.add_argument("--approval-job",choices=tuple(JOB_COMMANDS),required=command!="eval")
        if command in {"train","eval","eval-shards"}:
            a.add_argument("--arm",choices=sorted(TRAIN_ARMS if command=="train" else EVAL_ARMS),required=True)
        if command=="eval":
            a.add_argument("--checkpoint")
            a.add_argument("--shard-index",type=int,default=0)
        if command=="eval-shards":
            a.add_argument("--checkpoint")
            a.add_argument("--shard-indices",type=int,nargs="+")
        if command in {"eval","eval-shards"}:
            a.add_argument("--evaluation-dtype",choices=("float32","bfloat16"),
                           help="CPU-only development evaluation precision; FP32 is a sensitivity cast, BF16 preserves the base dtype")
            a.add_argument("--max-job-seconds",type=int,
                           help="reviewed per-process cooperative limit for development evaluation")
        if command=="train":
            a.add_argument("--resume-from")
            a.add_argument("--profile-results",required=True,
                           help="completed pre-training profile_results.json")
            a.add_argument("--optimization-decision",required=True,
                           help="committed review decision bound to profile results")
        if command=="profile":
            a.add_argument("--max-seconds",type=float,default=900)
            a.add_argument("--f1-run",required=True,
                           help="completed F1 smoke run directory on this code and GPU runtime")
        if command=="analyze":
            a.add_argument("--input",required=True)
        if command=="runtime-probe":
            from .approval_budget import CPU_RUNTIME_PROBE_DEADLINE_SECONDS
            a.add_argument("--max-job-seconds",type=int,default=CPU_RUNTIME_PROBE_DEADLINE_SECONDS)
            a.add_argument("--thread-counts",type=int,nargs="+",default=[1,4,8,16],
                           help="fixed local CPU intra-op thread candidates")
            a.add_argument("--prompt-target-tokens",type=int,default=128)
            a.add_argument("--max-new-tokens",type=int,default=32)
            a.add_argument("--warmup-repeats",type=int,default=1)
            a.add_argument("--measurement-repeats",type=int,default=2)
    args=p.parse_args()
    args._process_started=process_started
    c=read_config(args.config)
    if args.execute:
        require_clean_checkout()
    if args.command in {"eval","eval-shards"}:
        resolved_evaluation_dtype(c,args)
        if args.command=="eval":
            resolved_evaluation_job_seconds(c,args)
    if args.command=="plan":
        if not args.execute or c["stage"]!="confirm":
            raise SystemExit("plan requires --execute and confirm config; no test read")
        payload=plan_payload(c,args.data)
        with Path(args.out).open("x",encoding="utf-8") as f:
            json.dump(payload,f,indent=2,sort_keys=True)
        print("Confirmation plan SHA-256:",digest(payload))
        return
    if args.command=="smoke" and c["stage"]!="smoke":
        raise ValueError("smoke configuration required")
    if args.command=="profile" and (c["stage"] not in {"smoke","dev"} or "swpl_corr" not in c["arms"]):
        raise ValueError("profile requires a smoke/development config containing the main swpl_corr arm")
    if args.command=="data" and args.split=="dev" and c["stage"]=="confirm":
        raise ValueError("prepare train/dev before confirmation plan")
    guard(c,args)
    if args.command=="data":
        prepare(c,args.data,args.split)
        return
    if args.command=="eval-shards":
        evaluate_shards(args,c)
        return
    protected_dev_eval=args.command=="eval" and args.split=="dev"
    protected_cpu_probe=args.command=="runtime-probe"
    if args.command in {"smoke","profile","train"} or protected_dev_eval or protected_cpu_probe:
        from .approval_budget import SHUTDOWN_RESERVE_SECONDS
        if protected_dev_eval:
            from .approval_budget import initialize_scope
            initialize_scope(args.approval_ledger,approval_reference=args.approval_reference,
                total_seconds=args.approved_total_runtime_seconds,
                command_budget_seconds=args.approved_command_budget_seconds,
                scope_kind=args.approval_scope_kind,
                started_unix_seconds=args.approval_scope_started_unix_seconds,
                local_eval_job_seconds=resolved_evaluation_job_seconds(c,args))
        elif protected_cpu_probe:
            from .approval_budget import initialize_scope
            initialize_scope(args.approval_ledger,approval_reference=args.approval_reference,
                total_seconds=args.approved_total_runtime_seconds,
                command_budget_seconds=args.approved_command_budget_seconds,
                scope_kind=args.approval_scope_kind,
                started_unix_seconds=args.approval_scope_started_unix_seconds)
        args._scope_deadline_unix_seconds=(args.approval_scope_started_unix_seconds
            +args.approved_total_runtime_seconds-SHUTDOWN_RESERVE_SECONDS)
        remaining_scope=args._scope_deadline_unix_seconds-time.time()
        job_limit=(positive(args.max_seconds,"max_seconds") if args.command=="profile"
                   else (args.max_job_seconds if protected_cpu_probe
                         else resolved_evaluation_job_seconds(c,args)))
        args._deadline=Deadline(min(job_limit,remaining_scope))
    elif args.command=="eval":
        args._deadline=Deadline(resolved_evaluation_job_seconds(c,args))
    else:
        args._deadline=None
    budget_entry_id=None
    budget_path=None
    budget_started=time.perf_counter()
    if args.command in {"smoke","profile","train"} or protected_dev_eval or protected_cpu_probe:
        import math
        from .approval_budget import CPU_RUNTIME_PROBE_JOB, JOB_RESERVATIONS, reserve
        budget_path=Path(args.approval_ledger)
        budget_entry_id=reserve(budget_path,approval_reference=args.approval_reference,
            total_seconds=args.approved_total_runtime_seconds,
            command_budget_seconds=args.approved_command_budget_seconds,
            reservation_seconds=math.ceil(args.max_seconds if args.command=="profile" else
                (resolved_evaluation_job_seconds(c,args) if args.command=="eval"
                 else (JOB_RESERVATIONS[CPU_RUNTIME_PROBE_JOB] if protected_cpu_probe else
                       c["max_job_seconds"]))),
            scope_started_unix_seconds=args.approval_scope_started_unix_seconds,
            scope_kind=args.approval_scope_kind,
            command=args.command,approval_job=args.approval_job,run_path=args.out)
        args._approval_ledger_entry_id=budget_entry_id
    try:
        out=initialize_run(args,c)
    except BaseException:
        if budget_entry_id is not None:
            from .approval_budget import finish
            finish(budget_path,entry_id=budget_entry_id,
                   elapsed_seconds=time.perf_counter()-budget_started,succeeded=False)
        raise
    previous_sigterm=None
    if args.command in {"smoke","profile","train"} or protected_dev_eval or protected_cpu_probe:
        previous_sigterm=install_training_sigterm_handler(
            "SIGTERM received; finalizing the approved local timing probe" if protected_cpu_probe
            else "SIGTERM received; finalizing the approved job and preserving completed checkpoints")
    succeeded=False
    try:
        check_deadline(args)
        {"smoke":smoke,"profile":profile_training,"train":train,"eval":evaluate,
         "analyze":analyze,"runtime-probe":runtime_probe}[args.command](args,c,out)
        check_deadline(args)
    except BaseException as exc:
        write_json(out/"status.json",{"state":"failed","error":type(exc).__name__,"message":str(exc)})
        raise
    else:
        write_json(out/"status.json",{"state":"complete",
                                       "process_elapsed_seconds":time.perf_counter()-process_started})
        succeeded=True
    finally:
        if previous_sigterm is not None:
            signal.signal(signal.SIGTERM,previous_sigterm)
        try:
            if budget_entry_id is not None:
                from .approval_budget import finish
                finish(budget_path,entry_id=budget_entry_id,
                       elapsed_seconds=time.perf_counter()-budget_started,succeeded=succeeded)
        finally:
            if args.command=="train":
                audit_record=persist_training_checkpoint_audit(args.out)
                if audit_record["state"]!="passed":
                    print("TRAINING CHECKPOINT AUDIT FAILED; keep the runtime and artifacts for investigation.")
                    if succeeded:
                        raise RuntimeError("training completed but its checkpoint shutdown audit failed: "+
                                           audit_record.get("message","unknown audit error"))
                else:
                    print("Training checkpoint shutdown audit: PASS")


if __name__=="__main__":
    main()
