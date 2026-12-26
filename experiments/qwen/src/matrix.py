"""Print future run commands only. This script never launches experiments."""
import argparse
import json
import shlex
import sys
from pathlib import Path
from .run import (read_config, read_json, TRAIN_ARMS, git_head,
                  normal_f3_config_match, training_code_sha, training_data_sha)
from .guardrails import positive


def validate_training_evidence(config,data,profile_path,decision_path):
    """Fail before printing training commands unless reviewed profile evidence is present and current."""
    profile_path=Path(profile_path).expanduser()
    decision_path=Path(decision_path).expanduser()
    if not profile_path.is_file() or not decision_path.is_file():
        raise ValueError("training command generation requires existing profile results and optimization decision files")
    profile=read_json(profile_path)
    decision=read_json(decision_path)
    from .profiling import validate_profile_decision
    validate_profile_decision(profile,decision)
    provenance=profile["provenance"]
    if provenance.get("training_code_sha")!=training_code_sha():
        raise ValueError("profiled training implementation or dependency lock changed")
    if git_head()==provenance.get("git_commit"):
        raise ValueError("optimization config/decision must be committed after the profile run")
    manifest_path=Path(data).expanduser()/"manifest.json"
    if not manifest_path.is_file():
        raise ValueError("training command generation requires a verified train/dev data manifest")
    manifest=read_json(manifest_path)
    if profile.get("profile_inputs",{}).get("training_data_sha")!=training_data_sha(manifest):
        raise ValueError("profiled training data differs from current train split")
    profile_environment=profile_path.parent/"environment.json"
    if not profile_environment.is_file():
        raise ValueError("profile training environment record is missing")
    for key in ("model","tokenizer","layer","shape","dtype","alpha","copula_dim",
                "initial_support_fraction","lr","weight_decay","grad_clip","grad_accum",
                "max_tokens"):
        if profile.get("profile_config",{}).get(key)!=config.get(key):
            raise ValueError(f"profiled training-relevant setting differs: {key}")
    from . import confirmation_4b as cf
    if cf.is_4b(config):
        cf.check_profile(config,profile,decision,read_json(profile_environment))
    elif provenance.get("seed") not in config.get("seeds",[]):
        raise ValueError("profile seed is outside training configuration")
    if (config.get("chunk"),config.get("recompute"),config.get("optimizer_backend"),
            config.get("attention_backend"))!=(decision["selected_chunk"],
            decision["selected_recompute"],decision["selected_optimizer_backend"],
            decision["selected_attention_backend"]):
        raise ValueError("training config does not use the reviewed profile selection")


def commands(c,config,data,out,device,plan=None,plan_sha=None,arms=None,seeds=None,phase="all",
             profile_results=None,optimization_decision=None,approval_reference=None,
             approved_total_runtime_seconds=None,approved_command_budget_seconds=None,
             approval_ledger=None,approval_job=None,approval_scope_started_unix_seconds=None,
             controller_checkpoint=None,confirmation_approval=None,evaluation_dtype=None,
             evaluation_job_seconds=None,approval_scope_kind="development",controller_checkpoints=None,
             local_setup_allowance_seconds=None,python_executable=None):
    if phase not in {"all","train","eval"}:
        raise ValueError("phase must be all, train, or eval")
    executable=sys.executable if python_executable is None else str(python_executable)
    if not executable.strip():
        raise ValueError("python_executable must be a nonempty executable path")
    if evaluation_dtype is not None and (phase!="eval" or c["stage"]!="dev"
            or c.get("dtype")!="bfloat16" or evaluation_dtype not in {"float32","bfloat16"}
            or device!="cpu" or type(evaluation_job_seconds)is not int
            or evaluation_job_seconds<2700):
        raise ValueError("CPU device and explicit job deadline are required for BF16-config development precision evaluation")
    if evaluation_dtype is None and evaluation_job_seconds is not None:
        raise ValueError("a separate evaluation job limit requires an explicit CPU evaluation precision")
    if c["stage"]=="smoke":
        raise ValueError("use explicit smoke CLI")
    arms=arms or [arm for arm in c["arms"] if arm!="sft"]
    seeds=seeds or c["seeds"]
    if not set(arms)<=set(c["arms"]) or not set(seeds)<=set(c["seeds"]):
        raise ValueError("selection outside config")
    from . import confirmation_4b as cf
    if cf.is_4b(c):
        from .run import confirmation_attestation
        cf.check_design(c)
        attestation = confirmation_attestation(c,data,plan,plan_sha,confirmation_approval)
        if phase=="all" or (phase=="eval" and device!="cpu"):
            raise ValueError("separate Colab confirmation training from local CPU evaluation")
        if phase=="train":
            if len(seeds)!=1 or list(arms)!=["swpl_corr"]:
                raise ValueError("select one confirmed seed and only swpl_corr for training")
            cf.check_attestation(attestation,approval_reference,plan_sha)
            cf.check_job(c,seed=seeds[0],arm=arms[0],device=device,scope=approval_scope_kind,
                         job=approval_job,total=approved_total_runtime_seconds,command=approved_command_budget_seconds,
                         out=Path(out)/"train"/f"swpl_corr_{seeds[0]}",ledger=approval_ledger,plan_sha=plan_sha)
    local_eval=(phase=="eval" and c["stage"]=="dev")
    if local_eval and approval_scope_kind=="development":
        # Preserve the existing direct Python API behavior; the CLI requires the explicit local scope.
        approval_scope_kind="local_minimum_dev_eval"
    local_normal_eval=(local_eval and approval_scope_kind.startswith("local_normal_dev_eval_"))
    if local_eval:
        from .approval_budget import NORMAL_F3_ARMS, NORMAL_LOCAL_EVAL_METHOD_ARMS
        if local_normal_eval:
            bf16_normal=approval_scope_kind.startswith("local_normal_dev_eval_bf16_")
            baseline_scope=approval_scope_kind in {"local_normal_dev_eval_baseline",
                                                  "local_normal_dev_eval_bf16_baseline"}
            if baseline_scope:
                scope_seed=101
                expected=["frozen"]
                expected_job="normal_bf16_dev_eval_frozen_101" if bf16_normal else "normal_dev_eval_frozen_101"
                checkpoint_map=controller_checkpoints or {}
                if checkpoint_map:
                    raise ValueError("normal fixed-baseline evaluation does not take trained checkpoints")
            else:
                try:
                    scope_seed=int(approval_scope_kind.rsplit("_",1)[1])
                except ValueError as exc:
                    raise ValueError("normal local evaluation scope must identify one configured seed") from exc
                expected=list(NORMAL_LOCAL_EVAL_METHOD_ARMS)
                prefix="normal_bf16_dev_eval" if bf16_normal else "normal_dev_eval"
                expected_job=f"{prefix}_{expected[0]}_{scope_seed}"
                checkpoint_map=controller_checkpoints or {}
                if set(checkpoint_map)!=set(NORMAL_F3_ARMS):
                    raise ValueError("normal local evaluation requires one verified checkpoint path for each of the five trained arms")
                for arm,path in checkpoint_map.items():
                    checkpoint_path=Path(path).expanduser()
                    if (not checkpoint_path.is_dir()
                            or any(not (checkpoint_path/name).is_file()
                                   for name in ("checkpoint.json","controller.safetensors"))):
                        raise ValueError(f"normal local evaluation checkpoint is missing required artifacts: {arm}")
            if (arms!=expected or seeds!=[scope_seed] or scope_seed not in c.get("seeds",[])
                    or c.get("steps")!=100 or c.get("grad_accum")!=16
                    or c.get("dev_per_task")!=128 or c.get("draws")!=4
                    or c.get("eval_shards",1)!=1 or not normal_f3_config_match(c,allow_profiled_settings=True)
                    or evaluation_dtype!=("bfloat16" if bf16_normal else "float32") or device!="cpu"
                    or type(evaluation_job_seconds)is not int or evaluation_job_seconds<2700):
                raise ValueError("normal local evaluation requires its fixed CPU precision mode and exact baseline or per-seed matrix")
            job_count=len(expected)
            planned_seconds=job_count*evaluation_job_seconds
            if (approval_job!=expected_job or approved_command_budget_seconds!=planned_seconds
                    or type(approved_total_runtime_seconds)is not int
                    or type(local_setup_allowance_seconds)is not int or local_setup_allowance_seconds<0
                    or approved_total_runtime_seconds<planned_seconds+local_setup_allowance_seconds+900):
                raise ValueError("normal local evaluation budget must equal its job deadlines plus explicit setup allowance and 15-minute audit reserve")
        else:
            expected=["frozen","swpl_corr","swpl_corr_ind_eval","swpl_corr_mean_eval"]
            bf16_minimum=approval_scope_kind=="local_minimum_dev_eval_bf16"
            if (approval_scope_kind not in {"local_minimum_dev_eval","local_minimum_dev_eval_bf16"} or arms!=expected or seeds!=[101]
                    or c.get("steps")!=10 or c.get("grad_accum")!=4
                    or c.get("dev_per_task")!=32 or c.get("draws")!=2 or c.get("eval_shards",1)!=1
                    or (evaluation_dtype is None and (bf16_minimum or c.get("max_job_seconds")!=2700))
                    or (bf16_minimum and evaluation_dtype!="bfloat16")
                    or (not bf16_minimum and evaluation_dtype not in {None,"float32"})):
                raise ValueError("local approval scope supports only the exact seed-101 minimum development evaluation")
            expected_job="dev_eval_frozen"
            if evaluation_dtype is None:
                planned_seconds=4*2700
            else:
                planned_seconds=4*evaluation_job_seconds
        if (approval_job!=expected_job or not approval_reference
                or type(approved_total_runtime_seconds) is not int
                or type(approved_command_budget_seconds) is not int or not approval_ledger
                or type(approval_scope_started_unix_seconds) is not int
                or (not local_normal_eval and not controller_checkpoint)):
            raise ValueError("local evaluation requires a fresh researcher approval and persistent ledger")
        if not local_normal_eval:
            checkpoint_path=Path(controller_checkpoint).expanduser()
            required_artifacts=("checkpoint.json","controller.safetensors")
            if (not checkpoint_path.is_dir()
                    or any(not (checkpoint_path/name).is_file() for name in required_artifacts)):
                raise ValueError("local evaluation requires an existing verified handoff checkpoint directory")
            if (approved_command_budget_seconds<planned_seconds
                    or approved_total_runtime_seconds<planned_seconds+900+1800
                    or approved_command_budget_seconds+900>approved_total_runtime_seconds):
                raise ValueError("approved local evaluation budget must cover all four job deadlines, shutdown audit, and 30 minutes setup margin")
    if phase=="all" and c["stage"]!="confirm":
        raise ValueError("training and local evaluation require separate approval scopes; select --phase train or --phase eval")
    if (phase in {"all","train"} and any(arm in TRAIN_ARMS for arm in arms)
            and (not profile_results or not optimization_decision)):
        raise ValueError("training commands require reviewed profile results and optimization decision")
    training_jobs=(len(seeds)*sum(arm in TRAIN_ARMS for arm in arms)
                   if phase in {"all","train"} else 0)
    if training_jobs:
        if approval_scope_kind in {"development","minimum_development"}:
            if (approval_job!="minimum_train" or c.get("steps")!=10 or c.get("grad_accum")!=4
                    or list(seeds)!=[101] or [arm for arm in arms if arm in TRAIN_ARMS]!=["swpl_corr"]):
                raise ValueError("minimum-development approval permits only seed-101 10-update swpl_corr training")
        elif approval_scope_kind.startswith("normal_f3_seed_"):
            from .approval_budget import (NORMAL_F3_ARMS, check_normal_training_limits,
                                          normal_training_job, require_training_profile_device)
            try:
                scope_seed=int(approval_scope_kind.rsplit("_",1)[1])
            except ValueError as exc:
                raise ValueError("normal-F3 training scope must identify one configured seed") from exc
            if (approval_job!="normal_f3_train" or c.get("stage")!="dev"
                    or c.get("steps")!=100 or c.get("grad_accum")!=16
                    or list(seeds)!=[scope_seed] or scope_seed not in c.get("seeds",[])
                    or [arm for arm in arms if arm in TRAIN_ARMS]!=list(NORMAL_F3_ARMS)
                    or not normal_f3_config_match(c,allow_profiled_settings=True)):
                raise ValueError("normal-F3 seed scope requires the five predeclared train arms for exactly one seed")
            t4 = check_normal_training_limits(approval_scope_kind, scope_seed, c,
                                             approved_total_runtime_seconds, approved_command_budget_seconds)
        elif not (cf.is_4b(c) and approval_scope_kind==cf.CONFIRM_SCOPE):
            raise ValueError("training approval scope kind is not a supported training sequence")
        if not isinstance(approval_reference,str) or not approval_reference.strip():
            raise ValueError("training commands require a researcher approval reference")
        if type(approved_total_runtime_seconds) is not int or approved_total_runtime_seconds<=0:
            raise ValueError("training commands require an approved total runtime ceiling")
        if (type(approved_command_budget_seconds) is not int or approved_command_budget_seconds<=0
                or not approval_ledger or not approval_job
                or type(approval_scope_started_unix_seconds) is not int
                or approval_scope_started_unix_seconds<=0):
            raise ValueError("training commands require a cumulative command budget, persistent approval ledger, stage and scope start")
        validate_training_evidence(c,data,profile_results,optimization_decision)
        if approval_scope_kind.startswith("normal_f3_seed_") and t4:
            require_training_profile_device(approval_scope_kind,
                                            read_json(Path(profile_results).expanduser().parent / "environment.json"))
        planned_seconds=training_jobs*positive(c.get("max_job_seconds"),"max_job_seconds")
        if approved_total_runtime_seconds<planned_seconds:
            raise ValueError("approved runtime ceiling is below the selected training jobs' cooperative limits")
        if approved_command_budget_seconds>approved_total_runtime_seconds:
            raise ValueError("approved command budget exceeds the total runtime ceiling")
        if approved_command_budget_seconds<planned_seconds:
            raise ValueError("approved command budget is below the selected training jobs' cooperative limits")
    split="test" if c["stage"]=="confirm" else "dev"
    approval=[]
    if split=="test":
        if not plan or not plan_sha or not confirmation_approval:
            raise ValueError("confirmation matrix requires plan, hash and researcher approval file")
        approval=["--plan",plan,"--confirm-plan-sha",plan_sha,
                  "--confirmation-approval",confirmation_approval]
    if local_eval:
        approval=["--approval-reference",approval_reference,
            "--approved-total-runtime-seconds",str(approved_total_runtime_seconds),
            "--approved-command-budget-seconds",str(approved_command_budget_seconds),
            "--approval-ledger",str(approval_ledger),
            "--approval-scope-started-unix-seconds",str(approval_scope_started_unix_seconds),
            "--approval-scope-kind",approval_scope_kind]
    # Emit POSIX paths so dry-run commands remain valid on Colab/Linux even
    # when generated from a Windows development checkout.
    out=Path(out).as_posix()
    for seed in seeds:
        if phase in {"all","train"}:
            for arm in arms:
                if arm in TRAIN_ARMS:
                    train_args=[]
                    if profile_results and optimization_decision:
                        train_args=["--profile-results",profile_results,
                                    "--optimization-decision",optimization_decision]
                    stage_job=(normal_training_job(arm, seed, t4)
                               if approval_scope_kind.startswith("normal_f3_seed_") else approval_job)
                    train_args += ["--approval-reference",approval_reference,
                                   "--approved-total-runtime-seconds",str(approved_total_runtime_seconds),
                                   "--approved-command-budget-seconds",str(approved_command_budget_seconds),
                                   "--approval-ledger",str(approval_ledger),
                                   "--approval-scope-started-unix-seconds",str(approval_scope_started_unix_seconds),
                                   "--approval-scope-kind",approval_scope_kind,
                                   "--approval-job",stage_job]
                    run_dir=f"{out}/train/{arm}_{seed}"
                    training=[executable,"-m","src.run","train","--config",config,"--data",data,
                              "--seed",str(seed),"--arm",arm,"--device",device,
                              "--out",run_dir,*train_args,"--execute",*approval]
                    yield [executable,"-m","src.checkpoint_watch","--run-dir",run_dir,
                           "--deadline-seconds",str(positive(c.get("max_job_seconds"),"max_job_seconds")),
                           "--",*training]
        if phase in {"all","eval"}:
            shard_count=c.get("eval_shards",1)
            shards_per_process=c.get("eval_shards_per_process",1)
            if type(shards_per_process) is not int or not 1<=shards_per_process<=shard_count:
                raise ValueError("invalid eval_shards_per_process")
            for arm in arms:
                source="swpl_corr" if arm in {"swpl_corr_ind_eval","swpl_corr_mean_eval"} else arm
                checkpoint=(None if arm=="frozen" else
                    (controller_checkpoints[source] if local_normal_eval else controller_checkpoint)
                    if local_eval else f"{out}/train/{source}_{seed}")
                if shards_per_process>1 and arm!="sft":
                    for start in range(0,shard_count,shards_per_process):
                        indices=range(start,min(start+shards_per_process,shard_count))
                        # Reuse the frozen base load within the reviewed process time limit.
                        a=[executable,"-m","src.run","eval-shards","--config",config,"--data",data,
                           "--split",split,"--seed",str(seed),"--arm",arm,"--device",device,
                           "--out",f"{out}/eval","--shard-indices",
                           *[str(index) for index in indices],"--execute",*approval]
                        if evaluation_dtype:
                            a += ["--evaluation-dtype",evaluation_dtype]
                            a += ["--max-job-seconds",str(evaluation_job_seconds)]
                        if checkpoint:
                            a+=["--checkpoint",checkpoint]
                        yield a
                else:
                    for index in range(shard_count):
                        name=f"{arm}_{seed}" if shard_count==1 else f"{arm}_{seed}_shard{index:03d}"
                        a=[executable,"-m","src.run","eval","--config",config,"--data",data,
                           "--split",split,"--seed",str(seed),"--arm",arm,"--device",device,
                           "--out",f"{out}/eval/{name}","--shard-index",str(index),"--execute",*approval]
                        if evaluation_dtype:
                            a += ["--evaluation-dtype",evaluation_dtype]
                            a += ["--max-job-seconds",str(evaluation_job_seconds)]
                        if local_eval:
                            prefix=("normal_bf16_dev_eval"
                                    if approval_scope_kind.startswith("local_normal_dev_eval_bf16_")
                                    else "normal_dev_eval")
                            job=(f"{prefix}_{arm}_{seed}" if local_normal_eval else f"dev_eval_{arm}")
                            a += ["--approval-job",job]
                        if checkpoint:
                            a+=["--checkpoint",checkpoint]
                        yield a


def main():
    from .approval_budget import JOB_COMMANDS, JOB_SEQUENCES
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True)
    p.add_argument("--data",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--evaluation-dtype",choices=("float32","bfloat16"),
                   help="CPU-only precision-preserving BF16 or FP32 sensitivity evaluation")
    p.add_argument("--evaluation-job-seconds",type=int,
                   help="per-process budget required with --evaluation-dtype; obtain from an approved local pilot")
    p.add_argument("--local-setup-allowance-seconds",type=int,
                   help="normal local evaluation only: explicit model/cache and environment preparation reserve")
    p.add_argument("--plan")
    p.add_argument("--confirm-plan-sha")
    p.add_argument("--confirmation-approval",help="approved sidecar attesting to the exact confirmation plan SHA")
    p.add_argument("--arms",nargs="+")
    p.add_argument("--seeds",type=int,nargs="+")
    p.add_argument("--phase",choices=("all","train","eval"),default="all",
                   help="print all jobs or only the training/evaluation subset")
    p.add_argument("--profile-results",help="required before printing train commands")
    p.add_argument("--optimization-decision",help="required before printing train commands")
    p.add_argument("--controller-checkpoint",help="existing controller checkpoint used by local development evaluation arms")
    p.add_argument("--controller-checkpoint-map",action="append",default=[],
                   help="normal local evaluation only: repeat ARM=CHECKPOINT_DIR for each trained primary arm")
    p.add_argument("--approval-reference",help="researcher approval reference for GPU execution")
    p.add_argument("--approved-total-runtime-seconds",type=int,
                   help="approved total runtime ceiling")
    p.add_argument("--approved-command-budget-seconds",type=int,
                   help="cumulative cooperative job deadline budget enforced by the persistent ledger")
    p.add_argument("--approval-ledger",help="persistent ledger shared by all jobs under this approval")
    p.add_argument("--approval-scope-started-unix-seconds",type=int,
                   help="non-resettable persisted start of the approved wall-clock scope")
    p.add_argument("--approval-scope-kind",choices=tuple(JOB_SEQUENCES),
                   default="development")
    p.add_argument("--approval-job",choices=tuple(JOB_COMMANDS)+("normal_f3_train",),
                   help="approved job stage (development evaluation uses the first stage)")
    p.add_argument("--format",choices=("shell","json"),default="shell",
                   help="render commands for review or as argv arrays for a platform-native runner")
    p.add_argument("--python-executable",help="Python interpreter used for generated commands; defaults to this CLI interpreter")
    a=p.parse_args()
    c=read_config(a.config)
    checkpoint_map={}
    for item in a.controller_checkpoint_map:
        if "=" not in item:
            p.error("--controller-checkpoint-map entries must be ARM=CHECKPOINT_DIR")
        arm,path=item.split("=",1)
        if not arm or not path or arm in checkpoint_map:
            p.error("--controller-checkpoint-map contains an empty or duplicate arm/path")
        checkpoint_map[arm]=path
    if a.format=="shell":
        print("# Review commands and resource budget before manual execution. No jobs launched.")
    if a.phase in {"all","train"} and bool(a.profile_results)!=bool(a.optimization_decision):
        p.error("--profile-results and --optimization-decision must be provided together")
    selected_arms=a.arms or [arm for arm in c["arms"] if arm!="sft"]
    if (a.phase in {"all","train"} and any(arm in TRAIN_ARMS for arm in selected_arms)
            and not a.profile_results):
        p.error("training commands require --profile-results and --optimization-decision")
    if (a.phase in {"all","train"} and any(arm in TRAIN_ARMS for arm in selected_arms)
            and (not a.approval_reference or a.approved_total_runtime_seconds is None)):
        p.error("training commands require --approval-reference and --approved-total-runtime-seconds")
    if (a.phase in {"all","train"} and any(arm in TRAIN_ARMS for arm in selected_arms)
            and (a.approved_command_budget_seconds is None or not a.approval_ledger
                 or a.approval_scope_started_unix_seconds is None)):
        p.error("training commands require --approved-command-budget-seconds, --approval-ledger and scope start")
    if (a.phase in {"all","train"} and any(arm in TRAIN_ARMS for arm in selected_arms)
            and not a.approval_job):
        p.error("training commands require --approval-job")
    if a.phase=="eval" and c["stage"]=="dev":
        common=(a.approval_reference and a.approved_total_runtime_seconds is not None
            and a.approved_command_budget_seconds is not None and a.approval_ledger
            and a.approval_scope_started_unix_seconds is not None)
        if a.approval_scope_kind in {"local_normal_dev_eval_baseline","local_normal_dev_eval_bf16_baseline"}:
            expected_dtype="bfloat16" if "bf16" in a.approval_scope_kind else "float32"
            if (not common or a.seeds!=[101] or a.arms!=["frozen"]
                    or a.approval_job!=("normal_bf16_dev_eval_frozen_101" if expected_dtype=="bfloat16" else "normal_dev_eval_frozen_101")
                    or a.evaluation_dtype!=expected_dtype or a.device!="cpu"
                    or a.evaluation_job_seconds is None or a.local_setup_allowance_seconds is None
                    or checkpoint_map):
                p.error("normal local baseline requires seed 101, frozen-only CPU FP32 evaluation, explicit deadlines, and no controller checkpoints")
        elif a.approval_scope_kind.startswith(("local_normal_dev_eval_seed_","local_normal_dev_eval_bf16_seed_")):
            expected_dtype="bfloat16" if a.approval_scope_kind.startswith("local_normal_dev_eval_bf16_") else "float32"
            try: scope_seed=int(a.approval_scope_kind.rsplit("_",1)[1])
            except ValueError: p.error("normal local evaluation scope must name one configured seed")
            if (not common or a.seeds is None or a.seeds!=[scope_seed]
                    or a.approval_job!=f"{'normal_bf16_dev_eval' if expected_dtype=='bfloat16' else 'normal_dev_eval'}_swpl_corr_{scope_seed}"
                    or a.evaluation_dtype!=expected_dtype or a.device!="cpu"
                    or a.evaluation_job_seconds is None or a.local_setup_allowance_seconds is None
                    or set(checkpoint_map)!={"swpl_corr","swpl_ind","swpl_static","det","lora"}):
                p.error("normal local evaluation requires one seed, CPU FP32 mode, deadline, five checkpoint paths and its first-method stage")
        elif (not common or a.approval_scope_kind not in {"local_minimum_dev_eval","local_minimum_dev_eval_bf16"}
                or a.approval_job!="dev_eval_frozen" or checkpoint_map):
            p.error("local minimum development evaluation requires its four-job scope, approval, ledger and one controller checkpoint")
    if a.phase in {"all","train","eval"} and c["stage"]=="confirm" and not a.confirmation_approval:
        p.error("confirmation jobs require a researcher-approved plan sidecar")
    planned=list(commands(c,a.config,a.data,a.out,a.device,a.plan,a.confirm_plan_sha,a.arms,a.seeds,
                        a.phase,a.profile_results,a.optimization_decision,a.approval_reference,
                        a.approved_total_runtime_seconds,a.approved_command_budget_seconds,
                        a.approval_ledger,a.approval_job,a.approval_scope_started_unix_seconds,
                        a.controller_checkpoint,a.confirmation_approval,a.evaluation_dtype,
                        a.evaluation_job_seconds,a.approval_scope_kind,
                        controller_checkpoints=checkpoint_map or None,
                        local_setup_allowance_seconds=a.local_setup_allowance_seconds,
                        python_executable=a.python_executable))
    if a.format=="json":
        print(json.dumps(planned,ensure_ascii=False))
    else:
        for cmd in planned:
            print(shlex.join(cmd))


if __name__=="__main__":
    main()
