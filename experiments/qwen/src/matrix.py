"""Print future run commands only. This script never launches experiments."""
import argparse
import shlex
import sys
from pathlib import Path
from .run import read_config, TRAIN_ARMS


def commands(c,config,data,out,device,plan=None,plan_sha=None,arms=None,seeds=None,phase="all",
             profile_results=None,optimization_decision=None):
    if phase not in {"all","train","eval"}:
        raise ValueError("phase must be all, train, or eval")
    if c["stage"]=="smoke":
        raise ValueError("use explicit smoke CLI")
    arms=arms or [arm for arm in c["arms"] if arm!="sft"]
    seeds=seeds or c["seeds"]
    if not set(arms)<=set(c["arms"]) or not set(seeds)<=set(c["seeds"]):
        raise ValueError("selection outside config")
    split="test" if c["stage"]=="confirm" else "dev"
    approval=[]
    if split=="test":
        if not plan or not plan_sha:
            raise ValueError("confirmation matrix requires plan and hash")
        approval=["--plan",plan,"--confirm-plan-sha",plan_sha]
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
                    yield [sys.executable,"-m","src.run","train","--config",config,"--data",data,
                           "--seed",str(seed),"--arm",arm,"--device",device,
                           "--out",f"{out}/train/{arm}_{seed}",*train_args,"--execute",*approval]
        if phase in {"all","eval"}:
            for arm in arms:
                for index in range(c.get("eval_shards",1)):
                    name=f"{arm}_{seed}" if c.get("eval_shards",1)==1 else f"{arm}_{seed}_shard{index:03d}"
                    a=[sys.executable,"-m","src.run","eval","--config",config,"--data",data,
                       "--split",split,"--seed",str(seed),"--arm",arm,"--device",device,
                       "--out",f"{out}/eval/{name}","--shard-index",str(index),"--execute",*approval]
                    if arm!="frozen":
                        source="swpl_corr" if arm in {"swpl_corr_ind_eval","swpl_corr_mean_eval"} else arm
                        a+=["--checkpoint",f"{out}/train/{source}_{seed}"]
                    yield a


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True)
    p.add_argument("--data",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--plan")
    p.add_argument("--confirm-plan-sha")
    p.add_argument("--arms",nargs="+")
    p.add_argument("--seeds",type=int,nargs="+")
    p.add_argument("--phase",choices=("all","train","eval"),default="all",
                   help="print all jobs or only the training/evaluation subset")
    p.add_argument("--profile-results",help="required before printing train commands")
    p.add_argument("--optimization-decision",help="required before printing train commands")
    a=p.parse_args()
    c=read_config(a.config)
    print("# Review commands and resource budget before manual execution. No jobs launched.")
    if a.phase in {"all","train"} and bool(a.profile_results)!=bool(a.optimization_decision):
        p.error("--profile-results and --optimization-decision must be provided together")
    for cmd in commands(c,a.config,a.data,a.out,a.device,a.plan,a.confirm_plan_sha,a.arms,a.seeds,
                        a.phase,a.profile_results,a.optimization_decision):
        print(shlex.join(cmd))


if __name__=="__main__":
    main()
