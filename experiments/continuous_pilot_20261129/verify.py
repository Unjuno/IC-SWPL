"""Independent scalar reconstruction and numerical tests for the IC-SWPL core.

The reference distribution and predictor below do not call or import any core
forward, unpacker, or gradient. Core routines are imported only inside the test
runner as the implementation under test. Layout is reconstructed from the
published model specification rather than trusting core.layout.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import inspect
import json
import math
from pathlib import Path
import time

import numpy as np


def sigmoid(x):
    x = np.asarray(x,dtype=np.float64)
    out = np.empty_like(x)
    positive = x >= 0
    out[positive] = 1.0/(1.0+np.exp(-x[positive]))
    expx = np.exp(x[~positive])
    out[~positive] = expx/(1.0+expx)
    return out


def independent_unpack(meta, phi):
    d,m,mode = meta["d"],meta["m"],meta["mode"]
    p=m*(d+2)+1
    cursor=0
    values={}
    layout={}
    def take(name,shape):
        nonlocal cursor
        n=math.prod(shape)
        values[name]=np.asarray(phi[cursor:cursor+n]).reshape(shape)
        layout[name]={"start":cursor,"stop":cursor+n,"shape":list(shape)}
        cursor+=n
    if mode in ("S","S0","D","I"):
        heads=2 if mode=="S0" else (1 if mode=="D" else 4)
        h=meta["hdet"] if mode=="D" else meta["hgen"]
        take("w1",(d,h));take("b1",(h,))
        take("w2",(h,p*heads));take("b2",(p*heads,))
    elif mode=="U":
        take("raw",(p,4))
    elif mode=="C":
        take("theta",(p,))
    if mode in ("S","S0"):
        take("L",(d+1,p*(p-1)//2))
    elif mode=="U":
        take("L",(1,p*(p-1)//2))
    if cursor!=len(phi):
        raise ValueError(f"Independent layout expects {cursor}, received {len(phi)}")
    return values,layout


def independent_caps(meta,theta0):
    d,m=meta["d"],meta["m"]
    cut=m*(d+1)
    r_hidden=math.sqrt(sum(float(v)*float(v) for v in theta0[:cut])/cut)
    r_output=math.sqrt(sum(float(v)*float(v) for v in theta0[cut:])/len(theta0[cut:]))
    return np.array([meta["kappa"]*max(r_hidden,0.001)]*cut +
                    [meta["kappa"]*max(r_output,0.001)]*(m+1))


def independent_distribution(meta,theta0,phi,context):
    d,m,mode=meta["d"],meta["m"],meta["mode"]
    p=m*(d+2)+1
    values,_=independent_unpack(meta,phi)
    caps=independent_caps(meta,theta0)
    context=np.asarray(context,dtype=float)
    B=len(context)
    mus=np.zeros((B,p));radii=np.zeros((B,p));matrices=np.zeros((B,p,p))
    if mode=="B":
        return mus,radii,matrices
    if mode=="C":
        mus[:]=values["theta"]-theta0
        return mus,radii,matrices
    heads=2 if mode=="S0" else (1 if mode=="D" else 4)
    for b in range(B):
        if mode=="U":
            raw=values["raw"]
        else:
            hidden=np.tanh(np.dot(context[b],values["w1"])+values["b1"])
            raw=(np.dot(hidden,values["w2"])+values["b2"]).reshape(p,heads)
        if mode=="D":
            mus[b]=caps*np.tanh(raw[:,0])
            continue
        if mode=="S0":
            radii[b]=caps*sigmoid(raw[:,0])
            diagonal=np.logaddexp(0.0,raw[:,1])
        else:
            probs=np.exp(raw[:,:3]-raw[:,:3].max(axis=1,keepdims=True))
            probs/=probs.sum(axis=1,keepdims=True)
            mus[b]=caps*(probs[:,0]-probs[:,1])
            radii[b]=caps*probs[:,2]
            diagonal=np.logaddexp(0.0,raw[:,3])
        for j in range(p):
            matrices[b,j,j]=diagonal[j]
        if mode in ("S","S0","U"):
            pos=0
            for row in range(1,p):
                for col in range(row):
                    coefficient=values["L"][0,pos]
                    if mode!="U":
                        for k in range(d):
                            coefficient+=context[b,k]*values["L"][k+1,pos]
                    matrices[b,row,col]=coefficient
                    pos+=1
    return mus,radii,matrices


def independent_base(theta,x,d,m):
    """Loop over hidden units, with independently derived flat indexing."""
    total=float(theta[-1])
    for j in range(m):
        a=float(theta[m*d+j])
        for k in range(d):
            a+=float(theta[j*d+k])*float(x[k])
        total+=math.tanh(a)*float(theta[m*(d+1)+j])
    return total


def independent_forward(meta,theta0,phi,x,eps=None,context=None,mean_only=False,independent=False):
    d,m,mode=meta["d"],meta["m"],meta["mode"]
    p=m*(d+2)+1
    context=x if context is None else context
    mu,radius,A=independent_distribution(meta,theta0,phi,context)
    random=mode in ("S","S0","U","I") and not mean_only
    R=eps.shape[1] if random else 1
    pred=np.empty((len(x),R))
    delta=np.empty((len(x),R,p))
    for b in range(len(x)):
        for r in range(R):
            if random:
                if independent:
                    pre=np.sqrt(np.sum(A[b]*A[b],axis=1))*eps[b,r]
                else:
                    pre=np.array([sum(float(A[b,j,k])*float(eps[b,r,k]) for k in range(p)) for j in range(p)])
                delta[b,r]=mu[b]+radius[b]*np.tanh(pre)
            else:
                delta[b,r]=mu[b]
            pred[b,r]=independent_base(theta0+delta[b,r],x[b],d,m)
    return pred,delta,{"mu":mu,"s":radius,"A":A}


def independent_forward_batched(meta,theta0,phi,x,eps=None,context=None,mean_only=False,independent=False):
    """Independent checkpoint reference; vectorizes inputs, loops over rows.

    This deliberately does not use the core's dense A batched product or
    effective-weight forward. It uses triangular row segments and a hidden-unit
    loop, keeping full validation/test audit practical at FP64.
    """
    x=np.asarray(x,dtype=np.float64)
    context=x if context is None else np.asarray(context,dtype=np.float64)
    d,m,mode=meta["d"],meta["m"],meta["mode"]
    p=m*(d+2)+1
    vals,_=independent_unpack(meta,phi)
    caps=independent_caps(meta,theta0)
    B=len(x)
    random=mode in ("S","S0","U","I") and not mean_only
    R=eps.shape[1] if random else 1
    mu=np.zeros((B,p));radius=np.zeros((B,p));a=np.zeros((B,p))
    if mode=="C":
        mu[:]=vals["theta"]-theta0
    elif mode!="B":
        heads=2 if mode=="S0" else (1 if mode=="D" else 4)
        if mode=="U":
            raw=np.broadcast_to(vals["raw"],(B,p,4))
        else:
            hidden=np.tanh(context.dot(vals["w1"])+vals["b1"])
            raw=(hidden.dot(vals["w2"])+vals["b2"]).reshape(B,p,heads)
        if mode=="D":
            mu=caps*np.tanh(raw[:,:,0])
        elif mode=="S0":
            radius=caps*sigmoid(raw[:,:,0]);a=np.logaddexp(0,raw[:,:,1])
        else:
            probs=np.exp(raw[:,:,:3]-np.max(raw[:,:,:3],axis=-1,keepdims=True))
            probs/=probs.sum(axis=-1,keepdims=True)
            mu=caps*(probs[:,:,0]-probs[:,:,1]);radius=caps*probs[:,:,2]
            a=np.logaddexp(0,raw[:,:,3])
    if random:
        pre=a[:,None,:]*eps
        if mode in ("S","S0","U"):
            for row in range(1,p):
                lo=row*(row-1)//2;hi=lo+row
                coeff=np.broadcast_to(vals["L"][0,lo:hi],(B,row)).copy()
                if mode!="U":
                    for k in range(d):
                        coeff+=context[:,k,None]*vals["L"][k+1,lo:hi]
                if independent:
                    pre[:,:,row]=np.sqrt(a[:,row]**2+np.sum(coeff**2,axis=1))[:,None]*eps[:,:,row]
                else:
                    pre[:,:,row]+=np.sum(coeff[:,None,:]*eps[:,:,:row],axis=2)
        delta=mu[:,None,:]+radius[:,None,:]*np.tanh(pre)
    else:
        delta=mu[:,None,:]
    theta=theta0[None,None,:]+delta
    pred=theta[:,:,-1].copy()
    for neuron in range(m):
        linear=theta[:,:,m*d+neuron].copy()
        for k in range(d):
            linear+=theta[:,:,neuron*d+k]*x[:,k,None]
        pred+=np.tanh(linear)*theta[:,:,m*(d+1)+neuron]
    return pred,delta,{"mu":mu,"s":radius}


def numerical_gradient(fun,phi):
    grad=np.empty_like(phi)
    for j in range(len(phi)):
        step=1e-5*max(1.0,abs(float(phi[j])))
        a,b=phi.copy(),phi.copy()
        a[j]-=step;b[j]+=step
        grad[j]=(fun(b)-fun(a))/(2*step)
    return grad


def run_checks(out_dir):
    # Import the implementation here only: the reference routines above have
    # no dependency on its forward, views, gradients, or probability routines.
    import core
    start=time.perf_counter()
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(np.random.SeedSequence([20261129,991,1]))
    spec=core.BaseSpec(d=2,m=2)
    theta=core.base_init(spec,seed=771)+rng.normal(0,0.1,size=spec.P)
    theta_hash=hashlib.sha256(theta.tobytes()).hexdigest()
    x=rng.uniform(-1,1,size=(5,spec.d))
    context=rng.uniform(-1,1,size=x.shape)
    y=rng.normal(size=len(x))
    eps=rng.normal(size=(len(x),4,spec.P))
    rows=[]
    grad_count=0
    tolerance_pred=1e-11
    mode_checks={}
    for mode in ("B","C","S0","S","D","U","I"):
        model=core.PerturbationModel(spec,theta,mode=mode,kappa=0.3,init_scale=0.2,hgen=3,hdet=4)
        phi=model.init(seed=772)
        if len(phi):
            phi+=rng.normal(0,0.15,size=len(phi))
        before=phi.copy()
        meta=model.metadata()
        _,layout=independent_unpack(meta,phi)
        pred,aux=model.forward(phi,x,eps,context=context,return_aux=True)
        ref,delta,dist=independent_forward(meta,theta,phi,x,eps,context=context)
        fast,fastdelta,_=independent_forward_batched(meta,theta,phi,x,eps,context=context)
        checks={
            "n_params":len(phi),"layout_matches":layout==model.layout,
            "forward_max_abs_error":float(np.max(np.abs(pred-ref))),
            "delta_max_abs_error":float(np.max(np.abs(aux["delta"]-delta))),
            "mu_max_abs_error":float(np.max(np.abs(aux["mu"]-dist["mu"]))),
            "radius_max_abs_error":float(np.max(np.abs(aux["s"]-dist["s"]))),
            "caps_max_abs_error":float(np.max(np.abs(model.caps-independent_caps(meta,theta)))),
            "batched_vs_scalar_reference_error":float(np.max(np.abs(fast-ref))),
            "batched_vs_scalar_delta_error":float(np.max(np.abs(fastdelta-delta))),
        }
        if mode in model.stochastic_modes:
            checks["A_max_abs_error"]=float(np.max(np.abs(aux["A"]-dist["A"])))
        # Compare derivatives with loss from the entirely independent reference.
        loss,analytic=model.loss_grad(phi,x,y,eps,context=context)
        fun=lambda par: float(np.mean((independent_forward(meta,theta,par,x,eps,context=context)[0]-y[:,None])**2))
        numerical=numerical_gradient(fun,phi)
        error=np.abs(analytic-numerical)
        significant=np.maximum(np.abs(analytic),np.abs(numerical))>=1e-5
        relative=np.zeros_like(error)
        relative[significant]=error[significant]/np.maximum(np.abs(analytic[significant]),np.abs(numerical[significant]))
        checks.update({
            "loss_abs_error":abs(loss-fun(phi)),
            "gradient_count":len(phi),
            "gradient_max_abs_error":float(error.max(initial=0)),
            "gradient_max_rel_error_significant":float(relative.max(initial=0)),
            "gradient_nontrivial_coordinates":int(np.sum(significant)),
            "phi_unchanged_by_forward_backward":bool(np.array_equal(before,phi)),
            "base_unchanged":bool(hashlib.sha256(model.theta0.tobytes()).hexdigest()==theta_hash),
        })
        grad_count+=len(phi)
        for j in range(len(phi)):
            rows.append({"mode":mode,"coordinate":j,"analytic":float(analytic[j]),"numerical":float(numerical[j]),"abs_error":float(error[j])})
        # A local parameter update must not update the fixed base.
        if len(phi):
            _=model.forward(phi-1e-3*analytic,x,eps,context=context)
        checks["base_unchanged_after_phi_update"]=bool(hashlib.sha256(model.theta0.tobytes()).hexdigest()==theta_hash)
        perm=rng.permutation(len(x))
        reordered=model.forward(phi,x[perm],eps[perm],context=context[perm])[np.argsort(perm)]
        chunked=np.concatenate([model.forward(phi,x[:2],eps[:2],context=context[:2]),model.forward(phi,x[2:],eps[2:],context=context[2:])])
        checks["permutation_max_abs_error"]=float(np.max(np.abs(pred-reordered)))
        checks["chunk_max_abs_error"]=float(np.max(np.abs(pred-chunked)))
        if mode not in ("B","C"):
            checks["bound_excess"]=max(0.0,float(np.max(np.abs(aux["delta"])-model.caps)))
            zero=core.PerturbationModel(spec,theta,mode,kappa=0.0,init_scale=.2,hgen=3,hdet=4)
            zeros=zero.forward(phi,x,eps,context=context)
            base_ref=np.array([independent_base(theta,xx,spec.d,spec.m) for xx in x])
            checks["zero_cap_base_max_abs_error"]=float(np.max(np.abs(zeros-base_ref[:,None])))
        mean,meanaux=model.forward(phi,x,eps,context=context,mean_only=True,return_aux=True)
        meanref,_,_=independent_forward(meta,theta,phi,x,eps,context=context,mean_only=True)
        checks["mean_weight_forward_max_abs_error"]=float(np.max(np.abs(mean-meanref)))
        meanfast,_,_=independent_forward_batched(meta,theta,phi,x,eps,context=context,mean_only=True)
        checks["mean_weight_batched_reference_error"]=float(np.max(np.abs(meanfast-meanref)))
        if mode in model.stochastic_modes:
            anti=np.concatenate([eps,-eps],axis=1)
            _,antia=model.forward(phi,x,anti,context=context,return_aux=True)
            pair_error=antia["delta"][:,:4]+antia["delta"][:,4:]-2*antia["mu"][:,None]
            checks["antithetic_mean_max_abs_error"]=float(np.max(np.abs(pair_error)))
            if mode=="S0":
                checks["S0_mean_exact_zero"]=bool(np.all(antia["mu"]==0))
            independent_pred=model.forward(phi,x,eps,context=context,independent=True)
            independent_ref,_,_=independent_forward(meta,theta,phi,x,eps,context=context,independent=True)
            checks["independence_diagnostic_forward_error"]=float(np.max(np.abs(independent_pred-independent_ref)))
            independent_fast,_,_=independent_forward_batched(meta,theta,phi,x,eps,context=context,independent=True)
            checks["independence_batched_reference_error"]=float(np.max(np.abs(independent_fast-independent_ref)))
        if mode=="U":
            other=model.forward(phi,x,eps,context=-context)
            checks["U_context_invariance_max_abs_error"]=float(np.max(np.abs(pred-other)))
        elif mode in ("S","S0"):
            other=model.forward(phi,x,eps,context=-context)
            checks["input_conditioning_changes_output"]=bool(np.max(np.abs(pred-other))>1e-8)
        # The MSE decomposition checks scoring, not a practical ensemble claim.
        pm=pred.mean(axis=1)
        rhs=float(np.mean((pm-y)**2)+np.mean(np.var(pred,axis=1)))
        checks["single_draw_mse_identity_error"]=abs(float(np.mean((pred-y[:,None])**2))-rhs)
        numerical_errors=[v for k,v in checks.items() if k.endswith("error") and isinstance(v,float) and not k.startswith("gradient")]
        bool_checks=[v for v in checks.values() if isinstance(v,bool)]
        checks["status"]="PASS" if all(bool_checks) and max(numerical_errors,default=0)<tolerance_pred and checks["gradient_max_abs_error"]<1e-7 and checks["gradient_max_rel_error_significant"]<1e-5 and checks.get("bound_excess",0)<1e-12 else "FAIL"
        mode_checks[mode]=checks
    main=core.BaseSpec(d=2,m=16)
    base_main=core.base_init(main,seed=17)
    expected_counts={"S":10708,"S0":8498,"D":10673,"U":2340,"C":65,"B":0,"I":4468}
    observed_counts={mode:core.PerturbationModel(main,base_main,mode).n_params for mode in expected_counts}
    result={
        "status":"PASS" if all(v["status"]=="PASS" for v in mode_checks.values()) and expected_counts==observed_counts else "FAIL",
        "mode_checks":mode_checks,"total_gradient_coordinates":grad_count,
        "max_gradient_abs_error":max(v["gradient_max_abs_error"] for v in mode_checks.values()),
        "max_forward_abs_error":max(v["forward_max_abs_error"] for v in mode_checks.values()),
        "planned_parameter_counts":expected_counts,"actual_parameter_counts":observed_counts,
        "forward_signature_has_no_y": "y" not in inspect.signature(core.PerturbationModel.forward).parameters,
        "source_theta_unchanged":hashlib.sha256(theta.tobytes()).hexdigest()==theta_hash,
        "core_sha256":hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
        "verifier_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "wall_seconds":time.perf_counter()-start,
        "independence":"Reference reconstructs flat layouts and distribution, then loops over weight coordinates and neurons. It never calls core forward/distribution/views in reference predictions.",
        "limitations":"Checks are small-model numerical tests plus exact parameter-count checks. Trained saved checkpoints require separate verification after training.",
    }
    if not result["forward_signature_has_no_y"] or not result["source_theta_unchanged"]:
        result["status"]="FAIL"
    result["passed"]=result["status"]=="PASS"
    (out/"implementation_checks.json").write_text(json.dumps(result,indent=2)+"\n")
    (Path(__file__).parent/"verification_implementation.json").write_text(json.dumps(result,indent=2)+"\n")
    import csv
    with (out/"gradient_checks.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(result,indent=2))
    if result["status"]!="PASS":
        raise SystemExit(1)
    return result


def _array_digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _known_rng(task,seed,stream,extra=0):
    task_names=("quadratic","cubic","quartic","sine")
    return np.random.default_rng(np.random.SeedSequence([20261129,task_names.index(task),seed,stream,extra]))


def _target(task,raw):
    if task=="sine":
        return np.sin(np.pi*raw[:,0])*np.cos(np.pi*raw[:,1])
    degree={"quadratic":2,"cubic":3,"quartic":4}[task]
    return raw[:,0]**degree+0.5*raw[:,1]**degree+0.3*raw[:,0]*raw[:,1]


def _expected_initial(meta,theta0,task,seed,is_base):
    d,m,mode=meta["d"],meta["m"],meta["mode"]
    p=m*(d+2)+1
    if is_base:
        g=_known_rng(task,seed,20)
        init=np.zeros(p)
        init[:m*d]=g.normal(0,np.sqrt(2/(d+m)),(m,d)).ravel()
        init[m*(d+1):m*(d+2)]=g.normal(0,np.sqrt(2/(m+1)),m)
        return init
    if mode=="C":
        return theta0.copy()
    n=meta["n_params"]
    init=np.zeros(n)
    vals,_=independent_unpack(meta,init)
    g=_known_rng(task,seed,21)
    if "w1" in vals:
        vals["w1"][:]=g.normal(0,np.sqrt(2/(d+vals["w1"].shape[1])),vals["w1"].shape)
    if mode=="D":
        return init
    if mode=="B":
        return init
    heads=2 if mode=="S0" else 4
    raw=vals["raw"] if mode=="U" else vals["b2"].reshape(p,heads)
    amp=meta["init_scale"]
    if mode=="S0":
        raw[:,0]=np.log(amp)-np.log1p(-amp)
        raw[:,1]=np.log(np.expm1(1.0))
    else:
        raw[:,0]=np.log((1-amp)/2)
        raw[:,1]=np.log((1-amp)/2)
        raw[:,2]=np.log(amp)
        raw[:,3]=np.log(np.expm1(1.0))
    return init


def _independent_evaluation(meta,theta0,phi,x,y,task,seed,stream,R,context=None,mean_only=False,independent=False):
    """Replay the documented per-replicate RNG streams, without run_pilot."""
    n=len(x);p=meta["m"]*(meta["d"]+2)+1
    random=meta["mode"] in ("S","S0","U","I") and not mean_only
    if not random:
        R=1
    sums=np.zeros(n);sp=np.zeros(n);sp2=np.zeros(n);rep_means=[]
    maximum_bound=0.0
    caps=independent_caps(meta,theta0)
    for first in range(0,R,8):
        r=min(8,R-first)
        gens=[_known_rng(task,seed,stream,first+j) for j in range(r)] if random else None
        replicate_sums=np.zeros(r)
        for lo in range(0,n,128):
            hi=min(n,lo+128)
            eps=np.stack([g.normal(size=(hi-lo,p)) for g in gens],axis=1) if random else None
            pred,delta,_=independent_forward_batched(meta,theta0,phi,x[lo:hi],eps,
                context=None if context is None else context[lo:hi],mean_only=mean_only,independent=independent)
            losses=(pred-y[lo:hi,None])**2
            sums[lo:hi]+=losses.sum(1)
            sp[lo:hi]+=pred.sum(1);sp2[lo:hi]+=(pred*pred).sum(1)
            replicate_sums+=losses.sum(0)
            if meta["mode"] not in ("B","C"):
                maximum_bound=max(maximum_bound,float(np.max(np.abs(delta)-caps)))
        rep_means.extend((replicate_sums/n).tolist())
    loss=sums/R;pm=sp/R;pv=np.maximum(sp2/R-pm*pm,0.0)
    return {"loss":loss,"pred_mean":pm,"pred_variance":pv,"rep_means":np.array(rep_means),
            "mse":float(np.mean(loss)),"bound_excess":max(maximum_bound,0.0),
            "mc_se":float(np.std(rep_means,ddof=1)/np.sqrt(R)) if R>1 else 0.0}


def _verify_checkpoint_job(job):
    from threadpoolctl import threadpool_limits
    path,full_evaluation=job
    path=Path(path)
    start=time.perf_counter()
    folder=path.parent
    task,s=folder.name.rsplit("_",1);seed=int(s)
    with threadpool_limits(limits=1):
        data=dict(np.load(folder/"data.npz",allow_pickle=False))
        cp=dict(np.load(path,allow_pickle=False))
        base=dict(np.load(folder/"B.npz",allow_pickle=False))
        meta=json.loads(str(cp["model_metadata"]))
        phi,theta0=cp["phi"],cp["theta0"]
        is_base=str(cp["mode"])=="B"
        _,layout=independent_unpack(meta,phi)
        row={"task":task,"seed":seed,"model_id":path.stem,"mode":str(cp["mode"]),
             "selected_val_reference":float(cp["best_val"]),"selected_step":int(cp["best_step"]),
             "base_frozen":bool(is_base or np.array_equal(theta0,base["phi"])),
             "layout_match":layout==meta["layout"],"n_params":len(phi)}
        original_core=hashlib.sha256((Path(__file__).parent/"core.py").read_bytes()).hexdigest()
        row["core_hash_matches"]=str(cp["core_sha256"])==original_core
        row["frozen_hash_matches"]=bool(is_base or (
            str(cp["frozen_hash"])==_array_digest(theta0)==str(cp["final_frozen_hash"])))
        initial=_expected_initial(meta,theta0,task,seed,is_base)
        row["initial_parameter_max_error"]=float(np.max(np.abs(initial-cp["initial_phi"]),initial=0))
        hist=cp["history"]
        winner=int(np.argmin(hist[:,2]))
        row["history_selection_correct"]=bool(int(hist[winner,0])==int(cp["best_step"]) and abs(float(hist[winner,2])-float(cp["best_val"]))<1e-13)
        row["checkpoint_arrays_finite"]=bool(all(np.isfinite(cp[k]).all() for k in ("phi","final_phi","adam_m","adam_v","best_adam_m","best_adam_v","theta0","initial_phi")))
        row["history_values_finite"]=bool(np.isfinite(hist[:,[0,2]]).all())
        row["adam_second_moment_nonnegative"]=bool(np.min(cp["adam_v"],initial=0)>=0 and np.min(cp["best_adam_v"],initial=0)>=0)
        row["last_update"]=int(hist[-1,0])
        row["expected_update_budget_complete"]=bool(np.array_equal(hist[:,0],np.arange(0,4001,100)))
        x,y=data["x_val"],data["y_val"]
        random=meta["mode"] in ("S","S0","U","I")
        epsilon=_known_rng(task,seed,43).normal(size=(len(x),16,meta["P"])) if random else None
        numerator=0.;denominator=0
        bound=0.0;means=0.0
        caps=independent_caps(meta,theta0)
        for lo in range(0,len(x),128):
            hi=min(len(x),lo+128)
            pred,delta,dist=independent_forward_batched(meta,theta0,phi,x[lo:hi],None if epsilon is None else epsilon[lo:hi])
            numerator+=float(np.sum((pred-y[lo:hi,None])**2));denominator+=pred.size
            if not is_base and meta["mode"]!="C":
                bound=max(bound,float(np.max(np.abs(delta)-caps)))
            if meta["mode"]=="S0":
                means=max(means,float(np.max(np.abs(dist["mu"]))))
        row["selected_val_independent"]=numerator/denominator
        row["selected_val_abs_error"]=abs(row["selected_val_independent"]-row["selected_val_reference"])
        row["validation_numeric_items"]=denominator
        row["bound_excess"]=max(0.0,bound)
        row["S0_mean_abs_max"]=means
        if "caps" in cp:
            row["caps_abs_error"]=float(np.max(np.abs(caps-cp["caps"])))
        if is_base:
            row["initial_base_matches_theta0"]=bool(np.array_equal(theta0,initial))
            raw=data["raw_train"]
            xm=raw.mean(0);xs=raw.std(0)
            yt=_target(task,raw);ym=yt.mean();ys=yt.std()
            err=max(float(np.max(np.abs(xm-data["x_mean"]))),float(np.max(np.abs(xs-data["x_sd"]))),abs(float(ym-data["y_mean"])),abs(float(ys-data["y_sd"])))
            for name in ("train","val","iid","ood"):
                err=max(err,float(np.max(np.abs((data["raw_"+name]-xm)/xs-data["x_"+name]))),float(np.max(np.abs((_target(task,data["raw_"+name])-ym)/ys-data["y_"+name]))))
            row["normalization_target_error"]=err
            allraw=np.concatenate([data["raw_"+n] for n in ("train","val","iid","ood")])
            row["data_no_duplicates"]=len(np.unique(allraw,axis=0))==len(allraw)
            fingerprint=json.loads((folder/"data_fingerprints.json").read_text())
            row["data_fingerprints_match"]=all(_array_digest(value)==fingerprint[k] for k,value in data.items())

        metricfile=folder/(path.stem+"_metrics.json")
        row["full_evaluation_requested"]=bool(full_evaluation)
        if full_evaluation:
            if not metricfile.exists():
                row["evaluation_missing"]=True
            else:
                metrics=json.loads(metricfile.read_text())
                saved=dict(np.load(folder/(path.stem+"_evaluation.npz"),allow_pickle=False))
                evaluation_meta=meta.copy();evaluation_theta=theta0;evaluation_phi=phi
                if is_base:
                    evaluation_meta={**meta,"mode":"B","n_params":0,"layout":{}}
                    evaluation_theta=phi;evaluation_phi=np.empty(0)
                row["metric_checkpoint_hash_matches"]=metrics["checkpoint_sha256"]==hashlib.sha256(path.read_bytes()).hexdigest()
                row["metric_data_hash_matches"]=metrics["data_sha256"]==hashlib.sha256((folder/"data.npz").read_bytes()).hexdigest()
                cases=[("iid",data["x_iid"],data["y_iid"],60,{}),
                       ("ood",data["x_ood"],data["y_ood"],61,{})]
                if random:
                    perm=_known_rng(task,seed,71).permutation(len(data["x_iid"]))
                    cases.extend([
                        ("mean_weight",data["x_iid"],data["y_iid"],60,{"mean_only":True}),
                        ("input_shuffled",data["x_iid"],data["y_iid"],60,{"context":data["x_iid"][perm]}),
                        ("independent",data["x_iid"],data["y_iid"],60,{"independent":True}),
                    ])
                maxerror=0.;items=0
                for name,xx,yy,stream,kwargs in cases:
                    R=int(metrics[name+"_draws"])
                    result=_independent_evaluation(evaluation_meta,evaluation_theta,evaluation_phi,xx,yy,task,seed,stream,R,**kwargs)
                    errors=[abs(result["mse"]-metrics[name+"_mse"]),abs(result["mc_se"]-metrics[name+"_mc_se"])]
                    for key in ("loss","pred_mean","pred_variance","rep_means"):
                        errors.append(float(np.max(np.abs(result[key]-saved[name+"_"+key]),initial=0)))
                        items+=result[key].size
                    maxerror=max(maxerror,max(errors));row["bound_excess"]=max(row["bound_excess"],result["bound_excess"])
                    row[name+"_mse_independent"]=result["mse"]
                    row[name+"_max_error"]=max(errors)
                row["evaluation_numeric_items"]=items
                row["evaluation_max_error"]=maxerror
        booleans=[v for k,v in row.items() if isinstance(v,(bool,np.bool_)) and k not in ("full_evaluation_requested","evaluation_missing")]
        errors=[v for k,v in row.items() if k.endswith("error") and isinstance(v,float)]
        row["passed"]=bool(all(booleans) and max(errors,default=0)<1e-9 and row["bound_excess"]<1e-12 and row["S0_mean_abs_max"]==0 and not row.get("evaluation_missing",False))
        row["seconds"]=time.perf_counter()-start
        return row


def run_checkpoint_checks(results_dir,out_dir,workers=4,full_evaluation=False,expected=0):
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    paths=sorted(p for p in Path(results_dir).glob("*/*.npz") if p.name!="data.npz" and not p.name.endswith("_evaluation.npz"))
    start=time.perf_counter();rows=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        jobs=[executor.submit(_verify_checkpoint_job,(str(p),full_evaluation)) for p in paths]
        for future in concurrent.futures.as_completed(jobs):
            row=future.result();rows.append(row)
            print(json.dumps({"verified":len(rows),"total":len(paths),"task":row["task"],"seed":row["seed"],"model":row["model_id"],"passed":row["passed"],"validation_error":row["selected_val_abs_error"],"evaluation_error":row.get("evaluation_max_error")}),flush=True)
    rows.sort(key=lambda r:(r["task"],r["seed"],r["model_id"]))
    summary={"passed":bool(len(rows)>0 and all(r["passed"] for r in rows) and (not expected or len(rows)==expected)),
             "checkpoint_count":len(rows),"expected_checkpoints":expected or None,
             "full_evaluation":bool(full_evaluation),
             "validation_numeric_items":sum(r["validation_numeric_items"] for r in rows),
             "evaluation_numeric_items":sum(r.get("evaluation_numeric_items",0) for r in rows),
             "max_selected_val_abs_error":max((r["selected_val_abs_error"] for r in rows),default=0),
             "max_evaluation_error":max((r.get("evaluation_max_error",0) for r in rows),default=0),
             "failed_checkpoints":[r["task"]+"_"+str(r["seed"])+"/"+r["model_id"] for r in rows if not r["passed"]],
             "wall_seconds":time.perf_counter()-start,"workers":workers,
             "verifier_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "scope":"Independent reconstruction of every selected validation score; full stored evaluation arrays only when full_evaluation is true. No optimizer-trajectory replay."}
    name="checkpoint_verification_full" if full_evaluation else "checkpoint_verification_validation"
    (out/(name+".json")).write_text(json.dumps(summary,indent=2)+"\n")
    import csv
    keys=sorted(set().union(*(r.keys() for r in rows))) if rows else []
    with (out/(name+".csv")).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    print(json.dumps(summary,indent=2),flush=True)
    if not summary["passed"]:
        raise SystemExit(1)
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default=str(Path(__file__).parent/"checks"))
    parser.add_argument("--checkpoints",default=None)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--full-evaluation",action="store_true")
    parser.add_argument("--expected",type=int,default=0)
    args=parser.parse_args()
    if args.checkpoints:
        run_checkpoint_checks(args.checkpoints,args.out,args.workers,args.full_evaluation,args.expected)
    else:
        run_checks(args.out)
