#!/usr/bin/env python3
"""Pre-specified absolute-bound follow-up; exact expected one-draw risk."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import argparse, hashlib, json, platform, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import scipy
import pandas as pd
from scipy.special import expit
import phase2_core as core

HERE=Path(__file__).resolve().parent
TASKS=['smooth2','switch2']
WIDTHS=[8,32,128,512]
ABS_CAPS=[.02,.05,.1]

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def make_data(task,seed):
    # Reconstruct standardization from the exact prior training draw.
    idx=TASKS.index(task)
    rg=np.random.default_rng(np.random.SeedSequence([741,seed,idx]))
    train_raw=rg.uniform(-1,1,(256,2)); val_raw=rg.uniform(-1,1,(512,2))
    yp=core.target(task,train_raw)
    xm,xs,ym,ys=train_raw.mean(0),train_raw.std(0),yp.mean(),yp.std()
    raw={'train':train_raw,'val':val_raw}
    raw['probe']=np.random.default_rng(np.random.SeedSequence([20261128,3,seed,idx,0])).uniform(-1,1,(8192,2))
    rg=np.random.default_rng(np.random.SeedSequence([20261128,3,seed,idx,1]))
    xo=rg.uniform(-1,1,(4096,2));xo[:,0]=rg.choice([-1,1],len(xo))*rg.uniform(1,1.5,len(xo));raw['probe_ood']=xo
    assert np.unique(np.concatenate(list(raw.values())),axis=0).shape[0]==sum(map(len,raw.values()))
    dd={name:(np.column_stack(((x-xm)/xs,np.ones(len(x)))),(core.target(task,x)-ym)/ys) for name,x in raw.items()}
    return dd,{name:dict(raw_sha256=digest(x),x_sha256=digest(dd[name][0]),y_sha256=digest(dd[name][1]),n=len(x)) for name,x in raw.items()}

def fit_budget(P,train,valid,max_steps,seed,projection=None):
    P=[a.copy() for a in P];M=[np.zeros_like(a) for a in P];V=[np.zeros_like(a) for a in P]
    rg=np.random.default_rng(seed);best=np.inf;chosen=None;beststep=0;history=[];snapshots={};start=time.perf_counter()
    for i in range(max_steps+1):
        if i%100==0:
            loss=float(valid(P));assert np.isfinite(loss)
            history.append([i,loss])
            if loss<best:best=loss;chosen=[a.copy() for a in P];beststep=i
        if i in (600,2400):
            snapshots[i]={'P':[a.copy() for a in chosen],'best_step':beststep,'val_mse':best,'seconds':time.perf_counter()-start}
        if i==max_steps:break
        ids=rg.choice(256,64,replace=False);_,G=train(P,ids)
        norm=np.sqrt(sum(np.sum(g*g) for g in G));assert np.isfinite(norm)
        G=[g*min(1,5/max(norm,1e-15)) for g in G]
        lr=.001+.009*(1+np.cos(np.pi*(i%600)/600))/2
        for j,g in enumerate(G):
            M[j]=.9*M[j]+.1*g;V[j]=.999*V[j]+.001*g*g
            P[j]-=lr*(M[j]/(1-.9**(i+1)))/(np.sqrt(V[j]/(1-.999**(i+1)))+1e-8)
        if projection is not None:P=projection(P)
    return snapshots,dict(P=P,M=M,V=V,rng=json.dumps(rg.bit_generator.state),history=np.array(history),steps=max_steps)

def evaluate(X,y,base,P,rho,mode,k,seed,diagnostics=False):
    B,v,b=base;n=len(X);ref=float(np.sqrt(np.mean(B*B)))
    if mode in ('base','continue','resid'):
        pred=np.empty(n)
        for first in range(0,n,256):
            xx=X[first:first+256]
            if mode=='continue':pred[first:first+len(xx)]=np.tanh(xx@P[0].T)@P[1]+P[2][0]
            else:
                a=np.tanh(xx@B.T)@v+b[0]
                if mode=='resid':a+=np.tanh(xx@P[0].T)@P[1]+P[2][0]
                pred[first:first+len(xx)]=a
        losses=(pred-y)**2
        return {'mse':float(losses.mean()),'success':float(np.mean(losses<=.25))},losses,None
    U,C=P;S,Z=core.sign_table(k);m=B.shape[0]
    p=expit((X if mode!='uncond' else X[:,-1:])@C.T)
    probs=np.prod(p[:,None,:]*Z+(1-p[:,None,:])*(1-Z),axis=-1)
    outs=np.empty((n,len(S)));meanw=np.empty(n);mapout=np.empty(n);center=np.empty(n)
    break_variance=np.zeros(n);boxloss=np.empty(n);lowerloss=np.empty(n)
    half=np.abs(U).sum(0)*rho
    for first in range(0,n,256):
        sl=slice(first,first+256);xx=X[sl];pp=p[sl];pr=probs[sl];pre=xx@B.T
        d=(xx@U.reshape(k*m,3).T).reshape(-1,k,m)*rho
        h=np.tanh(pre[:,None,:]+np.einsum('sk,bkm->bsm',S,d,optimize=False))
        outs[sl]=h@v+b[0]
        meanw[sl]=np.tanh(pre+(d*(2*pp-1)[:,:,None]).sum(1))@v+b[0]
        mapout[sl]=np.tanh(pre+(d*np.where(pp>=.5,1.,-1.)[:,:,None]).sum(1))@v+b[0]
        center[sl]=np.tanh(pre)@v+b[0]
        if diagnostics:
            mh=(pr[:,:,None]*h).sum(1);vh=(pr[:,:,None]*(h-mh[:,None,:])**2).sum(1)
            break_variance[sl]=vh@(v*v)
        dist=rho*np.abs(xx).sum(1)[:,None];lo=np.tanh(pre-dist);hi=np.tanh(pre+dist)
        fl=np.where(v>=0,lo,hi)@v+b[0];fu=np.where(v>=0,hi,lo)@v+b[0]
        boxloss[sl]=np.maximum(np.maximum(fl-y[sl],y[sl]-fu),0)**2
        bound=np.minimum(np.abs(xx)@half.T,2.)@np.abs(v)
        lowerloss[sl]=np.maximum(np.abs(center[sl]-y[sl])-bound,0)**2
    e2=(outs-y[:,None])**2;expected=(probs*e2).sum(1)
    ensemble=(probs*outs).sum(1);variance=(probs*(outs-ensemble[:,None])**2).sum(1)
    rg=np.random.default_rng(seed+867)
    if mode=='det':actual=meanw
    else:
        index=(rg.random(p.shape)<p)@2**np.arange(k-1,-1,-1)
        actual=outs[np.arange(n),index]
    loss=(meanw-y)**2 if mode=='det' else expected
    noise2=np.sum((4*p*(1-p)).mean(0)[:,None,None]*(U*rho)**2,axis=0)
    out={'mse':loss.mean(),'center':np.mean((center-y)**2),'meanweight':np.mean((meanw-y)**2),
         'map':np.mean((mapout-y)**2),'oracle':e2.min(1).mean(),'ensemble_mse':np.mean((ensemble-y)**2),
         'output_variance':variance.mean(),'one_draw':np.mean((actual-y)**2),
         'success':np.mean((meanw-y)**2<=.25) if mode=='det' else (probs*(e2<=.25)).sum(1).mean(),
         'half_rms_ratio':np.sqrt(np.mean(half**2))/ref,'half_max_ratio':half.max()/ref,
         'noise_sd_ratio':np.sqrt(noise2.mean())/ref,'p_input_sd':np.sqrt(np.mean(p.var(0))),
         'p_certainty':np.abs(2*p-1).mean(),'lower_bound':lowerloss.mean(),'box_oracle_mse':boxloss.mean(),
         'coordinate_saturation_fraction':np.mean(np.abs(U).sum(0)>=1-1e-6),
         'mean_abs_weight_shift_ratio':float(np.sqrt(np.mean(np.einsum('bk,kmq->bmq',2*p-1,U*rho)**2))/ref) if n<=512 else np.nan}
    if diagnostics and mode!='det':
        ps=probs[rg.permutation(n)];out['shuffle']=(ps*e2).sum(1).mean()
        out['break_units']=np.mean((ensemble-y)**2+break_variance)
    assert np.max(np.abs(probs.sum(1)-1))<1e-12
    assert np.max(np.abs(expected-((ensemble-y)**2+variance)))<1e-9
    assert np.all(loss>=boxloss-1e-10)
    return {a:float(b) for a,b in out.items() if np.isfinite(b)},loss,(mapout-y)**2

def model_key(method,k,cap_mode,cap,budget):
    return f'{method}_k{k}_{cap_mode}_{cap:g}_b{budget}'

def run_group(job):
    task,width,seed,root=job;root=Path(root);dest=root/'groups'/f'{task}_w{width}_s{seed}.npz'
    if dest.exists():
        with np.load(dest) as z:return json.loads(str(z['rows']))
    source=root/'phase2_inputs/groups'/dest.name;z=np.load(source)
    prior=json.loads(str(z['rows']));base=[z[f'base_{i}'].copy() for i in range(3)]
    before=[digest(a) for a in base];dd,fingerprints=make_data(task,seed);X,y=dd['train'];Xv,yv=dd['val']
    ref=float(np.sqrt(np.mean(base[0]**2)));basecount=sum(a.size for a in base)
    states={f'base_{i}':a for i,a in enumerate(base)};states['fingerprints']=np.array(json.dumps(fingerprints))
    states['base_hashes']=np.array(before);states['base_history']=z['base_history'].copy()
    rows=[];checks=[];ps=np.random.SeedSequence([1118,seed,TASKS.index(task),1])
    def add(method,k,capmode,cap,rho,budget,P,beststep,origin,seconds=0.,initial_sd=np.nan):
        key=model_key(method,k,capmode,cap,budget)
        params=base if method=='base' else P
        stored=(sum(a.size for a in params) if method in ('base','continue') else basecount+sum(a.size for a in params))
        row=dict(task=task,width=width,seed=seed,method=method,rank=k,cap_mode=capmode,cap=cap,rho=rho,budget=budget,
                 model_key=key,best_step=int(beststep),origin=origin,stored_params=stored,
                 trainable_params=0 if method=='base' else sum(a.size for a in P),seconds=seconds,base_rms=ref,
                 initial_noise_sd_ratio=initial_sd)
        if method in ('cond','det','uncond'):
            row['bound_violation']=max(0.,float(np.abs(P[0]).sum(0).max()-1))
            assert row['bound_violation']<1e-12
        for split,(xx,yy) in dd.items():
            if split=='train':continue
            metrics,losses,maploss=evaluate(xx,yy,base,P,rho,method,k,seed,diagnostics=split=='probe')
            row.update({f'{split}_{name}':value for name,value in metrics.items()})
            if split=='probe':
                states[key+'__probe_loss']=losses
                if maploss is not None and method!='det':states[key+'__probe_map_loss']=maploss
        if method!='base':states.update({key+f'__{i}':a for i,a in enumerate(P)})
        rows.append(row)
        return row
    # Archived controls: reevaluated, not newly fitted or counted as fresh trajectories.
    for old in prior:
        meth=old['method']
        if meth=='base':add('base',0,'none',0.,0.,0,None,old['best_step'],'phase2_archive')
        elif meth in ('continue','resid') and width!=512:
            P=[z[f'{meth}_{i}'].copy() for i in range(3)]
            add(meth,2 if meth=='resid' else 0,'none',0.,0.,600,P,old['best_step'],'phase2_archive')
        elif meth in ('cond','det','uncond') and old['cap']==.1 and old['rank']==2:
            pkey=f'k2_0.1_{meth}';P=[z[pkey+'_U'].copy(),z[pkey+'_C'].copy()]
            add(meth,2,'relative',.1,.1*ref,600,P,old['best_step'],'phase2_archive')
    configs=[(2,cap,mode) for cap in ABS_CAPS for mode in ('cond','det')]+[(2,.05,'uncond')]
    if width in (32,512):configs += [(k,.05,mode) for k in (1,4) for mode in ('cond','det')]
    off=X@base[0].T;offv=Xv@base[0].T
    for k,rho,mode in configs:
        S,Z=core.sign_table(k);rg=np.random.default_rng(np.random.SeedSequence([616,seed,width,3,k]))
        U=core.project(rg.normal(0,.1/k,(k,width,3)));C=np.zeros((k,1 if mode=='uncond' else 3))
        init_sd=float(np.sqrt(np.mean(np.sum((rho*U)**2,axis=0)))/ref)
        steps=2400 if width==512 and rho==.05 else 600
        snapshots,last=fit_budget([U,C],lambda P,i:core.conditional(X[i],y[i],base,P,rho,mode,S,Z,True,off[i]),
            lambda P:core.conditional(Xv,yv,base,P,rho,mode,S,Z,False,offv)[0],steps,ps,
            lambda P:[core.project(P[0]),np.clip(P[1],-12,12)])
        for budget,snap in snapshots.items():
            row=add(mode,k,'absolute',rho,rho,budget,snap['P'],snap['best_step'],'phase3_new',snap['seconds'],init_sd)
            assert abs(row['val_mse']-snap['val_mse'])<1e-10
        save_last(states,model_key(mode,k,'absolute',rho,0),last)
    residual_ranks=([1,4] if width==32 else [1,2,4] if width==512 else [])
    control_configs=[('resid',k) for k in residual_ranks]+([('continue',0)] if width==512 else [])
    for mode,k in control_configs:
        if mode=='continue':
            P=base;train=lambda p,i:core.fixed(X[i],y[i],p,True,1e-4);valid=lambda p:core.fixed(Xv,yv,p)[0]
        else:
            rw=round((k*width*3+k*3-1)/4);P=core.init(seed+1234,rw);P[1][:]=0
            offset=core.fixed(X,y,base)[1];offsetv=core.fixed(Xv,yv,base)[1]
            train=lambda p,i:core.fixed(X[i],y[i],p,True,offset=offset[i]);valid=lambda p:core.fixed(Xv,yv,p,offset=offsetv)[0]
        snapshots,last=fit_budget(P,train,valid,2400 if width==512 else 600,ps)
        for budget,snap in snapshots.items():
            row=add(mode,k,'none',0.,0.,budget,snap['P'],snap['best_step'],'phase3_reproduction' if mode=='continue' or k==2 else 'phase3_new',snap['seconds'])
            assert abs(row['val_mse']-snap['val_mse'])<1e-10
            if budget==600 and (mode=='continue' or k==2):
                err=max(float(np.max(np.abs(a-z[f'{mode}_{i}']))) for i,a in enumerate(snap['P']))
                checks.append(dict(task=task,width=width,seed=seed,method=mode,max_parameter_error=err))
                assert err<1e-9,checks[-1]
        save_last(states,model_key(mode,k,'none',0.,0),last)
    assert before==[digest(a) for a in base]
    assert len(set(r['model_key'] for r in rows))==len(rows)
    states['rows']=np.array(json.dumps(rows));states['reproduction_checks']=np.array(json.dumps(checks))
    # Atomic checkpoint so interruption cannot masquerade as a complete group.
    temp=dest.with_suffix('.partial.npz');np.savez_compressed(temp,**states);os.replace(temp,dest)
    return rows

def save_last(states,key,last):
    for tag in ('P','M','V'):
        for i,a in enumerate(last[tag]):states[f'{key}__last_{tag}_{i}']=a
    states[key+'__history']=last['history'];states[key+'__rng']=np.array(last['rng']);states[key+'__last_step']=np.array(last['steps'])

def environment(workers):
    from threadpoolctl import threadpool_info
    cpu=Path('/proc/cpuinfo').read_text() if Path('/proc/cpuinfo').exists() else ''
    vals={}
    for line in cpu.splitlines():
        if ':' in line:
            a,b=line.split(':',1)
            if a.strip() in ('model name','cpu MHz') and a.strip() not in vals:vals[a.strip()]=b.strip()
    return dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,platform=platform.platform(),
                cpu=vals,clock_fixed=False,logical_cpus=os.cpu_count(),workers=workers,batch=64,dtype='float64',
                blas=threadpool_info(),protocol_sha256=hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default=str(HERE));ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--checks-only',action='store_true');a=ap.parse_args();root=Path(a.out);(root/'groups').mkdir(exist_ok=True,parents=True)
    checks=core.checks();(root/'gradient_checks.json').write_text(json.dumps(checks,indent=2));print('gradient_checks',checks,flush=True)
    if a.checks_only:return
    (root/'environment.json').write_text(json.dumps(environment(a.workers),indent=2))
    jobs=[(t,w,s,str(root)) for t in TASKS for w in WIDTHS for s in range(5)]
    np.random.default_rng(318).shuffle(jobs);rows=[];start=time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(run_group,j) for j in jobs]
        for i,job in enumerate(as_completed(futures),1):
            new=job.result();rows.extend(new);pd.DataFrame(rows).sort_values(['task','width','seed','method','rank','cap_mode','cap','budget']).to_csv(root/'all_results.csv',index=False)
            print(f'{i}/40 groups; {len(rows)}/750 selected-model records; elapsed={time.time()-start:.1f}s; last={new[0]["task"]}/w{new[0]["width"]}/seed{new[0]["seed"]}',flush=True)
    assert len(rows)==750,len(rows)
    (root/'run_summary.json').write_text(json.dumps({'groups':40,'new_trajectories':420,'new_selected_checkpoints':530,'archived_reference_evaluations':220,'rows':len(rows),'wall_seconds_including_evaluation_and_save':time.time()-start},indent=2))
    print('DONE',time.time()-start,flush=True)

if __name__=='__main__':main()
