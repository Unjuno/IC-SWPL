"""Reproducible development pilot; no confirmatory/LLM claims."""
from __future__ import annotations
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import argparse, concurrent.futures, hashlib, json, math, time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits, threadpool_info
from core import BaseSpec, PerturbationModel, base_init, base_forward

ROOT=Path(__file__).resolve().parent
TASKS=('quadratic','cubic','quartic','sine')
SEEDS=(100,101,102)
STEPS=4000
BATCH=64
SPEC=BaseSpec(2,16)

def rng(task,seed,stream,extra=0):
    return np.random.default_rng(np.random.SeedSequence([20261129,TASKS.index(task),seed,stream,extra]))

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def filehash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def target(task,u):
    if task=='sine': return np.sin(np.pi*u[:,0])*np.cos(np.pi*u[:,1])
    n={'quadratic':2,'cubic':3,'quartic':4}[task]
    return u[:,0]**n+.5*u[:,1]**n+.3*u[:,0]*u[:,1]

def dataset(task,seed):
    raw={}
    for name,n,code in [('train',1024,10),('val',1024,11),('iid',8192,12),('ood',4096,13)]:
        g=rng(task,seed,code)
        a=g.uniform(-1,1,(n,2))
        if name=='ood': a[:,0]=g.choice([-1.,1.],n)*g.uniform(1,1.5,n)
        raw[name]=a
    xm=raw['train'].mean(0); xs=raw['train'].std(0)
    yt=target(task,raw['train']); ym=yt.mean(); ys=yt.std()
    out={'x_mean':xm,'x_sd':xs,'y_mean':np.array(ym),'y_sd':np.array(ys)}
    for name,a in raw.items():
        out['raw_'+name]=a
        out['x_'+name]=(a-xm)/xs
        out['y_'+name]=(target(task,a)-ym)/ys
    allraw=np.concatenate(list(raw.values()))
    assert len(np.unique(allraw,axis=0))==len(allraw),'duplicate inputs'
    return out

def event(path,**kw):
    row={'utc_epoch':time.time(),**kw}
    with (path/'events.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)

def validation(model,p,x,y,eps):
    total=0.; num=0
    for lo in range(0,len(x),128):
        hi=lo+128
        pred=model.forward(p,x[lo:hi],None if eps is None else eps[lo:hi])
        if not np.isfinite(pred).all(): raise FloatingPointError('nonfinite validation prediction')
        total+=float(np.sum((pred-y[lo:hi,None])**2)); num+=pred.size
    return total/num

def fit(model,init,dat,task,seed,is_base=False,steps=STEPS):
    started=time.perf_counter()
    p=init.copy(); mom=np.zeros_like(p); vel=np.zeros_like(p)
    rm=rng(task,seed,40 if is_base else 41)
    rn=rng(task,seed,42)
    rv=rng(task,seed,43)
    epsv=rv.normal(size=(len(dat['x_val']),16,SPEC.P)) if model.mode in model.stochastic_modes else None
    bestloss=validation(model,p,dat['x_val'],dat['y_val'],epsv)
    best=p.copy(); bestm=mom.copy(); bestv=vel.copy(); beststep=0
    hist=[(0,np.nan,bestloss)]
    best_rng=json.dumps({'minibatch':rm.bit_generator.state,'noise':rn.bit_generator.state})
    for t in range(1,steps+1):
        idx=rm.choice(len(dat['x_train']),BATCH,replace=False)
        e=rn.normal(size=(BATCH,4,SPEC.P)) if model.mode in model.stochastic_modes else None
        loss,g=model.loss_grad(p,dat['x_train'][idx],dat['y_train'][idx],e)
        if not np.isfinite(loss) or not np.isfinite(g).all(): raise FloatingPointError((task,seed,model.mode,t))
        gn=np.linalg.norm(g)
        if gn>5.: g*=5./gn
        mom=.9*mom+.1*g; vel=.999*vel+.001*g*g
        lr=.0003+.5*(.003-.0003)*(1+math.cos(math.pi*(t-1)/max(steps-1,1)))
        p-=lr*(mom/(1-.9**t))/(np.sqrt(vel/(1-.999**t))+1e-8)
        if not np.isfinite(p).all(): raise FloatingPointError('nonfinite training parameters')
        if t%100==0 or t==steps:
            vl=validation(model,p,dat['x_val'],dat['y_val'],epsv)
            hist.append((t,loss,vl))
            if vl<bestloss:
                bestloss=vl; best=p.copy(); bestm=mom.copy(); bestv=vel.copy(); beststep=t
                best_rng=json.dumps({'minibatch':rm.bit_generator.state,'noise':rn.bit_generator.state})
    return dict(phi=best,final_phi=p,adam_m=mom,adam_v=vel,best_adam_m=bestm,best_adam_v=bestv,
                history=np.array(hist),best_step=np.array(beststep),best_val=np.array(bestloss),
                final_rng=np.array(json.dumps({'minibatch':rm.bit_generator.state,'noise':rn.bit_generator.state})),
                best_rng=np.array(best_rng),training_seconds=np.array(time.perf_counter()-started))

def ident(mode,cap=.1,init=.2):
    return f'{mode}_cap{cap:.2f}_init{init:.2f}'

def conditions(scope,task):
    out=[('S0',.1,.2,'primary'),('S',.1,.2,'primary'),('D',.1,.2,'primary')]
    if task in ('quartic','sine'): out += [('C',.1,.2,'controls'),('U',.1,.2,'controls')]
    if scope=='full-development':
        for cap in (.02,.5):
            out += [(m,cap,.2,'cap_sensitivity') for m in ('S0','S','D')]
        out += [('S0',.1,.8,'initialization_sensitivity'),('S',.1,.8,'initialization_sensitivity')]
    return out

def run_group(task,seed,scope):
    with threadpool_limits(limits=1):
        folder=ROOT/'results'/f'{task}_{seed}'; folder.mkdir(parents=True,exist_ok=True)
        data=dataset(task,seed)
        hashes={k:digest(v) for k,v in data.items()}
        datahash=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
        if (folder/'data.npz').exists():
            saved_data=dict(np.load(folder/'data.npz',allow_pickle=False))
            assert set(saved_data)==set(data),'stale dataset keys'
            assert all(digest(saved_data[k])==hashes[k] for k in data),'stale dataset values'
        else:
            np.savez_compressed(folder/'data.npz',**data)
        (folder/'data_fingerprints.json').write_text(json.dumps(hashes,indent=2))
        sh=filehash(ROOT/'core.py'); ph=filehash(ROOT/'EXECUTION_PROTOCOL.md'); dh=filehash(__file__)
        basefile=folder/'B.npz'
        if basefile.exists():
            b=np.load(basefile,allow_pickle=False)
            assert str(b['core_sha256'])==sh,'stale core for base'
            assert str(b['protocol_sha256'])==ph,'stale protocol for base'
            assert str(b['driver_sha256'])==dh,'stale driver for base'
            assert str(b['data_fingerprint_sha256'])==datahash,'stale data for base'
            theta=b['phi'].copy()
        else:
            initial=base_init(SPEC,rng(task,seed,20))
            model=PerturbationModel(SPEC,initial,'C')
            b=fit(model,initial,data,task,seed,True)
            theta=b['phi'].copy()
            np.savez_compressed(basefile,**b,theta0=initial,initial_phi=initial,mode=np.array('B'),
                                model_metadata=np.array(json.dumps(model.metadata())),core_sha256=np.array(sh),
                                protocol_sha256=np.array(ph),driver_sha256=np.array(dh),
                                data_fingerprint_sha256=np.array(datahash))
            event(folder,kind='fit_done',task=task,seed=seed,mode='B',cap=None,init=None,
                  best_val=float(b['best_val']),best_step=int(b['best_step']),seconds=float(b['training_seconds']))
        basehash=digest(theta)
        for mode,cap,amp,category in conditions(scope,task):
            out=folder/(ident(mode,cap,amp)+'.npz')
            if out.exists():
                c=np.load(out,allow_pickle=False)
                assert str(c['core_sha256'])==sh and str(c['protocol_sha256'])==ph,'stale checkpoint'
                assert str(c['driver_sha256'])==dh and str(c['data_fingerprint_sha256'])==datahash,'stale driver or data'
                continue
            model=PerturbationModel(SPEC,theta,mode,kappa=cap,init_scale=amp)
            init=model.init(rng(task,seed,21))
            frozen=digest(model.theta0)
            trained=fit(model,init,data,task,seed)
            assert digest(model.theta0)==frozen==basehash,'base mutation'
            np.savez_compressed(out,**trained,theta0=theta,initial_phi=init,caps=model.caps,
                                mode=np.array(mode),category=np.array(category),
                                model_metadata=np.array(json.dumps(model.metadata())),core_sha256=np.array(sh),
                                protocol_sha256=np.array(ph),driver_sha256=np.array(dh),
                                data_fingerprint_sha256=np.array(datahash),
                                frozen_hash=np.array(frozen),final_frozen_hash=np.array(digest(model.theta0)))
            event(folder,kind='fit_done',task=task,seed=seed,mode=mode,cap=cap,init=amp,category=category,
                  best_val=float(trained['best_val']),best_step=int(trained['best_step']),seconds=float(trained['training_seconds']))
        return {'task':task,'seed':seed,'models':len(conditions(scope,task))+1,'base_hash':basehash}

def load_model(path):
    c=np.load(path,allow_pickle=False)
    if str(c['mode'])=='B':
        model=PerturbationModel(SPEC,c['phi'],'B'); phi=model.init()
    else:
        md=json.loads(str(c['model_metadata']))
        model=PerturbationModel(SPEC,c['theta0'],md['mode'],md['kappa'],md['init_scale'],md['hgen'],md['hdet'])
        phi=c['phi'].copy()
    return model,phi,c

def evaluate(model,phi,x,y,task,seed,stream,reference_mse,context=None,independent=False,mean_only=False,max_draws=128):
    n=len(x); p=model.spec.P
    stochastic=model.mode in model.stochastic_modes and not mean_only
    sum_loss=np.zeros(n); sum_l2=np.zeros(n); sum_pred=np.zeros(n); sum_p2=np.zeros(n)
    rep_means=[]; total=0; mc_se=0.
    checkpoints=(8,16,32,64,128) if stochastic else (1,)
    for desired in checkpoints:
        desired=min(desired,max_draws) if stochastic else 1
        if desired<=total: continue
        while total<desired:
            r=min(8,desired-total) if stochastic else 1
            gens=[rng(task,seed,stream,total+j) for j in range(r)]
            losses_rep=np.zeros(r)
            for lo in range(0,n,128):
                hi=min(n,lo+128); xx=x[lo:hi]
                eps=np.stack([g.normal(size=(hi-lo,p)) for g in gens],axis=1) if stochastic else None
                yy=model.forward(phi,xx,eps,context=None if context is None else context[lo:hi],
                                 mean_only=mean_only,independent=independent)
                if not np.isfinite(yy).all(): raise FloatingPointError('nonfinite evaluation prediction')
                ell=(yy-y[lo:hi,None])**2
                sum_loss[lo:hi]+=ell.sum(1); sum_l2[lo:hi]+=(ell*ell).sum(1)
                sum_pred[lo:hi]+=yy.sum(1); sum_p2[lo:hi]+=(yy*yy).sum(1)
                losses_rep+=ell.sum(0)
            rep_means.extend((losses_rep/n).tolist()); total+=r
        if total>1: mc_se=float(np.std(rep_means,ddof=1)/np.sqrt(total))
        if (not stochastic) or mc_se<=.1*max(.05*reference_mse,1e-4) or total>=max_draws: break
    perloss=sum_loss/total
    predvar=np.maximum(sum_p2/total-(sum_pred/total)**2,0.)
    return {'mse':float(perloss.mean()),'mc_se':mc_se,'draws':total,
            'mc_precision_ok':bool(mc_se<=.1*max(.05*reference_mse,1e-4)),
            'input_se':float(perloss.std(ddof=1)/np.sqrt(n)),
            'per_input_median_loss':float(np.median(perloss)),
            'per_input_p95_loss':float(np.quantile(perloss,.95)),
            'prediction_variance_mean':float(predvar.mean()),
            'ensemble_diagnostic_mse':float(np.mean((sum_pred/total-y)**2)),
            'mse_decomposition_error':float(abs(perloss.mean()-np.mean((sum_pred/total-y)**2)-predvar.mean())),
            '_loss':perloss,'_pred_mean':sum_pred/total,'_pred_variance':predvar,
            '_rep_means':np.array(rep_means)}

def diagnostics(model,phi,x,task,seed):
    if model.mode not in model.stochastic_modes: return {}
    xx=x[:256]; e=rng(task,seed,80).normal(size=(len(xx),32,SPEC.P))
    pred,a=model.forward(phi,xx,e,return_aux=True)
    noise_delta=a['delta']-a['mu'][:,None,:]
    result={'mean_shift_rms':float(np.sqrt(np.mean(a['mu']**2))),
            'conditional_noise_rms_about_true_mean':float(np.sqrt(np.mean(noise_delta**2))),
            'amplitude_rms':float(np.sqrt(np.mean(a['s']**2))),
            'actual_delta_rms':float(np.sqrt(np.mean(a['delta']**2))),
            'base_rms':float(np.sqrt(np.mean(model.theta0**2))),
            'max_bound_violation':float(max(0.,np.max(np.abs(a['delta'])-model.caps))),
            'near_boundary_fraction':float(np.mean(np.abs(a['delta'])>=.99*model.caps)),
            'noise_rms_over_base_rms':float(np.sqrt(np.mean(noise_delta**2)/np.mean(model.theta0**2))),
            'mean_shift_rms_over_base_rms':float(np.sqrt(np.mean(a['mu']**2)/np.mean(model.theta0**2))),
            'context_mean_sd_rms':float(np.sqrt(np.mean(np.var(a['mu'],axis=0)))),
            'context_amplitude_sd_rms':float(np.sqrt(np.mean(np.var(a['s'],axis=0))))}
    return result

def evaluate_group(task,seed):
    with threadpool_limits(limits=1):
        folder=ROOT/'results'/f'{task}_{seed}'
        data=dict(np.load(folder/'data.npz',allow_pickle=False))
        theta=np.load(folder/'B.npz',allow_pickle=False)['phi']
        b_i=float(np.mean((base_forward(SPEC,theta,data['x_iid'])-data['y_iid'])**2))
        b_o=float(np.mean((base_forward(SPEC,theta,data['x_ood'])-data['y_ood'])**2))
        permutation=rng(task,seed,71).permutation(len(data['x_iid']))
        records=[]
        for cp in sorted(folder.glob('*.npz')):
            if cp.name=='data.npz' or cp.name.endswith('_evaluation.npz'): continue
            model,phi,c=load_model(cp)
            meta=model.metadata()
            record={'task':task,'seed':seed,'model_id':cp.stem,'mode':model.mode,'kappa':model.kappa,
                    'init_scale':model.init_scale,'category':str(c['category']) if 'category' in c else 'base',
                    'trainable_params':model.n_params if model.mode!='B' else SPEC.P,
                    'stored_params':model.n_params+(SPEC.P if model.mode not in ('B','C') else 0) if model.mode!='B' else SPEC.P,
                    'best_step':int(c['best_step']),'val_mse':float(c['best_val']),
                    'training_seconds':float(c['training_seconds']), 'data_sha256':filehash(folder/'data.npz'),
                    'checkpoint_sha256':filehash(cp)}
            arrays={}
            for split,stream,ref in [('iid',60,b_i),('ood',61,b_o)]:
                e=evaluate(model,phi,data['x_'+split],data['y_'+split],task,seed,stream,ref)
                for k,v in e.items():
                    if k.startswith('_'): arrays[split+k]=v
                    else: record[split+'_'+k]=v
            if model.mode in model.stochastic_modes:
                for name,kwargs in [('mean_weight',{'mean_only':True}),
                                    ('input_shuffled',{'context':data['x_iid'][permutation]}),
                                    ('independent',{'independent':True})]:
                    e=evaluate(model,phi,data['x_iid'],data['y_iid'],task,seed,60,b_i,**kwargs)
                    for k,v in e.items():
                        if k.startswith('_'): arrays[name+k]=v
                        elif k in ('mse','mc_se','draws','mc_precision_ok'): record[name+'_'+k]=v
                record.update(diagnostics(model,phi,data['x_iid'],task,seed))
            np.savez_compressed(folder/(cp.stem+'_evaluation.npz'),**arrays)
            (folder/(cp.stem+'_metrics.json')).write_text(json.dumps(record,indent=2))
            records.append(record)
        (folder/'metrics.json').write_text(json.dumps(records,indent=2))
        event(folder,kind='evaluation_done',task=task,seed=seed,records=len(records))
        return records

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['train','evaluate'])
    ap.add_argument('--scope',choices=['primary','full-development'],default='primary')
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--tasks',nargs='+',choices=TASKS,default=list(TASKS))
    ap.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS))
    args=ap.parse_args()
    if args.action=='train':
        verify=ROOT/'verification_implementation.json'
        if not verify.exists(): raise RuntimeError('Independent implementation acceptance file absent')
        verdict=json.loads(verify.read_text())
        if not verdict.get('passed',False): raise RuntimeError('Independent acceptance gate did not pass')
        if verdict.get('core_sha256')!=filehash(ROOT/'core.py'): raise RuntimeError('Acceptance refers to different core')
    start=time.perf_counter(); jobs=[]; results=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for task in args.tasks:
            for seed in args.seeds:
                jobs.append(ex.submit(run_group,task,seed,args.scope) if args.action=='train' else ex.submit(evaluate_group,task,seed))
        for future in concurrent.futures.as_completed(jobs): results.append(future.result())
    summary={'action':args.action,'scope':args.scope,'tasks':args.tasks,'seeds':args.seeds,'workers':args.workers,
             'wall_seconds':time.perf_counter()-start,'core_sha256':filehash(ROOT/'core.py'),
             'protocol_sha256':filehash(ROOT/'EXECUTION_PROTOCOL.md'),'driver_sha256':filehash(__file__)}
    if args.action=='evaluate':
        records=[row for group in results for row in group]
        import pandas as pd
        pd.DataFrame(records).to_csv(ROOT/'all_results.csv',index=False)
        summary['records']=len(records)
    else: summary['trajectories']=sum(x['models'] for x in results)
    (ROOT/f'{args.action}_{args.scope}_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)

if __name__=='__main__': main()
