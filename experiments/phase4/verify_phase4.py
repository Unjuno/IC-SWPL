"""Independent evaluation: no imports from the trainer. Compare archive and stored arrays."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np, itertools, json, zipfile, io, hashlib, argparse
from pathlib import Path
from scipy.special import expit
from threadpoolctl import threadpool_limits
threadpool_limits(1)
ROOT=Path(__file__).resolve().parent
KEY='cond_k4_absolute_0.05_b2400'
def verify(root,archive):
 maxerr=0.;n=0;oldmax=0.;groups=0;models=0;bound=0.;pmax=0.;histories=0;fixed=0
 def check(a,b):
  nonlocal maxerr,n
  a,b=np.asarray(a),np.asarray(b);assert a.shape==b.shape,(a.shape,b.shape)
  err=float(np.max(np.abs(a-b)));assert np.isfinite(err) and err<=1e-9,err;maxerr=max(maxerr,err);n+=a.size
 with zipfile.ZipFile(archive) as f:
  for t,task in enumerate(('smooth2','switch2')):
   for seed in range(5):
    with np.load(root/'groups'/f'{task}_s{seed}.npz',allow_pickle=False) as z, np.load(io.BytesIO(f.read(f'experiments/phase3/groups/{task}_w512_s{seed}.npz')),allow_pickle=False) as src:
     base=[z[f'base_{i}'] for i in range(3)];B,v,b=base;U=z['U'];C=z['old_C'];cont=[z[f'continue_{i}'] for i in range(3)];src_arrays=[*[src[f'base_{i}'] for i in range(3)],src[KEY+'__0'],src[KEY+'__1'],*[src[f'continue_k0_none_0_b2400__{i}'] for i in range(3)]]
     for a,c in zip([*base,U,C,*cont],src_arrays):assert np.array_equal(a,c);fixed+=1
     assert list(z['source_hashes'])==[hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for a in [*base,U,C,*cont]]
     signs=np.array(list(itertools.product((-1.,1.),repeat=4)));W=np.array([B+.05*np.sum(s[:,None,None]*U,axis=0) for s in signs]);bv=float(np.max(np.abs(W-B))-0.05);bound=max(bound,bv);assert bv<1e-12
     r=np.random.default_rng(np.random.SeedSequence([741,seed,t]));tr=r.uniform(-1,1,(256,2));va=r.uniform(-1,1,(512,2));p3=np.random.default_rng(np.random.SeedSequence([20261128,3,seed,t,0])).uniform(-1,1,(8192,2));pr=np.random.default_rng(np.random.SeedSequence([20261128,4,seed,t,0])).uniform(-1,1,(8192,2));r=np.random.default_rng(np.random.SeedSequence([20261128,4,seed,t,1]));ood=r.uniform(-1,1,(4096,2));ood[:,0]=r.choice([-1,1],len(ood))*r.uniform(1,1.5,len(ood))
     def target(a):
      x,y=a[:,0],a[:,1];return np.sin(np.pi*x)*np.cos(np.pi*y)+.3*x*y+.2*x*x if t==0 else np.where(y>=0,np.cos(2*np.pi*x)+.35*x,np.sin(np.pi*x)-.35*x)
     tr_y=target(tr);rows=json.loads(str(z['rows']));assert len(rows)==10 and len({a['method'] for a in rows})==10
     for split,raw in [('train',tr),('val',va),('old_probe',p3),('iid',pr),('ood',ood)]:
      x=np.column_stack(((raw-tr.mean(0))/tr.std(0),np.ones(len(raw))));y=(target(raw)-tr_y.mean())/tr_y.std();o=np.column_stack([np.tanh(x@w.T)@v+b[0] for w in W]);L=(o-y[:,None])**2
      if split=='old_probe':
       p=expit(x@C.T);p=np.prod(np.where(signs[None,:,:]>0,p[:,None,:],1-p[:,None,:]),axis=2);expected=(p*L).sum(1);mp=L[np.arange(len(x)),p.argmax(1)];check(expected,src[KEY+'__probe_loss']);check(mp,src[KEY+'__probe_map_loss']);oldmax=max(oldmax,float(np.max(np.abs(expected-src[KEY+'__probe_loss']))),float(np.max(np.abs(mp-src[KEY+'__probe_map_loss']))));continue
      check(L.min(1),z[split+'_oracle']);check((np.tanh(x@B.T)@v+b[0]-y)**2,z[split+'_base']);check((np.tanh(x@cont[0].T)@cont[1]+cont[2][0]-y)**2,z[split+'_continue'])
      for row in rows:
       m=row['method'];P0=z[m+'_P0'];a=x@P0
       if row['hidden']:a=np.column_stack((np.tanh(a),np.ones(len(x))))@z[m+'_P1']
       if row['kind']=='factor':
        pp=expit(a*row['invtemp']);p=np.prod(np.where(signs[None,:,:]>0,pp[:,None,:],1-pp[:,None,:]),axis=2)
        # State mode, with ties resolved to lowest index, as in trainer.
        idx=(a>0)@2**np.arange(3,-1,-1)
       else:
        if row['objective']=='cost':a=-10*a
        a=a*row['invtemp'];p=np.exp(a-a.max(1,keepdims=True));p/=p.sum(1,keepdims=True);idx=a.argmax(1)
       # Allow numerical tie differences only if the trainer's chosen loss is the same.
       pe=float(np.max(np.abs(p.sum(1)-1)));pmax=max(pmax,pe);assert pe<1e-12
       mean=(p*o).sum(1);var=(p*(o-mean[:,None])**2).sum(1);risk=(p*L).sum(1);mp=L[np.arange(len(x)),idx];check(risk,z[f'{m}_{split}_mse']);check(mp,z[f'{m}_{split}_map'])
       vals={'mse':risk.mean(),'map':mp.mean(),'oracle':L.min(1).mean(),'ensemble':np.mean((mean-y)**2),'variance':var.mean(),'entropy':-(p*np.log(np.maximum(p,1e-300))).sum(1).mean(),'oracle_accuracy':np.mean(idx==L.argmin(1))}
       for k,value in vals.items():check(value,row[split+'_'+k])
       check(row[split+'_base'],z[split+'_base'].mean());check(row[split+'_continue'],z[split+'_continue'].mean());check(risk,(mean-y)**2+var)
       if split=='val':
        h=z[m+'_history'];i=np.argmin(h[:,1]);check(h[i,1],risk.mean());assert row['invtemp']==h[i,0] if m=='temperature' else row['step']==h[i,0];histories+=1
     groups+=1;models+=len(rows)
     print(task,seed,'verified',flush=True)
 result=dict(groups=groups,models=models,numeric_items=n,max_abs_error=maxerr,old_probe_max_error=oldmax,frozen_array_comparisons=fixed,history_checks=histories,max_bound_violation=max(0.,bound),max_probability_error=pmax,tolerance=1e-9,complete=groups==10 and models==100)
 (root/'verification.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--out',type=Path,default=ROOT);a=p.parse_args();verify(a.out,a.archive)
