import os
for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[n]='1'
import numpy as np
from scipy.special import softmax, logsumexp
import json, hashlib, zipfile, io, itertools, argparse, time, sys, platform, csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
HERE=Path(__file__).resolve().parent
TASKS=('smooth2','switch2'); KEY='cond_k4_absolute_0.05_b2400'; BITS=np.array(list(itertools.product([0.,1.],repeat=4))); SIGNS=2*BITS-1
ARMS=[('warm_linear','factor',0,'risk'),('cold_linear','factor',0,'risk'),('factor32','factor',32,'risk'),('factor88','factor',88,'risk'),('cat_linear','cat',0,'risk'),('cat32','cat',32,'risk'),('cost32','cat',32,'cost'),('ce32','cat',32,'ce')]
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def target(task,x):
 u,v=x.T
 return np.sin(np.pi*u)*np.cos(np.pi*v)+.3*u*v+.2*u*u if task=='smooth2' else np.where(v>=0,np.cos(2*np.pi*u)+.35*u,np.sin(np.pi*u)-.35*u)
def data(task,seed):
 ti=TASKS.index(task); r=np.random.default_rng(np.random.SeedSequence([741,seed,ti])); raw={'train':r.uniform(-1,1,(256,2)),'val':r.uniform(-1,1,(512,2))}
 raw['old_probe']=np.random.default_rng(np.random.SeedSequence([20261128,3,seed,ti,0])).uniform(-1,1,(8192,2))
 raw['iid']=np.random.default_rng(np.random.SeedSequence([20261128,4,seed,ti,0])).uniform(-1,1,(8192,2))
 r=np.random.default_rng(np.random.SeedSequence([20261128,4,seed,ti,1])); a=r.uniform(-1,1,(4096,2));a[:,0]=r.choice([-1,1],len(a))*r.uniform(1,1.5,len(a));raw['ood']=a
 assert len(np.unique(np.concatenate(list(raw.values())),axis=0))==sum(map(len,raw.values()))
 tr=raw['train']; y=target(task,tr); xm,xs,ym,ys=tr.mean(0),tr.std(0),y.mean(),y.std()
 return {k:(np.column_stack(((x-xm)/xs,np.ones(len(x)))),(target(task,x)-ym)/ys) for k,x in raw.items()}
def forward(x,P):return np.tanh(x@P[0].T)@P[1]+P[2][0]
def outputs(x,base,U):
 o=np.empty((len(x),16))
 for start in range(0,len(x),256):
  xx=x[start:start+256];d=(xx@U.reshape(-1,3).T).reshape(-1,4,512)*.05;pre=xx@base[0].T
  for j,s in enumerate(SIGNS):o[start:start+len(xx),j]=np.tanh(pre+np.einsum('k,nkm->nm',s,d))@base[1]+base[2][0]
 return o
def init(kind,h,seed,task,warm=None):
 n=4 if kind=='factor' else 16
 if not h:return [np.zeros((3,n)) if warm is None else warm.T.copy()]
 rng=np.random.default_rng(np.random.SeedSequence([84201,seed,TASKS.index(task),h])); w=rng.normal(0,np.sqrt(2/(2+h)),(3,h)); w[-1]=0
 return [w,np.zeros((h+1,n))]
def logits(x,P):
 if len(P)==1:return x@P[0],x
 h=np.tanh(x@P[0]); z=np.column_stack((h,np.ones(len(h))));return z@P[1],z
def probs(x,P,kind,obj='risk',invtemp=1.):
 a,_=logits(x,P); z=a@BITS.T if kind=='factor' else a
 if obj=='cost':z=-z/.1
 return softmax(z*invtemp,axis=1)
def loss_grad(x,L,P,kind,obj,scale):
 a,z=logits(x,P); n=len(x); l=L/scale
 if obj=='cost':
  t=l-l.mean(1,keepdims=True);d=a-t;loss=np.mean(d*d);g=2*d/d.size
 else:
  s=a@BITS.T if kind=='factor' else a;p=softmax(s,axis=1)
  if obj=='ce':
   t=L.argmin(1); loss=np.mean(logsumexp(s,axis=1)-s[np.arange(n),t]);g=p.copy();g[np.arange(n),t]-=1;g/=n
  else:
   risk=(p*l).sum(1,keepdims=True);loss=risk.mean();g=p*(l-risk)/n
  if kind=='factor':g=g@BITS
 if len(P)==1:return loss,[x.T@g]
 return loss,[x.T@((g@P[1][:-1].T)*(1-z[:,:-1]**2)),z.T@g]
def fit(name,kind,h,obj,train,val,scale,seed,task,old):
 P=init(kind,h,seed,task,old if name=='warm_linear' else None); M=[np.zeros_like(a) for a in P];V=[np.zeros_like(a) for a in P]
 rng=np.random.default_rng(np.random.SeedSequence([84202,seed,TASKS.index(task)])); best=np.inf;history=[]; chosen=None
 for i in range(2401):
  if i%100==0:
   p=probs(val[0],P,kind,obj);r=float(np.mean((p*val[1]).sum(1)));history.append([i,r])
   if r<best:best=r;chosen=[a.copy() for a in P];step=i
  if i==2400:break
  ix=rng.choice(256,64,replace=False);_,G=loss_grad(train[0][ix],train[1][ix],P,kind,obj,scale); norm=np.sqrt(sum((a*a).sum() for a in G));lr=.001+.009*(1+np.cos(np.pi*(i%600)/600))/2
  for j,g in enumerate(G):
   g=g*min(1,5/max(norm,1e-15));M[j]=.9*M[j]+.1*g;V[j]=.999*V[j]+.001*g*g;P[j]=np.clip(P[j]-lr*(M[j]/(1-.9**(i+1)))/(np.sqrt(V[j]/(1-.999**(i+1)))+1e-8),-12,12)
 assert np.isfinite(best)
 return chosen,step,np.array(history)
def load_source(archive,task,seed):
 with zipfile.ZipFile(archive) as f:
  with np.load(io.BytesIO(f.read(f'experiments/phase3/groups/{task}_w512_s{seed}.npz')),allow_pickle=False) as z:
   base=[z[f'base_{i}'] for i in range(3)];U=z[KEY+'__0'];C=z[KEY+'__1'];cont=[z[f'continue_k0_none_0_b2400__{i}'] for i in range(3)]
   assert [digest(a) for a in base]==list(z['base_hashes']);assert np.abs(U).sum(0).max()<=1+1e-12
   return base,U,C,cont,z[KEY+'__probe_loss'],z[KEY+'__probe_map_loss']
def eval_gate(y,o,L,p):
 idx=p.argmax(1);mn=L.min(1);mean=(p*o).sum(1);var=(p*(o-mean[:,None])**2).sum(1);risk=(p*L).sum(1);mp=L[np.arange(len(y)),idx];ent=-(p*np.log(np.maximum(p,1e-300))).sum(1)
 assert np.max(np.abs(p.sum(1)-1))<1e-12 and np.max(np.abs(risk-(mean-y)**2-var))<1e-9 and min((risk-mn).min(),(mp-mn).min())>=-1e-12
 return dict(mse=risk.mean(),map=mp.mean(),oracle=mn.mean(),ensemble=np.mean((mean-y)**2),variance=var.mean(),entropy=ent.mean(),oracle_accuracy=np.mean(idx==L.argmin(1))),risk,mp

def run(job):
 archive,task,seed,root=job;root=Path(root);dest=root/'groups'/f'{task}_s{seed}.npz';base,U,C,cont,oldloss,oldmap=load_source(archive,task,seed)
 orig=[digest(a) for a in [*base,U,C,*cont]];dd=data(task,seed);xx,yy=dd['old_probe']; oo=outputs(xx,base,U);ll=(oo-yy[:,None])**2;_,a,b=eval_gate(yy,oo,ll,probs(xx,[C.T],'factor'));err=max(np.max(np.abs(a-oldloss)),np.max(np.abs(b-oldmap)));assert err<1e-9,err
 trainval={k:(dd[k][0],(outputs(dd[k][0],base,U)-dd[k][1][:,None])**2) for k in ('train','val')};scale=np.mean((forward(dd['train'][0],base)-dd['train'][1])**2)
 oldP=[C.T.copy()];vx,vl=trainval['val']; temps=(.25,.5,1.,2.,4.,8.,16.,32.); tv=[float((probs(vx,oldP,'factor','risk',t)*vl).sum(1).mean()) for t in temps];temp=temps[np.argmin(tv)]
 fits=[('old','factor',0,'risk',oldP,0,np.array([[0,tv[2]]]),1.),('temperature','factor',0,'risk',oldP,0,np.array(list(zip(temps,tv))),temp)]
 for name,kind,h,obj in ARMS:
  P,step,hist=fit(name,kind,h,obj,trainval['train'],trainval['val'],scale,seed,task,C);fits.append((name,kind,h,obj,P,step,hist,1.))
 state={'base_0':base[0],'base_1':base[1],'base_2':base[2],'U':U,'old_C':C,'continue_0':cont[0],'continue_1':cont[1],'continue_2':cont[2],'source_hashes':np.array(orig),'old_probe_max_error':np.array(err)};rows=[]
 for name,kind,h,obj,P,step,hist,t in fits:
  state[name+'_history']=hist
  for j,a in enumerate(P):state[f'{name}_P{j}']=a
  rows.append(dict(task=task,seed=seed,method=name,kind=kind,hidden=h,objective=obj,params=sum(a.size for a in P),step=step,invtemp=t,train_scale=scale))
 for split in ('train','val','iid','ood'):
  x,y=dd[split];o=outputs(x,base,U);L=(o-y[:,None])**2
  state[split+'_oracle']=L.min(1);state[split+'_base']=(forward(x,base)-y)**2;state[split+'_continue']=(forward(x,cont)-y)**2
  for row,fitinfo in zip(rows,fits):
   name,kind,h,obj,P,step,hist,t=fitinfo;metrics,risk,mp=eval_gate(y,o,L,probs(x,P,kind,obj,t))
   row.update({split+'_'+k:float(v) for k,v in metrics.items()});row[split+'_base']=float(state[split+'_base'].mean());row[split+'_continue']=float(state[split+'_continue'].mean());state[f'{name}_{split}_mse']=risk;state[f'{name}_{split}_map']=mp
   if split=='val':assert abs(metrics['mse']-float(hist[:,1].min() if name!='old' else hist[0,1]))<1e-10
 assert orig==[digest(a) for a in [*base,U,C,*cont]]
 state['rows']=np.array(json.dumps(rows));tmp=dest.with_suffix('.partial.npz');np.savez_compressed(tmp,**state);os.replace(tmp,dest);return task,seed,err,rows

def checks():
 rng=np.random.default_rng(8);x=np.column_stack((rng.normal(size=(7,2)),np.ones(7)));L=rng.random((7,16));out={}
 for kind,h,obj in [('factor',0,'risk'),('factor',3,'risk'),('cat',0,'risk'),('cat',3,'risk'),('cat',3,'cost'),('cat',3,'ce')]:
  P=init(kind,h,0,'smooth2');P=[rng.normal(0,.2,a.shape) for a in P];_,G=loss_grad(x,L,P,kind,obj,.7);err=0
  for j,a in enumerate(P):
   for ix in np.ndindex(a.shape):
    old=a[ix];a[ix]=old+1e-5;l1=loss_grad(x,L,P,kind,obj,.7)[0];a[ix]=old-1e-5;l0=loss_grad(x,L,P,kind,obj,.7)[0];a[ix]=old;err=max(err,abs((l1-l0)/2e-5-G[j][ix]))
  out[f'{kind}_{h}_{obj}']=err
 assert max(out.values())<1e-7,out
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--out',type=Path,default=HERE);p.add_argument('--workers',type=int,default=4);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);(a.out/'groups').mkdir(exist_ok=True);start=time.perf_counter();ch=checks();print('gradient checks',ch,flush=True)
 import scipy
 from threadpoolctl import threadpool_info
 env=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),cpu=next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),None),cpu_mhz=next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('cpu MHz')),None),clock_fixed=False,workers=a.workers,batch=64,dtype='float64',blas=threadpool_info(),protocol_sha256=hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest(),archive_sha256=hashlib.sha256(Path(a.archive).read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),gradient_checks=ch)
 (a.out/'environment.json').write_text(json.dumps(env,indent=2));rows=[]
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  fs=[pool.submit(run,(a.archive,t,s,str(a.out))) for t in TASKS for s in range(5)]
  for f in as_completed(fs):
   task,seed,err,new=f.result();rows+=new;print(f'{len(rows)//10}/10 {task} s{seed} old-probe diff={err:.2e} elapsed={time.perf_counter()-start:.1f}s',flush=True)
 assert len(rows)==100
 (a.out/'run_summary.json').write_text(json.dumps(dict(groups=10,trained=80,records=100,wall_seconds=time.perf_counter()-start),indent=2))
 with (a.out/'all_results.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(sorted(rows,key=lambda r:(r['task'],r['seed'],r['method'])))
 print('DONE',flush=True)
if __name__=='__main__':main()
