#!/usr/bin/env python3
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import numpy as np, scipy, pandas as pd
from scipy.special import expit
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools, argparse, json, time, platform
HERE=Path(__file__).parent
TASKS=['smooth2','switch2']; WIDTHS=[8,32,128,512]; SEEDS=range(5); CAPS=[.01,.05,.1,.25,.5,1.,2.]
STEPS=600; BASE_STEPS=1000

def target(task,x):
    u,v=x.T
    if task=='smooth2': return np.sin(np.pi*u)*np.cos(np.pi*v)+.3*u*v+.2*u*u
    return np.where(v>=0,np.cos(2*np.pi*u)+.35*u,np.sin(np.pi*u)-.35*u)

def data(task,seed):
    rng=np.random.default_rng(np.random.SeedSequence([741,seed,TASKS.index(task)])); raw={k:rng.uniform(-1,1,(n,2)) for k,n in [('train',256),('val',512),('test',2048),('audit',4096)]}
    ood=rng.uniform(-1,1,(2048,2)); ood[:,0]=rng.choice([-1,1],len(ood))*rng.uniform(1,1.5,len(ood));raw['ood']=ood
    raw['fresh']=np.random.default_rng(np.random.SeedSequence([553099,seed,TASKS.index(task)])).uniform(-1,1,(8192,2))
    x=raw['train']; y=target(task,x); xm=x.mean(0); xs=x.std(0); ym=y.mean(); ys=y.std()
    return {k:(np.column_stack(((a-xm)/xs,np.ones(len(a)))),(target(task,a)-ym)/ys) for k,a in raw.items()}

def init(seed,m,q=3):
    rng=np.random.default_rng(np.random.SeedSequence([117,seed,m,q])); B=rng.normal(0,np.sqrt(2/(q+m)),(m,q));B[:,-1]=0
    return [B,rng.normal(0,np.sqrt(2/(m+1)),m),np.zeros(1)]

def fixed(X,y,P,grad=False,reg=0.,offset=0.):
    B,v,b=P; h=np.tanh(X@B.T); pred=h@v+b[0]+offset; e=pred-y; loss=np.mean(e**2)
    if not grad:return loss,pred
    d=2*e/len(X); gB=(d[:,None]*v*(1-h*h)).T@X; gv=h.T@d; gb=np.array([d.sum()]); gs=[gB,gv,gb]
    if reg:
        loss+=reg/3*sum((p*p).mean() for p in P);gs=[g+2*reg/3*p/p.size for g,p in zip(gs,P)]
    return loss,gs

def project(U): return U/np.maximum(1,np.abs(U).sum(0,keepdims=True))
def sign_table(k):
    S=np.array(list(itertools.product([-1.,1.],repeat=k)));return S,(S+1)/2

def conditional(X,y,base,P,scale,mode,S,Z,grad=False,offset=None):
    B,v,b=base; U,C=P; k,m,q=U.shape; inp=X if mode!='uncond' else X[:,-1:]; p=expit(inp@C.T); D=(X@U.reshape(k*m,q).T).reshape(-1,k,m)*scale
    if offset is None: offset=X@B.T
    if mode=='det':
        sign=2*p-1; h=np.tanh(offset+(D*sign[:,:,None]).sum(1)); pred=h@v+b[0];e=pred-y; loss=np.mean(e**2)
        if not grad:return loss,pred
        G=2*e[:,None]/len(X)*v*(1-h*h); GD=G[:,None,:]*sign[:,:,None]; GC=(G[:,None,:]*D).sum(2)*2*p*(1-p)
    else:
        probs=np.prod(p[:,None,:]*Z+(1-p[:,None,:])*(1-Z),axis=-1)
        pre=offset[:,None,:]+np.einsum('sk,bkm->bsm',S,D,optimize=False);h=np.tanh(pre);pred=h@v+b[0];e=pred-y[:,None];loss=np.mean((probs*e**2).sum(1))
        if not grad:return loss,(pred,probs,p)
        G=2*e[:,:,None]*probs[:,:,None]/len(X)*v*(1-h*h); GD=np.einsum('sk,bsm->bkm',S,G,optimize=False)
        GC=np.einsum('bs,bsk->bk',probs*e**2,Z-p[:,None,:],optimize=False)/len(X)
    GU=(GD.reshape(len(X),k*m).T@X).reshape(k,m,q)*scale; return loss,[GU,GC.T@inp]

def fit(P,train,valid,steps,seed,projection=None):
    P=[a.copy() for a in P]; M=[np.zeros_like(a) for a in P];V=[np.zeros_like(a) for a in P]; rng=np.random.default_rng(seed); best=np.inf; chosen=None; history=[]
    for i in range(steps+1):
        if i%100==0 or i==steps:
            loss=valid(P); history.append([i,float(loss)])
            if loss<best:best=loss; chosen=[a.copy() for a in P];beststep=i
        if i==steps:break
        ids=rng.choice(256,64,replace=False); _,G=train(P,ids); norm=np.sqrt(sum(np.sum(g*g) for g in G)); G=[g*min(1,5/max(norm,1e-15)) for g in G]; lr=.001+.009*(1+np.cos(np.pi*i/steps))/2
        for j,g in enumerate(G):
            M[j]=.9*M[j]+.1*g; V[j]=.999*V[j]+.001*g*g;P[j]-=lr*(M[j]/(1-.9**(i+1)))/(np.sqrt(V[j]/(1-.999**(i+1)))+1e-8)
        if projection:P=projection(P)
    assert np.isfinite(best) and all(np.isfinite(a).all() for a in chosen)
    return chosen,beststep,history

def evaluate(X,y,base,P,scale,mode,S,Z,seed,diag=False):
    if mode in ('base','continue','resid'):
        loss,pred=fixed(X,y,base)
        if mode=='resid':loss,pred=fixed(X,y,P,offset=pred)
        return dict(mse=float(loss),success=float(np.mean(np.abs(pred-y)<=.5)))
    U,C=P; B,v,b=base; k,m,q=U.shape; risk,res=conditional(X,y,base,P,scale,mode,S,Z)
    p=expit((X if mode!='uncond' else X[:,-1:])@C.T); D=(X@U.reshape(k*m,q).T).reshape(-1,k,m)*scale; pre=X@B.T; states=np.tanh(pre[:,None,:]+np.einsum('sk,bkm->bsm',S,D,optimize=False))@v+b[0]; probs=np.prod(p[:,None,:]*Z+(1-p[:,None,:])*(1-Z),-1); e2=(states-y[:,None])**2
    meanw=np.tanh(pre+(D*(2*p-1)[:,:,None]).sum(1))@v+b[0]; mapout=np.tanh(pre+(D*np.where(p>=.5,1.,-1.)[:,:,None]).sum(1))@v+b[0]; center=np.tanh(pre)@v+b[0]; rng=np.random.default_rng(seed)
    actual=meanw if mode=='det' else states[np.arange(len(X)),(rng.random(p.shape)<p)@2**np.arange(k-1,-1,-1)]
    half=np.abs(U).sum(0)*scale; base_rms=np.sqrt(np.mean(B*B)); denom=max(base_rms,1e-15)
    change_bound=np.minimum(np.abs(X)@half.T,2.)@np.abs(v)
    bound=np.mean(np.maximum(np.abs(center-y)-change_bound,0)**2)
    out=dict(mse=float(risk),center=float(np.mean((center-y)**2)),meanweight=float(np.mean((meanw-y)**2)),map=float(np.mean((mapout-y)**2)),oracle=float(e2.min(1).mean()),one_draw=float(np.mean((actual-y)**2)),success=float(np.mean(np.abs(actual-y)<=.5) if mode=='det' else (probs*(e2<=.25)).sum(1).mean()),
        half_rms_ratio=float(np.sqrt(np.mean(half**2))/denom),half_max_ratio=float(half.max()/denom),noise_sd_ratio=float(np.sqrt(np.mean((4*p*(1-p)).mean(0)[:,None,None]*(U*scale)**2)*k)/denom),p_input_sd=float(np.sqrt(np.mean(p.var(0)))),p_certainty=float(np.abs(2*p-1).mean()),lower_bound=float(bound))
    if diag and mode!='det':
        ps=p[rng.permutation(len(p))]; pr=np.prod(ps[:,None,:]*Z+(1-ps[:,None,:])*(1-Z),-1);out['shuffle']=float((pr*e2).sum(1).mean())
        h=np.tanh(pre[:,None,:]+np.einsum('sk,bkm->bsm',S,D,optimize=False)); mh=(probs[:,:,None]*h).sum(1); vh=(probs[:,:,None]*(h-mh[:,None,:])**2).sum(1);out['break_units']=float(((mh@v+b[0]-y)**2+vh@(v*v)).mean())
    return out

def run_group(job):
    task,m,seed,out,extra=job; out=Path(out); file=out/'groups'/f'{task}_w{m}_s{seed}{"_extra" if extra else ""}.npz'
    if file.exists():return json.loads(str(np.load(file)['rows']))
    dd=data(task,seed); X,y=dd['train']; Xv,yv=dd['val']; bs=np.random.SeedSequence([1118,seed,TASKS.index(task),0]); ps=np.random.SeedSequence([1118,seed,TASKS.index(task),1]); rows=[]; states={}
    # Evaluate only in small chunks to bound peak memory for wide networks.
    def eval_split(xx,yy,base,P,scale,mode,S,Z,diag=False):
        # entire fresh split for shuffle across all inputs; at most 512*4*8192 float64 elements
        return evaluate(xx,yy,base,P,scale,mode,S,Z,seed+867,diag)
    if extra:
        prior=np.load(out/'groups'/f'{task}_w{m}_s{seed}.npz');base=[prior['base_'+str(i)] for i in range(3)]
    else:
        start=time.time();base,best,hist=fit(init(seed,m),lambda P,i:fixed(X[i],y[i],P,True,1e-4),lambda P:fixed(Xv,yv,P)[0],BASE_STEPS,bs)
        states.update({f'base_{i}':a for i,a in enumerate(base)});states['base_history']=np.array(hist)
        row=dict(task=task,width=m,seed=seed,method='base',cap=0,rank=0,best_step=best,stored_params=sum(a.size for a in base),seconds=time.time()-start);row.update({k+'_'+j:v for k,(xx,yy) in dd.items() if k!='train' for j,v in evaluate(xx,yy,base,None,0,'base',None,None,seed).items()}); rows.append(row)
    ref=float(np.sqrt(np.mean(base[0]**2))); q=3; basecount=sum(a.size for a in base)
    if not extra:
        start=time.time();P,best,hist=fit(base,lambda P,i:fixed(X[i],y[i],P,True,1e-4),lambda P:fixed(Xv,yv,P)[0],STEPS,ps); row=dict(task=task,width=m,seed=seed,method='continue',cap=0,rank=0,best_step=best,stored_params=basecount,seconds=time.time()-start)
        row.update({k+'_'+j:v for k,(xx,yy) in dd.items() if k!='train' for j,v in evaluate(xx,yy,P,None,0,'continue',None,None,seed).items()}); rows.append(row); states.update({f'continue_{i}':a for i,a in enumerate(P)});states['continue_history']=np.array(hist)
        rw=round((2*m*q+2*q-1)/(q+1)); R=init(seed+1234,rw);R[1][:]=0; start=time.time(); off=fixed(X,y,base)[1]; offv=fixed(Xv,yv,base)[1]
        P,best,hist=fit(R,lambda P,i:fixed(X[i],y[i],P,True,offset=off[i]),lambda P:fixed(Xv,yv,P,offset=offv)[0],STEPS,ps);row=dict(task=task,width=m,seed=seed,method='resid',cap=0,rank=0,best_step=best,stored_params=basecount+sum(a.size for a in P),seconds=time.time()-start);row.update({k+'_'+j:v for k,(xx,yy) in dd.items() if k!='train' for j,v in evaluate(xx,yy,base,P,0,'resid',None,None,seed).items()});rows.append(row);states.update({f'resid_{i}':a for i,a in enumerate(P)});states['resid_history']=np.array(hist)
    configs=([(2,cap,mode) for cap in CAPS for mode in ('cond','det')]+[(2,c,'uncond') for c in (.1,1.)]) if not extra else [(k,c,mode) for k in (1,4) for c in (.1,1.) for mode in ('cond','det')]
    for k,cap,mode in configs:
        start=time.time();S,Z=sign_table(k); scale=cap*ref; rng=np.random.default_rng(np.random.SeedSequence([616,seed,m,q,k])); U=project(rng.normal(0,.1/k,(k,m,q))); C=np.zeros((k,1 if mode=='uncond' else q)); off=X@base[0].T;offv=Xv@base[0].T
        P,best,hist=fit([U,C],lambda P,i:conditional(X[i],y[i],base,P,scale,mode,S,Z,True,off[i]),lambda P:conditional(Xv,yv,base,P,scale,mode,S,Z,False,offv)[0],STEPS,ps,lambda p:[project(p[0]),np.clip(p[1],-12,12)])
        key=f'k{k}_{cap:g}_{mode}';states[key+'_U']=P[0];states[key+'_C']=P[1];states[key+'_history']=np.array(hist);row=dict(task=task,width=m,seed=seed,method=mode,cap=cap,rank=k,best_step=best,stored_params=basecount+sum(a.size for a in P),seconds=time.time()-start,base_rms=ref,bound_violation=max(0.,float(np.abs(P[0]).sum(0).max()-1)))
        for split,(xx,yy) in dd.items():
            if split=='train':continue
            result=eval_split(xx,yy,base,P,scale,mode,S,Z,diag=split=='fresh'); row.update({split+'_'+j:v for j,v in result.items()})
        rows.append(row)
    states['rows']=np.array(json.dumps(rows)); np.savez_compressed(file,**states);return rows

def checks():
    rng=np.random.default_rng(12);X=rng.normal(size=(5,3));X[:,-1]=1;y=rng.normal(size=5);base=init(0,4);out={}
    for k in (1,2,4):
        S,Z=sign_table(k)
        for mode in ('cond','det','uncond'):
            P=[rng.normal(0,.1,(k,4,3)),rng.normal(0,.4,(k,1 if mode=='uncond' else 3))];a,g=conditional(X,y,base,P,.2,mode,S,Z,True);errs=[]
            for arr,gg in zip(P,g):
                for idx in np.ndindex(arr.shape):
                    orig=arr[idx];h=1e-5;arr[idx]=orig+h;plus=conditional(X,y,base,P,.2,mode,S,Z)[0];arr[idx]=orig-h;minus=conditional(X,y,base,P,.2,mode,S,Z)[0];arr[idx]=orig;errs.append(abs((plus-minus)/(2*h)-gg[idx]))
            out[f'{k}_{mode}']=max(errs)
    _,g=fixed(X,y,base,True,1e-4);errs=[]
    for arr,gg in zip(base,g):
        for idx in np.ndindex(arr.shape):
            v=arr[idx];h=1e-5;arr[idx]=v+h;a=fixed(X,y,base,True,1e-4)[0];arr[idx]=v-h;b=fixed(X,y,base,True,1e-4)[0];arr[idx]=v;errs.append(abs((a-b)/(2*h)-gg[idx]))
    out['fixed']=max(errs); assert max(out.values())<1e-7,out
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default=str(HERE));p.add_argument('--workers',type=int,default=4);p.add_argument('--extra',action='store_true');a=p.parse_args();out=Path(a.out);(out/'groups').mkdir(parents=True,exist_ok=True);(out/'checks.json').write_text(json.dumps(checks(),indent=2)); jobs=[(t,w,s,str(out),a.extra) for t in TASKS for w in ([32,128] if a.extra else WIDTHS) for s in SEEDS]; np.random.default_rng(191).shuffle(jobs);allrows=[];start=time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        fs=[ex.submit(run_group,j) for j in jobs]
        for i,f in enumerate(as_completed(fs),1):
            rows=f.result();allrows.extend(rows);pd.DataFrame(allrows).sort_values(['task','width','seed','method','rank','cap']).to_csv(out/('rank_ablation.csv' if a.extra else 'all_results.csv'),index=False);print(f'{i}/{len(jobs)} groups, {len(allrows)} records, {time.time()-start:.1f}s',flush=True)
    print('DONE',time.time()-start,flush=True)
if __name__=='__main__':main()
