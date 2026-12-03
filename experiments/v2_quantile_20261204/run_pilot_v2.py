#!/usr/bin/env python3
"""Training-only driver for the IC-SWPL v2 A/B pilot.

No IID/OOD performance is computed here. Validation selects the earliest strict
minimum; Adam and the three training random streams are saved independently.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from core_v2 import BaseSpec, QuantileWeightModel, base_init, base_forward, base_loss_grad

ROOT = Path(__file__).resolve().parent
TASK_IDS = {'quartic8': 0, 'sine8': 1}
SEEDS = (300, 301, 302)
STEPS = 4000
BATCH = 16
TRAIN_DRAWS = 4
VAL_DRAWS = 16
VAL_EVERY = 100
VAL_CHUNK = 32
GENERATOR_LABELS = ('QAC', 'QSC', 'QAI', 'QSI', 'QUC', 'DET')
CAPS = (.05, .10)
STREAMS = {'train':0, 'val':1, 'iid':2, 'ood':3,
           'base_init':10, 'static_init':11, 'residual_init':12, 'generator_init':13,
           'base_batch':20, 'post_batch':30, 'train_eps':31, 'train_g':32,
           'val_eps':40, 'val_g':41}
_VAL_CACHE = {}


def training_config():
    return dict(steps=STEPS, batch=BATCH, train_draws=TRAIN_DRAWS,
                validation_draws=VAL_DRAWS, validation_every=VAL_EVERY,
                validation_chunk=VAL_CHUNK, adam_beta1=.9, adam_beta2=.999,
                adam_epsilon=1.e-8, gradient_l2_cap=5., lr_start=.003,
                lr_end=.0003, schedule='cosine_inclusive_endpoints',
                validation_selection='earliest_strict_minimum', dtype='float64')


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    return {name:file_hash(ROOT/name) for name in ('core_v2.py','run_pilot_v2.py','PROTOCOL.md')}


def data_hash(data):
    h = hashlib.sha256()
    for key in sorted(data):
        value = np.asarray(data[key])
        h.update(key.encode()+b'\0'+value.dtype.str.encode()+b'\0')
        h.update(json.dumps(list(value.shape), separators=(',', ':')).encode()+b'\0')
        h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


def rng_for(task, seed, stream):
    return np.random.default_rng(np.random.SeedSequence([20261204, TASK_IDS[task], int(seed), int(stream)]))


def target(task, u):
    if task == 'quartic8':
        a = np.array([1.,.8,.6,.4,.2,.3,.5,.7])
        return np.sum(a*u**4, axis=1)+.4*(u[:,0]*u[:,1]-u[:,2]*u[:,3]+u[:,4]*u[:,5]-u[:,6]*u[:,7])
    if task == 'sine8':
        return (np.sin(np.pi*u[:,0])*np.cos(np.pi*u[:,1])
                +.5*np.sin(np.pi*u[:,2])*np.cos(np.pi*u[:,3])
                +.35*np.sin(np.pi*(u[:,4]+u[:,5]))+.25*u[:,6]*u[:,7])
    raise ValueError('Unknown task')


def dataset(task, seed):
    raw = {}
    for split, n in [('train',1024), ('val',512), ('iid',2048), ('ood',1024)]:
        rng = rng_for(task, seed, STREAMS[split])
        u = rng.uniform(-1., 1., (n, 8))
        if split == 'ood':
            # Independent equiprobable signs, not a manually balanced sample.
            u[:,0] = rng.uniform(1., 1.25, n)*rng.choice(np.array([-1.,1.]), n)
        raw[split] = (u, target(task, u))
    mu_x = raw['train'][0].mean(axis=0)
    sd_x = np.maximum(raw['train'][0].std(axis=0), 1.e-12)
    mu_y = np.array(raw['train'][1].mean())
    sd_y = np.array(max(float(raw['train'][1].std()), 1.e-12))
    data = dict(mu_x=mu_x, sd_x=sd_x, mu_y=mu_y, sd_y=sd_y)
    for split, (u,y) in raw.items():
        data['raw_u_'+split] = u
        data['raw_y_'+split] = y
        data['x_'+split] = (u-mu_x)/sd_x
        data['y_'+split] = (y-mu_y)/sd_y
    return data


class BaseModel:
    stochastic = False
    rank = 0
    family = 'base'

    def __init__(self, spec):
        self.spec, self.n_params = spec, spec.P

    def metadata(self):
        return dict(model_kind='base', d=self.spec.d, m=self.spec.m,
                    P=self.spec.P, J=self.spec.J, n_params=self.n_params,
                    stored_parameters=self.n_params)

    def forward(self, phi, x, eps=None, g=None, **kwargs):
        return base_forward(self.spec, phi, x)[:,None]

    def loss_grad(self, phi, x, y, eps=None, g=None, **kwargs):
        return base_loss_grad(self.spec, phi, x, y)


class ResidualModel:
    stochastic = False
    rank = 0
    family = 'residual'

    def __init__(self, spec, theta0, residual_width=13):
        self.spec = spec
        self.residual_spec = BaseSpec(spec.d, residual_width)
        self.theta0 = np.array(theta0, dtype=np.float64, copy=True)
        self.theta0.setflags(write=False)
        self.n_params = self.residual_spec.P

    def metadata(self):
        return dict(model_kind='residual', d=self.spec.d, m=self.spec.m,
                    residual_width=self.residual_spec.m, P=self.spec.P, J=self.spec.J,
                    n_params=self.n_params, stored_parameters=self.spec.P+self.n_params)

    def forward(self, phi, x, eps=None, g=None, **kwargs):
        return (base_forward(self.spec,self.theta0,x)+base_forward(self.residual_spec,phi,x))[:,None]

    def loss_grad(self, phi, x, y, eps=None, g=None, **kwargs):
        residual_target = np.asarray(y)-base_forward(self.spec,self.theta0,x)
        return base_loss_grad(self.residual_spec,phi,x,residual_target)


def is_stochastic(model):
    return isinstance(model, QuantileWeightModel) and model.family != 'deterministic'


def model_metadata(model):
    result = model.metadata()
    if isinstance(model, QuantileWeightModel):
        result['model_kind'] = 'quantile'
    return result


def construct_model(metadata, theta0=None):
    spec = BaseSpec(metadata['d'], metadata['m'])
    if metadata['model_kind'] == 'base':
        return BaseModel(spec)
    if metadata['model_kind'] == 'residual':
        return ResidualModel(spec, theta0, metadata['residual_width'])
    keys = ('family','rank','conditioned','kappa','hgen','bins','init_scale','factor_init_sd')
    return QuantileWeightModel(spec, theta0, **{k:metadata[k] for k in keys})


def generator_model(label, theta0, cap):
    args = dict(family='asymmetric', rank=4, conditioned=True, hgen=4)
    if label == 'QSC': args['family'] = 'symmetric'
    elif label == 'QAI': args['rank'] = 0
    elif label == 'QSI': args.update(family='symmetric', rank=0)
    elif label == 'QUC': args['conditioned'] = False
    elif label == 'DET': args.update(family='deterministic', rank=0, hgen=8)
    elif label != 'QAC': raise ValueError('Unknown generator label')
    return QuantileWeightModel(BaseSpec(8,64), theta0, kappa=cap, bins=8,
                               init_scale=.2, factor_init_sd=.1, **args)


def validation_loss(model, phi, data, task, seed):
    x, y = data['x_val'], data['y_val']
    if not is_stochastic(model):
        return float(np.mean((model.forward(phi,x)[:,0]-y)**2))
    key = (task, int(seed), len(x), model.spec.J, model.rank)
    if key not in _VAL_CACHE:
        e = rng_for(task,seed,STREAMS['val_eps']).normal(size=(len(x),VAL_DRAWS,model.spec.J))
        g = rng_for(task,seed,STREAMS['val_g']).normal(size=(len(x),VAL_DRAWS,model.rank))
        e.setflags(write=False); g.setflags(write=False)
        _VAL_CACHE[key] = (e,g)
    e,g = _VAL_CACHE[key]
    total = 0.
    for begin in range(0,len(x),VAL_CHUNK):
        end = min(begin+VAL_CHUNK,len(x))
        pred = model.forward(phi,x[begin:end],e[begin:end],g[begin:end])
        total += float(np.sum((pred-y[begin:end,None])**2))
    return total/(len(x)*VAL_DRAWS)


def _rng_states(state):
    return {key:copy.deepcopy(rng.bit_generator.state) for key,rng in state['rng'].items()}


def initialize_state(model, phi, data, task, seed, stream_role='post'):
    if stream_role not in ('base','post'):
        raise ValueError('Unknown stream role')
    phi = np.asarray(phi,dtype=np.float64).copy()
    state = dict(phi=phi, adam_m=np.zeros_like(phi), adam_v=np.zeros_like(phi),
                 initial_phi=phi.copy(), step=0, task=task, seed=int(seed), stream_role=stream_role,
                 rng=dict(batch=rng_for(task,seed,STREAMS[stream_role+'_batch']),
                          eps=rng_for(task,seed,STREAMS['train_eps']),
                          g=rng_for(task,seed,STREAMS['train_g'])),
                 training_seconds=0., validation_seconds=0., last_train_loss=None)
    started=time.perf_counter()
    val=validation_loss(model,phi,data,task,seed)
    if not np.isfinite(val): raise FloatingPointError('Nonfinite initial validation loss')
    state['validation_seconds'] += time.perf_counter()-started
    state.update(best_phi=phi.copy(),best_step=0,best_val=val,
                 best_adam_m=state['adam_m'].copy(),best_adam_v=state['adam_v'].copy(),
                 best_rng=_rng_states(state), history=[[0,val]])
    return state


def learning_rate(step):
    if step < 1:
        raise ValueError('Adam updates start at 1')
    phase = min((step-1)/(STEPS-1),1.)
    return .0003+.5*(.003-.0003)*(1.+math.cos(math.pi*phase))


def advance(state, model, data, stop):
    if stop < state['step'] or stop > STEPS:
        raise ValueError('Invalid stopping update')
    x,y = data['x_train'],data['y_train']
    before = time.perf_counter()
    for step in range(state['step']+1,stop+1):
        ix=state['rng']['batch'].integers(0,len(x),BATCH)
        eps=g=None
        if is_stochastic(model):
            eps=state['rng']['eps'].normal(size=(BATCH,TRAIN_DRAWS,model.spec.J))
            g=state['rng']['g'].normal(size=(BATCH,TRAIN_DRAWS,model.rank))
        loss,grad=model.loss_grad(state['phi'],x[ix],y[ix],eps,g)
        if not np.isfinite(loss) or not np.isfinite(grad).all():
            raise FloatingPointError('Nonfinite training loss/gradient')
        norm=float(np.linalg.norm(grad))
        if norm>5.: grad=grad*(5./norm)
        m,v=state['adam_m'],state['adam_v']
        m *= .9; m += .1*grad
        v *= .999; v += .001*grad*grad
        state['phi'] -= learning_rate(step)*(m/(1.-.9**step))/(np.sqrt(v/(1.-.999**step))+1.e-8)
        state['step']=step
        state['last_train_loss']=loss
        if step%VAL_EVERY==0:
            started=time.perf_counter()
            val=validation_loss(model,state['phi'],data,state['task'],state['seed'])
            state['validation_seconds'] += time.perf_counter()-started
            if not np.isfinite(val): raise FloatingPointError('Nonfinite validation loss')
            state['history'].append([step,val])
            if val<state['best_val']:
                state.update(best_phi=state['phi'].copy(),best_step=step,best_val=val,
                             best_adam_m=m.copy(),best_adam_v=v.copy(),best_rng=_rng_states(state))
    state['training_seconds'] += time.perf_counter()-before
    return state


def save_checkpoint(path, model, state, data, metadata=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    md=model_metadata(model)
    fixed=np.array(getattr(model,'theta0',np.empty(0)),copy=True)
    record=dict(phi=state['best_phi'],final_phi=state['phi'],initial_phi=state['initial_phi'],
                adam_m=state['adam_m'],adam_v=state['adam_v'],
                best_adam_m=state['best_adam_m'],best_adam_v=state['best_adam_v'],
                theta0=fixed,caps=getattr(model,'caps',np.empty(0)),
                step=np.array(state['step']),best_step=np.array(state['best_step']),best_val=np.array(state['best_val']),
                final_rng=np.array(json.dumps(_rng_states(state),sort_keys=True)),
                best_rng=np.array(json.dumps(state['best_rng'],sort_keys=True)),
                history=np.asarray(state['history'],dtype=np.float64),
                task=np.array(state['task']),seed=np.array(state['seed']),stream_role=np.array(state['stream_role']),
                training_seconds=np.array(state['training_seconds']),validation_seconds=np.array(state['validation_seconds']),
                last_train_loss=np.array(state['last_train_loss'] if state['last_train_loss'] is not None else 0.),
                has_train_loss=np.array(state['last_train_loss'] is not None),
                training_config=np.array(json.dumps(training_config(),sort_keys=True)),
                model_metadata=np.array(json.dumps(md,sort_keys=True)),
                metadata=np.array(json.dumps(metadata or {},sort_keys=True)),
                source_hashes=np.array(json.dumps(source_hashes(),sort_keys=True)),
                data_fingerprint_sha256=np.array(data_hash(data)),
                streams=np.array(json.dumps(STREAMS,sort_keys=True)))
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('wb') as stream:np.savez_compressed(stream,**record)
    temporary.replace(path)
    return path


def load_checkpoint(path):
    with np.load(path,allow_pickle=False) as source:
        c={key:source[key].copy() for key in source.files}
    md=json.loads(str(c['model_metadata']))
    model=construct_model(md,c['theta0'])
    rng={}
    for key,value in json.loads(str(c['final_rng'])).items():
        rng[key]=np.random.default_rng();rng[key].bit_generator.state=value
    state=dict(phi=c['final_phi'].copy(),initial_phi=c['initial_phi'].copy(),
               adam_m=c['adam_m'].copy(),adam_v=c['adam_v'].copy(),step=int(c['step']),
               best_phi=c['phi'].copy(),best_step=int(c['best_step']),best_val=float(c['best_val']),
               best_adam_m=c['best_adam_m'].copy(),best_adam_v=c['best_adam_v'].copy(),
               rng=rng,best_rng=json.loads(str(c['best_rng'])),history=c['history'].tolist(),
               task=str(c['task']),seed=int(c['seed']),stream_role=str(c['stream_role']),
               training_seconds=float(c['training_seconds']),validation_seconds=float(c['validation_seconds']),
               last_train_loss=float(c['last_train_loss']) if bool(c['has_train_loss']) else None)
    return model,state,c


def load_model(path):
    model,state,c=load_checkpoint(path)
    return model,state['best_phi'].copy(),c


def _cache_matches(c,model,data,task,seed,metadata):
    assert json.loads(str(c['source_hashes']))==source_hashes(), 'Source mismatch'
    assert str(c['data_fingerprint_sha256'])==data_hash(data), 'Data mismatch'
    assert str(c['task'])==task and int(c['seed'])==seed, 'Task/seed mismatch'
    assert json.loads(str(c['model_metadata']))==model_metadata(model), 'Model configuration mismatch'
    assert json.loads(str(c['metadata']))==metadata, 'Provenance mismatch'
    assert json.loads(str(c['training_config']))==training_config(), 'Training configuration mismatch'
    assert np.array_equal(c['theta0'],getattr(model,'theta0',np.empty(0))), 'Anchor mismatch'
    assert np.array_equal(c['caps'],getattr(model,'caps',np.empty(0))), 'Cap mismatch'
    assert c['final_phi'].shape==(model.n_params,), 'Parameter shape mismatch'


def _fit(path,model,initial,data,task,seed,stream_role,metadata):
    if path.exists():
        saved_model,state,c=load_checkpoint(path)
        _cache_matches(c,model,data,task,seed,metadata)
        if not np.array_equal(c['initial_phi'],initial):raise AssertionError('Initialization mismatch')
        if int(c['step'])==STEPS:return _row(path,model,state,data,metadata)
        model=saved_model
    else:
        state=initialize_state(model,initial,data,task,seed,stream_role)
    advance(state,model,data,STEPS)
    save_checkpoint(path,model,state,data,metadata)
    row=_row(path,model,state,data,metadata)
    print(json.dumps({'kind':'checkpoint_complete','stage':metadata['stage'],'task':task,
                      'seed':seed,'label':metadata['label'],'step':state['step'],
                      'best_step':state['best_step'],'best_val':state['best_val']}),flush=True)
    return row


def _row(path,model,state,data,metadata):
    md=model_metadata(model)
    return dict(path=str(path.relative_to(ROOT)),data_path=str((path.parent/'data.npz').relative_to(ROOT)),
                sha256=file_hash(path),stage=metadata['stage'],task=state['task'],seed=state['seed'],
                label=metadata['label'],cap=metadata.get('cap',0.),step=state['step'],
                best_step=state['best_step'],best_val=state['best_val'],
                trainable_params=model.n_params,stored_params=md['stored_parameters'],
                model_kind=md['model_kind'],data_fingerprint_sha256=data_hash(data),
                training_seconds=state['training_seconds'],validation_seconds=state['validation_seconds'])


def _group(task,seed,stage):
    with threadpool_limits(limits=1):
        data=dataset(task,seed)
        folder=ROOT/'results'/f'{task}_{seed}'
        folder.mkdir(parents=True,exist_ok=True)
        datapath=folder/'data.npz'
        if datapath.exists():
            with np.load(datapath,allow_pickle=False) as f:stored={k:f[k] for k in f.files}
            assert data_hash(stored)==data_hash(data), 'Existing dataset differs'
        else:
            np.savez_compressed(datapath,**data)
        rows=[]
        if stage=='base':
            for label,width,stream in [('B',64,'base_init'),('STATICpre',77,'static_init')]:
                model=BaseModel(BaseSpec(8,width))
                initial=base_init(model.spec,rng_for(task,seed,STREAMS[stream]))
                md=dict(stage=stage,label=label,cap=0.,source_checkpoint=None,source_sha256=None)
                rows.append(_fit(folder/(label+'.npz'),model,initial,data,task,seed,'base',md))
            return rows
        if stage!='post':raise ValueError('Unknown stage')
        bpath=folder/'B.npz'
        _,base,bc=load_model(bpath)
        assert int(bc['step'])==STEPS and json.loads(str(bc['source_hashes']))==source_hashes()
        assert str(bc['data_fingerprint_sha256'])==data_hash(data)
        base_md=dict(source_checkpoint=str(bpath.relative_to(ROOT)),source_sha256=file_hash(bpath))
        model=BaseModel(BaseSpec(8,64))
        rows.append(_fit(folder/'C.npz',model,base.copy(),data,task,seed,'post',
                         dict(stage=stage,label='C',cap=0.,**base_md)))
        residual=ResidualModel(BaseSpec(8,64),base,13)
        initial=base_init(residual.residual_spec,rng_for(task,seed,STREAMS['residual_init']))
        initial[residual.residual_spec.hidden_count:]=0.
        rows.append(_fit(folder/'RESID.npz',residual,initial,data,task,seed,'post',
                         dict(stage=stage,label='RESID',cap=0.,**base_md)))
        spath=folder/'STATICpre.npz'
        static,sp,sc=load_model(spath)
        assert int(sc['step'])==STEPS and json.loads(str(sc['source_hashes']))==source_hashes()
        assert str(sc['data_fingerprint_sha256'])==data_hash(data)
        rows.append(_fit(folder/'STATIC.npz',static,sp,data,task,seed,'post',
                         dict(stage=stage,label='STATIC',cap=0.,source_checkpoint=str(spath.relative_to(ROOT)),source_sha256=file_hash(spath))))
        for cap in CAPS:
            for label in GENERATOR_LABELS:
                name=f'{label}_cap{cap:.2f}'
                model=generator_model(label,base,cap)
                initial=model.init(rng_for(task,seed,STREAMS['generator_init']))
                rows.append(_fit(folder/(name+'.npz'),model,initial,data,task,seed,'post',
                                 dict(stage=stage,label=name,cap=cap,**base_md)))
        return rows


def acceptance_gate():
    path=ROOT/'checks'/'implementation_acceptance.json'
    record=json.loads(path.read_text())
    if record.get('passed') is not True or record.get('sources')!=source_hashes():
        raise RuntimeError('Independent implementation acceptance missing or stale')


def run_stage(stage,workers):
    acceptance_gate()
    if stage=='post':
        prerequisite=json.loads((ROOT/'manifests'/'base.json').read_text())
        assert prerequisite['complete'] and prerequisite['checkpoint_count']==12
        assert prerequisite['source_hashes']==source_hashes()
    started=time.perf_counter()
    expected=12 if stage=='base' else 90
    summary=dict(stage=stage,complete=False,checkpoint_count=0,expected_checkpoints=expected,
                 optimizer_stages=0,expected_optimizer_stages=expected,workers=workers,
                 source_hashes=source_hashes(),rows=[],errors=[],wall_seconds=0.,
                 scope='Training and validation only; no test scoring')
    directory=ROOT/'manifests';directory.mkdir(parents=True,exist_ok=True)
    output=directory/(stage+'.json')
    output.write_text(json.dumps(summary,indent=2)+'\n')
    rows=[];errors=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(_group,task,seed,stage):(task,seed) for task in TASK_IDS for seed in SEEDS}
        for future in as_completed(futures):
            group=futures[future]
            try:rows.extend(future.result())
            except Exception as exc:
                errors.append(dict(task=group[0],seed=group[1],error=repr(exc)))
                print(json.dumps({'kind':'group_failed','stage':stage,**errors[-1]}),flush=True)
    rows.sort(key=lambda r:(r['task'],r['seed'],r['label']))
    summary.update(rows=rows,errors=errors,checkpoint_count=len(rows),optimizer_stages=len(rows),
                   complete=len(rows)==expected and not errors,wall_seconds=time.perf_counter()-started)
    output.write_text(json.dumps(summary,indent=2)+'\n')
    if rows:
        with (directory/(stage+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps({k:v for k,v in summary.items() if k!='rows'}),flush=True)
    if not summary['complete']:raise RuntimeError('Training stage incomplete')
    return summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=('base','post','all'),required=True)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    if args.workers<1:raise ValueError('Positive worker count required')
    for stage in (('base','post') if args.stage=='all' else (args.stage,)):
        run_stage(stage,args.workers)


if __name__=='__main__':main()
