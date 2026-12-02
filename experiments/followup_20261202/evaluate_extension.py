"""Paired one-draw-risk evaluation for the fixed IC-SWPL follow-up.

Test noise is explicit, P-dimensional and shared across all arms in a group.
Adaptive precision is computed from paired LOSS differences, never from an
ensemble prediction or a single model's standard error.  Confirmation test
evaluation is gated on the complete 200-trajectory training manifest.
"""
from __future__ import annotations

import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import argparse
import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent/'icswpl_pilot_v1'
OUT = ROOT/'evaluations'
STAGES = ('continuation','strong','structure','confirmation')
TASKS = ('quartic','sine')
SPLITS = ('iid','ood')
DRAW_TARGETS = (32,64,128,256)
NOISE_BLOCK = 32
CHUNK = 128
PROBE_INPUTS = 128
PROBE_DRAWS = 16
EXPECTED = {'continuation':(30,60),'strong':(24,24),'structure':(36,72),'confirmation':(200,200)}


def filehash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scalar(value):
    return value.item() if isinstance(value,np.ndarray) and value.shape == () else value


def noise_rng(task, seed, split, draw_index, probe=False):
    """One RNG per draw over ALL inputs; invariant to input chunk boundaries.

    Read sequential .normal(size=(chunk_n,P)) blocks from each RNG.  There is
    no model/stage/budget in the key, so same task/seed/input data are paired.
    Test streams 810/811 and probe stream830 do not reuse training/val noise.
    """
    code = 830 if probe else 810+SPLITS.index(split)
    return np.random.default_rng(np.random.SeedSequence(
        [20261202,TASKS.index(task),int(seed),code,int(draw_index)]))


def explicit_noise(task, seed, split, n_inputs, draws, P=65, probe=False):
    """Small-scope helper for independent replay; full large arrays optional."""
    return np.stack([noise_rng(task,seed,split,r,probe).normal(size=(n_inputs,P))
                     for r in range(draws)],axis=1)


def load_arm(info):
    import run_extension as training
    path = Path(info['checkpoint_path'])
    if info.get('legacy',False):
        model,phi,payload = training.legacy.load_model(path)
        checkpoint = {key:payload[key].copy() for key in payload.files}
        payload.close()
    else:
        model,phi,checkpoint = training.load_model(path)
    return dict(info,model=model,phi=phi,checkpoint=checkpoint,
                stochastic=model.mode in model.stochastic_modes,
                checkpoint_sha256=filehash(path))


def manifest_groups(stage):
    import run_extension as training
    source = ROOT/'manifests'/f'{stage}.json'
    manifest = json.loads(source.read_text())
    trajectories, checkpoints = EXPECTED[stage]
    if not manifest.get('complete') or manifest.get('errors'):
        raise RuntimeError(f'Training is incomplete; test evaluation refused: {stage}')
    if (manifest['trajectory_count'],manifest['checkpoint_count']) != (trajectories,checkpoints):
        raise RuntimeError('Training manifest counts do not match protocol')
    if manifest.get('source_hashes') != training.source_hashes():
        raise RuntimeError('Training manifest refers to different sources')
    expected_seeds = set(range(200,220)) if stage=='confirmation' else {100,101,102}
    if {r['seed'] for r in manifest['rows']} != expected_seeds:
        raise RuntimeError('Wrong seed set in training manifest')
    grouped = {}
    for row in manifest['rows']:
        path = ROOT/row['path']
        if not path.is_file() or filehash(path) != row['sha256']:
            raise RuntimeError(f'Checkpoint missing or changed: {path}')
        key = (row['task'],row['seed'],row['step'])
        if key not in grouped:
            grouped[key] = dict(stage=stage,task=key[0],seed=key[1],budget=key[2],
                data_path=str(ROOT/row['data_path']),arms=[],training_manifest_sha256=filehash(source))
        grouped[key]['arms'].append(dict(label=row['label'],checkpoint_path=str(path),
            is_reference=False,legacy=False,source_stage=stage))
    for (task,seed,budget),group in grouped.items():
        old = PREVIOUS/'results'/f'{task}_{seed}'
        def add(label,path,legacy,source_stage):
            group['arms'].append(dict(label=label,checkpoint_path=str(path),
                is_reference=True,legacy=legacy,source_stage=source_stage))
        if stage in ('continuation','structure'):
            add('B_frozen',old/'B.npz',True,'legacy')
        if stage == 'strong':
            add('B_frozen',ROOT/'results'/'continuation'/f'{task}_{seed}'/'B_budget16000.npz',False,'continuation')
            add('B_original',old/'B.npz',True,'legacy')
        if stage == 'structure':
            for mode in ('S0','S','D','C'):
                label=mode+'_full'
                if budget==4000:
                    cap=.1 if mode=='C' else .5
                    add(label,old/f'{mode}_cap{cap:.2f}_init0.20.npz',True,'legacy')
                elif budget==8000:
                    add(label,ROOT/'results'/'continuation'/f'{task}_{seed}'/f'{label}_budget08000.npz',False,'continuation')
                else:raise RuntimeError('Unexpected structure checkpoint budget')
        labels=[arm['label'] for arm in group['arms']]
        if len(set(labels)) != len(labels):raise RuntimeError('Duplicate group label')
    return list(grouped.values())


def pair_definitions(group, arms):
    labels={a['label'] for a in arms}
    pairs={}
    base='B' if group['stage']=='confirmation' else 'B_frozen'
    def add(arm,ref,mean=False,required=False):
        if arm not in labels or (not mean and ref not in labels) or arm==ref:return
        primary=(group['stage']=='confirmation' and (arm,ref) in
            {('S0_full','B'),('S_full','B'),('S_full','D_full'),('S_full','C_full')})
        pairs[(arm,ref)]=dict(arm=arm,reference=ref,is_mean_weight_diagnostic=mean,
            primary_comparison=primary,precision_required=bool(required or mean or primary))
    for arm in arms:
        if arm['label'] != base:add(arm['label'],base,required=arm['stochastic'])
        if arm['stochastic']:
            add(arm['label'],arm['label']+'__mean_weights',True)
    for name in ('S0_full','S_full'):
        for ref in ('D_full','C_full'):add(name,ref,required=name=='S_full')
    if group['stage']=='strong':add('B_frozen','B_original')
    if group['stage']=='structure':
        for mode in ('S0','S'):
            for suffix in ('independent','rank4','rank8'):
                arm=mode+'_'+suffix
                add(arm,mode+'_full',required=True)
                add(arm,mode+'_independent',required=True)
                for ref in ('D_full','C_full'):add(arm,ref,required=mode=='S')
    return list(pairs.values())


def deterministic_prediction(model,phi,x,mean_only=False):
    result=np.empty(len(x))
    for lo in range(0,len(x),CHUNK):
        hi=min(lo+CHUNK,len(x))
        result[lo:hi]=model.forward(phi,x[lo:hi],mean_only=mean_only)[:,0]
    return result


def initialize_accumulator(arm,x,y):
    mean_pred=deterministic_prediction(arm['model'],arm['phi'],x,mean_only=arm['stochastic'])
    result=dict(stochastic=arm['stochastic'],mean_weight_prediction=mean_pred,
        mean_weight_losses=(mean_pred-y)**2,mean_weight_mse=float(np.mean((mean_pred-y)**2)),
        n=len(x),draws=0,sum_loss=np.zeros(len(x)),sum_pred=np.zeros(len(x)),
        sum_pred2=np.zeros(len(x)),first_draw_losses=np.empty(len(x)),repmeans=[])
    if not arm['stochastic']:
        result.update(draws=1,sum_loss=(mean_pred-y)**2,sum_pred=mean_pred.copy(),
            sum_pred2=mean_pred**2,first_draw_losses=(mean_pred-y)**2,
            repmeans=[float(np.mean((mean_pred-y)**2))])
    return result


def add_noise_repetitions(group,arms,acc,x,y,split,begin,end):
    stoch=[a for a in arms if a['stochastic']]
    for first in range(begin,end,NOISE_BLOCK):
        stop=min(first+NOISE_BLOCK,end)
        generators=[noise_rng(group['task'],group['seed'],split,r) for r in range(first,stop)]
        rep_sums={a['label']:np.zeros(stop-first) for a in stoch}
        for lo in range(0,len(x),CHUNK):
            hi=min(lo+CHUNK,len(x))
            eps=np.stack([rng.normal(size=(hi-lo,65)) for rng in generators],axis=1)
            for arm in stoch:
                label=arm['label']; a=acc[label]
                p=arm['model'].forward(arm['phi'],x[lo:hi],eps)
                losses=(p-y[lo:hi,None])**2
                if not np.isfinite(losses).all():raise FloatingPointError('Nonfinite evaluation')
                a['sum_loss'][lo:hi]+=losses.sum(1)
                a['sum_pred'][lo:hi]+=p.sum(1)
                a['sum_pred2'][lo:hi]+=(p*p).sum(1)
                rep_sums[label]+=losses.sum(0)
                if first==0:a['first_draw_losses'][lo:hi]=losses[:,0]
        for arm in stoch:
            a=acc[arm['label']]
            a['draws']+=stop-first
            a['repmeans'].extend((rep_sums[arm['label']]/len(x)).tolist())


def repetitions(a,R):
    return np.asarray(a['repmeans']) if a['stochastic'] else np.full(R,a['repmeans'][0])


def pair_metrics(definition,acc,R):
    arm=acc[definition['arm']]
    ar=repetitions(arm,R)
    if definition['is_mean_weight_diagnostic']:
        rr=np.full(R,arm['mean_weight_mse'])
        reference_stochastic=False
    else:
        ref=acc[definition['reference']]
        rr=repetitions(ref,R)
        reference_stochastic=ref['stochastic']
    differences=rr-ar
    gain=float(differences.mean())
    se=float(differences.std(ddof=1)/math.sqrt(R)) if R>1 else 0.
    amse=float(ar.mean());rmse=float(rr.mean())
    tau=max(.05*rmse,1.e-4)
    return dict(arm=definition['arm'],reference=definition['reference'],
        is_mean_weight_diagnostic=definition['is_mean_weight_diagnostic'],
        precision_required=definition['precision_required'],
        arm_mse=amse,reference_mse=rmse,ratio=amse/rmse if rmse else float('nan'),
        gain=gain,tau=tau,adjusted_gain=gain-tau,mc_se=se,
        precision_ok=bool(se<=.1*tau),arm_stochastic=arm['stochastic'],
        reference_stochastic=reference_stochastic),differences


def finish_accumulator(a):
    R=a['draws'];n=a['n']
    loss=a['sum_loss']/R;pred=a['sum_pred']/R
    rawvar=a['sum_pred2']/R-pred**2
    if rawvar.min() < -1.e-11:raise FloatingPointError('Negative prediction variance beyond rounding')
    var=np.maximum(rawvar,0.)
    reps=np.asarray(a['repmeans'])
    mse=float(loss.mean())
    return loss,pred,var,reps,dict(mse=mse,
        mc_se=float(reps.std(ddof=1)/math.sqrt(len(reps))) if len(reps)>1 else 0.,
        draws=R,mean_weight_mse=a['mean_weight_mse'],
        mean_weight_gain=mse-a['mean_weight_mse'],
        per_input_median_loss=float(np.median(loss)),per_input_p95_loss=float(np.quantile(loss,.95)),
        first_draw_median_loss=float(np.median(a['first_draw_losses'])),
        first_draw_p95_loss=float(np.quantile(a['first_draw_losses'],.95)),
        first_draw_p99_loss=float(np.quantile(a['first_draw_losses'],.99)),
        prediction_variance_mean=float(var.mean()),n_inputs=n)


def evaluate_split(group,arms,x,y,split,destination,pairs):
    acc={a['label']:initialize_accumulator(a,x,y) for a in arms}
    R=0;history=[];result_pairs=[]
    for target in DRAW_TARGETS:
        add_noise_repetitions(group,arms,acc,x,y,split,R,target)
        R=target
        result_pairs=[pair_metrics(p,acc,R)[0] for p in pairs]
        unmet=[p for p in result_pairs if p['precision_required'] and not p['precision_ok']]
        history.append(dict(draws=R,required_comparisons=len([p for p in pairs if p['precision_required']]),
            unmet=[p['arm']+' vs '+p['reference'] for p in unmet]))
        if not unmet:break
    models={};delta_matrix=[]
    for arm in arms:
        label=arm['label'];a=acc[label]
        losses,pred,var,reps,metric=finish_accumulator(a)
        metric['group_draws']=R
        metric['ensemble_diagnostic_mse']=float(np.mean((pred-y)**2))
        residual=float(np.max(np.abs(losses-(pred-y)**2-var)))
        metric['mse_decomposition_error']=residual
        if residual>1.e-10:raise FloatingPointError('Finite-sample MSE identity failed')
        mp=next((p for p in result_pairs if p['arm']==label and p['is_mean_weight_diagnostic']),None)
        metric['mean_weight_paired_mc_se']=mp['mc_se'] if mp else 0.
        metric['mean_weight_precision_ok']=mp['precision_ok'] if mp else True
        np.savez_compressed(destination/f'{label}_{split}.npz',
            per_input_loss=losses,predmean=pred,predvar=var,repmeans=reps,
            first_draw_losses=a['first_draw_losses'],
            mean_weight_predictions=a['mean_weight_prediction'],
            mean_weight_losses=a['mean_weight_losses'],draws=np.array(a['draws']),
            group_draws=np.array(R),y=y,
            metadata=np.array(json.dumps({'label':label,'checkpoint_sha256':arm['checkpoint_sha256'],
                'stage':group['stage'],'task':group['task'],'seed':group['seed'],'budget':group['budget'],
                'split':split,'source_sha256':filehash(__file__)})))
        models[label]=metric
    rows=[]
    for definition,pair in zip(pairs,result_pairs):
        pair.update(stage=group['stage'],task=group['task'],seed=group['seed'],budget=group['budget'],
            split=split,is_primary=definition['primary_comparison'] and split=='iid',
            n_inputs=len(x),group_draws=R)
        rows.append(pair)
        delta_matrix.append(pair_metrics(definition,acc,R)[1])
    np.savez_compressed(destination/f'paired_{split}.npz',
        replicate_gains=np.asarray(delta_matrix),
        arms=np.asarray([p['arm'] for p in pairs]),references=np.asarray([p['reference'] for p in pairs]),
        precision_required=np.asarray([p['precision_required'] for p in pairs]),
        group_draws=np.array(R))
    return models,rows,history


def parameter_probes(group,arms,data):
    x=data['x_val'][:PROBE_INPUTS]
    eps=explicit_noise(group['task'],group['seed'],'iid',len(x),PROBE_DRAWS,probe=True)
    rows=[]
    for arm in arms:
        c=arm['checkpoint'];model=arm['model']
        for state,key in (('initial','initial_phi'),('selected','phi'),('final','final_phi')):
            if key not in c:continue
            # Legacy B has no trainable phi under its B evaluation wrapper.
            # For its states, construct ordinary model from explicit weights.
            if arm.get('legacy') and str(scalar(c['mode']))=='B':
                from core import PerturbationModel,BaseSpec
                m=PerturbationModel(BaseSpec(2,16),c['theta0'],'C')
            else:m=model
            phi=c[key]
            stochastic=m.mode in m.stochastic_modes
            prediction,aux=m.forward(phi,x,eps if stochastic else None,return_aux=True)
            mu,s,A=aux['mu'],aux['s'],aux['A']
            delta=aux['delta'];noise=delta-mu[:,None,:]
            bounded=m.mode not in ('B','C')
            violation=float(np.maximum(np.abs(delta)-m.caps,0.).max()) if bounded else 0.
            if violation>1.e-12:raise RuntimeError('Probe detects cap violation')
            rownorm=np.linalg.norm(A,axis=2) if A is not None else np.zeros_like(mu)
            near=float(np.mean(np.abs(delta)>=.95*m.caps)) if bounded else 0.
            step=0 if state=='initial' else int(scalar(c['best_step'])) if state=='selected' else int(scalar(c.get('step',np.array(4000))))
            rows.append(dict(stage=group['stage'],task=group['task'],seed=group['seed'],
                label=arm['label'],budget=group['budget'],is_reference=arm['is_reference'],
                state=state,state_step=step,n_inputs=len(x),draws=PROBE_DRAWS if stochastic else 1,
                mu_rms=float(np.sqrt(np.mean(mu**2))),amplitude_rms=float(np.sqrt(np.mean(s**2))),
                noise_rms=float(np.sqrt(np.mean(noise**2))),delta_rms=float(np.sqrt(np.mean(delta**2))),
                latent_row_norm_rms=float(np.sqrt(np.mean(rownorm**2))),
                latent_row_norm_median=float(np.median(rownorm)),
                near_boundary_fraction=near,max_bound_violation=violation,
                prediction_variance_mean=float(np.mean(prediction.var(axis=1))),
                base_rms=float(np.sqrt(np.mean(m.theta0**2))),
                cap_rms=float(np.sqrt(np.mean(m.caps**2))),
                cap_applicable=bounded,
                anchor_role='pretraining_initial_weights' if str(scalar(c['mode']))=='B' else 'posttraining_anchor',
                note='fixed first128 validation inputs and16 draws; developmental state diagnostic'))
    return rows


def evaluate_group(group):
    import run_extension as training
    started=time.perf_counter()
    with threadpool_limits(limits=1):
        destination=OUT/group['stage']/f"{group['task']}_{group['seed']}"/f"budget{group['budget']:05d}"
        destination.mkdir(parents=True,exist_ok=True)
        with np.load(group['data_path'],allow_pickle=False) as source:
            data={k:source[k].copy() for k in source.files}
        datahash=training.data_hash(data)
        arms=[load_arm(a) for a in group['arms']]
        for arm in arms:
            if str(scalar(arm['checkpoint']['data_fingerprint_sha256'])) != datahash:
                raise RuntimeError('Reference and group data differ')
        base='B' if group['stage']=='confirmation' else 'B_frozen'
        anchor=next(a for a in arms if a['label']==base)
        # All posttraining weights in this group must share the selected anchor.
        base_theta=anchor['checkpoint']['phi']
        for arm in arms:
            if arm['label'] not in ('B','B_frozen','B_original'):
                if not np.array_equal(arm['model'].theta0,base_theta):
                    raise RuntimeError('Posttraining anchor mismatch')
        pairs=pair_definitions(group,arms)
        model_metrics={a['label']:{} for a in arms};comparisons=[];history={}
        for split in SPLITS:
            metrics,rows,trace=evaluate_split(group,arms,data['x_'+split],data['y_'+split],split,destination,pairs)
            for label,item in metrics.items():model_metrics[label].update({split+'_'+k:v for k,v in item.items()})
            comparisons.extend(rows);history[split]=trace
        probes=parameter_probes(group,arms,data)
        records=[]
        for arm in arms:
            c=arm['checkpoint'];md=json.loads(str(scalar(c['model_metadata'])))
            P=arm['model'].spec.P
            fixed=int(getattr(arm['model'],'basis_Q',np.empty((P,0))).size)
            trained=md['n_params']
            mode=str(scalar(c['mode']))
            stored=md.get('stored_parameters',trained if mode in ('B','C') else P+trained+fixed)
            row=dict(stage=group['stage'],task=group['task'],seed=group['seed'],
                label=arm['label'],budget=group['budget'],is_reference=arm['is_reference'],
                source_stage=arm['source_stage'],mode=mode,structure=md.get('structure','full'),rank=md.get('rank',0),
                checkpoint_path=str(Path(arm['checkpoint_path']).relative_to(ROOT.parent)),
                checkpoint_sha256=arm['checkpoint_sha256'],best_step=int(scalar(c['best_step'])),
                best_val=float(scalar(c['best_val'])),trainable_params=trained,fixed_params=fixed,stored_params=stored,
                data_fingerprint_sha256=datahash,evaluation_source_sha256=filehash(__file__))
            row.update(model_metrics[arm['label']]);records.append(row)
        summary=dict(complete=True,stage=group['stage'],task=group['task'],seed=group['seed'],budget=group['budget'],
            training_manifest_sha256=group['training_manifest_sha256'],
            evaluation_source_sha256=filehash(__file__),protocol_sha256=filehash(ROOT/'PROTOCOL.md'),
            records=records,comparisons=comparisons,probes=probes,precision_history=history,
            wall_seconds=time.perf_counter()-started)
        temporary=destination/'SUMMARY.json.tmp'
        temporary.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        temporary.replace(destination/'SUMMARY.json')
    print(json.dumps({'kind':'evaluation_group_complete','stage':group['stage'],'task':group['task'],
        'seed':group['seed'],'budget':group['budget'],'models':len(records),
        'draws':{k:v[-1]['draws'] for k,v in history.items()},
        'unmet_pairs':sum(not p['precision_ok'] for p in comparisons),
        'wall_seconds':summary['wall_seconds']}),flush=True)
    return summary


def export_available_summaries():
    summaries=[]
    for path in sorted(OUT.glob('*/*/budget*/SUMMARY.json')):
        s=json.loads(path.read_text())
        if s.get('complete') and s.get('evaluation_source_sha256')==filehash(__file__):summaries.append(s)
    for key,name in (('records','all_models.csv'),('comparisons','paired_comparisons.csv'),('probes','state_probes.csv')):
        rows=[r for s in summaries for r in s[key]]
        if rows:pd.DataFrame(rows).to_csv(OUT/name,index=False)
    return summaries


def self_check():
    # RNG invariance under chunking and extension of the draw count.
    e=explicit_noise('quartic',333,'iid',19,64)
    blocks=[]
    rngs=[noise_rng('quartic',333,'iid',r) for r in range(64)]
    for n in (7,5,7):blocks.append(np.stack([g.normal(size=(n,65)) for g in rngs],axis=1))
    err=float(np.max(np.abs(e-np.concatenate(blocks))))
    assert err==0.
    e32=explicit_noise('quartic',333,'iid',19,32)
    assert np.array_equal(e[:,:32],e32)
    a=e[:,:,0]**2+e[:,:,1];b=.7*a+e[:,:,2]
    # Stored replication means give the same paired SE as direct sample diffs.
    direct=(a-b).mean(0)
    computed=a.mean(0)-b.mean(0)
    se1=direct.std(ddof=1)/8.;se2=computed.std(ddof=1)/8.
    assert abs(se1-se2)<1.e-14
    # Deterministic rows broadcast; they do not invent independent repeats.
    acc={'a':dict(stochastic=True,repmeans=a.mean(0).tolist(),mean_weight_mse=.2),
         'b':dict(stochastic=False,repmeans=[.3],mean_weight_mse=.3)}
    p=dict(arm='a',reference='b',is_mean_weight_diagnostic=False,precision_required=True)
    row,gains=pair_metrics(p,acc,64)
    assert np.allclose(gains,.3-a.mean(0),atol=0,rtol=0)
    assert abs(row['mc_se']-np.std(.3-a.mean(0),ddof=1)/8.)<1.e-14
    # Exercise the accumulator against direct forwards for every new structure.
    # These are newly generated synthetic inputs, not any saved research split.
    import run_extension as training
    theta=training.base_init(training.SPEC,987)
    rng=np.random.default_rng(90210)
    xx=rng.normal(size=(19,2));yy=np.sin(xx[:,0])+xx[:,1]**2
    eps=explicit_noise('quartic',333,'iid',len(xx),64)
    arms=[]
    for mode in ('S0','S','D','C'):
        structures=('full','independent','rank_update') if mode in ('S0','S') else ('full',)
        for structure in structures:
            rank=4 if structure=='rank_update' else 0
            model=training.StructuredPerturbationModel(training.SPEC,theta,mode,
                structure=structure,rank=rank,basis_seed=808 if rank else None)
            phi=model.init(211)
            phi+=rng.normal(scale=.01,size=len(phi))
            arms.append(dict(label=mode+'_'+structure,model=model,phi=phi,
                stochastic=mode in model.stochastic_modes))
    accum={arm['label']:initialize_accumulator(arm,xx,yy) for arm in arms}
    group=dict(task='quartic',seed=333)
    add_noise_repetitions(group,arms,accum,xx,yy,'iid',0,32)
    add_noise_repetitions(group,arms,accum,xx,yy,'iid',32,64)
    accumulator_error=0.
    for arm in arms:
        loss,pred,var,reps,metric=finish_accumulator(accum[arm['label']])
        direct=arm['model'].forward(arm['phi'],xx,eps if arm['stochastic'] else None)
        direct_loss=(direct-yy[:,None])**2
        for actual,expected in ((loss,direct_loss.mean(1)),(pred,direct.mean(1)),
                                (var,direct.var(1)),(reps,direct_loss.mean(0))):
            accumulator_error=max(accumulator_error,float(np.max(np.abs(actual-expected))))
        assert np.array_equal(accum[arm['label']]['first_draw_losses'],direct_loss[:,0])
        assert np.max(np.abs(loss-(pred-yy)**2-var))<1.e-11
    assert accumulator_error<1.e-12
    # The planned precision-driving set is a specification, not result-driven.
    structured_arms=[dict(label=m+'_'+s,stochastic=True)
                     for m in ('S0','S') for s in ('full','independent','rank4','rank8')]
    structured_arms += [dict(label=l,stochastic=False) for l in ('B_frozen','D_full','C_full')]
    defs={(p['arm'],p['reference']):p for p in pair_definitions(dict(stage='structure'),structured_arms)}
    assert defs['S0_rank4','S0_independent']['precision_required']
    assert defs['S_rank8','S_full']['precision_required']
    assert defs['S_rank4','D_full']['precision_required']
    assert not defs['S0_full','D_full']['precision_required']
    assert not defs['S0_rank8','C_full']['precision_required']
    check=dict(passed=True,rng_chunk_error=err,paired_se_error=float(abs(se1-se2)),
               accumulator_error=accumulator_error,structures_checked=len(arms),
               source_sha256=filehash(__file__),scope='synthetic numerical evaluation checks; no real test reads')
    OUT.mkdir(exist_ok=True);(OUT/'self_check.json').write_text(json.dumps(check,indent=2)+'\n')
    print(json.dumps(check),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=STAGES+('all',),default='all')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--self-check',action='store_true')
    args=parser.parse_args()
    if args.self_check:self_check();return
    check=json.loads((OUT/'self_check.json').read_text())
    if not check.get('passed') or check.get('source_sha256') != filehash(__file__):
        raise RuntimeError('Evaluator self-check absent, failed or stale')
    stages=STAGES if args.stage=='all' else (args.stage,)
    # All requested manifests are validated before opening any test inputs.
    groups=[g for stage in stages for g in manifest_groups(stage)]
    started=time.perf_counter();errors=[];done=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(evaluate_group,g):g for g in groups}
        for future in concurrent.futures.as_completed(futures):
            g=futures[future]
            try:done.append(future.result())
            except Exception as exc:errors.append({'stage':g['stage'],'task':g['task'],'seed':g['seed'],'budget':g['budget'],'error':repr(exc)})
    available=export_available_summaries()
    result=dict(complete=len(done)==len(groups) and not errors,requested_stages=list(stages),
        expected_groups=len(groups),completed_groups=len(done),errors=errors,workers=args.workers,
        wall_seconds=time.perf_counter()-started,evaluation_source_sha256=filehash(__file__),
        all_available_groups=len(available),scope='selected checkpoints; single-draw expected losses and paired MC precision')
    (OUT/f'evaluation_{args.stage}_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    if errors:raise RuntimeError('Evaluation groups failed; inspect summary')


if __name__=='__main__':main()
