"""Fixed post-hoc mechanism diagnostics on the 2026-11-29 development fits.

No fitting, task selection, or new test performance claim is performed here.
The input-conditioned policy amplitude curve and a common-weight-direction
loss slice are deliberately distinct experiments.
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
import platform
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits, threadpool_info

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / 'icswpl_pilot_v1'
sys.path.insert(0, str(PREVIOUS))
from core import BaseSpec, PerturbationModel, base_forward, base_loss_grad

OUT = ROOT / 'mechanism'
SPEC = BaseSpec(2, 16)
TASKS = ('quartic', 'sine')
SEEDS = (100, 101, 102)
CAPS = (.10, .50)
AMPLITUDES = (0., .1, .25, .5, .75, 1.)
STEPS = (-1., -.5, -.25, -.1, 0., .1, .25, .5, 1.)
DRAWS = 128
CHUNK = 32
HESSIAN_STEPS = (1.e-4, 3.e-5)


def filehash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def independent_effective_forward(theta, x):
    """Same flat order as archived core; no call to its effective_forward."""
    d, m = SPEC.d, SPEC.m
    weights = theta[..., :m*d].reshape(len(x), theta.shape[1], m, d)
    hidden_bias = theta[..., m*d:m*(d+1)]
    readout = theta[..., m*(d+1):m*(d+2)]
    logits = np.sum(weights*x[:, None, None, :], axis=-1)+hidden_bias
    return (np.tanh(logits)*readout).sum(-1)+theta[..., -1]


def stream(task, seed, split, code):
    return np.random.default_rng(np.random.SeedSequence(
        [20261202, TASKS.index(task), seed, ('train', 'val').index(split), code]))


def mean_and_se(loss):
    # Replications are independent noise arrays on the SAME fixed input set.
    reps = loss.mean(axis=0)
    return float(reps.mean()), float(reps.std(ddof=1)/math.sqrt(len(reps)))


def policy_probe(task, seed, mode, cap, stage, model, phi, data, split):
    x, y = data['x_'+split], data['y_'+split]
    rng = stream(task, seed, split, 7200)
    n = len(x)
    pred = np.empty((len(AMPLITUDES), n, DRAWS))
    weight_second = np.zeros(len(AMPLITUDES))
    max_bound_violation = np.zeros(len(AMPLITUDES))
    saturation_count = 0
    total_weight_values = 0
    noise_rms_sum = 0.
    mu_squared_sum = 0.
    amplitude_squared_sum = 0.
    forward_max_error = 0.
    symmetry_max_error = 0.
    for lo in range(0, n, CHUNK):
        hi = min(lo+CHUNK, n)
        xc = x[lo:hi]
        e = rng.normal(size=(hi-lo, DRAWS, SPEC.P))
        dist = model.distribution(phi, xc)
        mu, s, A = dist['mu'], dist['s'], dist['A']
        unit = np.tanh(np.matmul(e, A.transpose(0, 2, 1)))
        fluct = s[:, None, :]*unit
        noise_rms_sum += float(np.sum(fluct**2))
        mu_squared_sum += float(np.sum(mu**2))
        amplitude_squared_sum += float(np.sum(s**2))
        saturation_count += int(np.count_nonzero(np.abs(unit) >= .99))
        total_weight_values += unit.size
        for k, alpha in enumerate(AMPLITUDES):
            delta = mu[:, None, :] + alpha*fluct
            theta = model.theta0[None, None, :] + delta
            pred[k, lo:hi] = independent_effective_forward(theta, xc)
            weight_second[k] += float(np.sum((alpha*fluct)**2))
            max_bound_violation[k] = max(max_bound_violation[k],
                float(np.maximum(np.abs(delta)-model.caps, 0.).max()))
        # Only one small chunk needed to compare distinct forward code paths.
        if lo == 0:
            p = model.forward(phi, xc, e)
            forward_max_error = float(np.max(np.abs(p-pred[-1, lo:hi])))
            p0 = model.forward(phi, xc, mean_only=True)
            forward_max_error = max(forward_max_error,
                float(np.max(np.abs(p0-pred[0, lo:hi]))))
            negative = s[:, None, :]*np.tanh(np.matmul(-e, A.transpose(0, 2, 1)))
            symmetry_max_error = float(np.max(np.abs(fluct+negative)))
    assert forward_max_error < 1.e-11
    assert symmetry_max_error < 1.e-12
    assert max_bound_violation.max() < 1.e-12
    base_pred = base_forward(SPEC, model.theta0, x)
    base_mse = float(np.mean((base_pred-y)**2))
    mean_weight_mse = float(np.mean((pred[0, :, 0]-y)**2))
    if mode == 'S0':
        assert np.max(np.abs(pred[0]-base_pred[:, None])) < 1.e-11
    all_losses = (pred-y[None, :, None])**2
    reference = all_losses[-1]
    rows = []
    for k, alpha in enumerate(AMPLITUDES):
        p = pred[k]
        losses = all_losses[k]
        mean_pred = p.mean(1)
        var0 = p.var(axis=1, ddof=0)
        var1 = p.var(axis=1, ddof=1)
        bias2 = (mean_pred-y)**2
        mse, se = mean_and_se(losses)
        diff_to_full, paired_se = mean_and_se(losses-reference)
        diff_to_mean, paired_se_to_mean = mean_and_se(losses-all_losses[0])
        decomp = float(np.max(np.abs(losses.mean(1)-bias2-var0)))
        assert decomp < 1.e-10
        rows.append(dict(task=task, seed=seed, mode=mode, cap=cap, stage=stage,
            split=split, alpha=alpha, n_inputs=n, draws=DRAWS,
            mse=mse, conditional_mc_se=se, base_mse=base_mse,
            ratio_to_base=mse/base_mse, mean_weight_mse=mean_weight_mse,
            ratio_to_mean_weights=mse/mean_weight_mse,
            delta_mse_vs_alpha1=diff_to_full, paired_mc_se_vs_alpha1=paired_se,
            delta_mse_vs_alpha0=diff_to_mean, paired_mc_se_vs_alpha0=paired_se_to_mean,
            finite_r_bias2=float(bias2.mean()), finite_r_prediction_variance_ddof0=float(var0.mean()),
            unbiased_prediction_variance_est=float(var1.mean()),
            unbiased_bias2_est=float(np.mean(bias2-var1/DRAWS)),
            expected_prediction_minus_mean_weight_rms=float(np.sqrt(np.mean((mean_pred-pred[0, :, 0])**2))),
            weight_noise_rms=float(np.sqrt(weight_second[k]/(n*DRAWS*SPEC.P))),
            base_weight_rms=float(np.sqrt(np.mean(model.theta0**2))),
            actual_mean_shift_rms=float(np.sqrt(mu_squared_sum/(n*SPEC.P))),
            amplitude_rms=float(np.sqrt(amplitude_squared_sum/(n*SPEC.P))),
            tanh_saturation_fraction=saturation_count/total_weight_values,
            max_bound_violation=float(max_bound_violation[k]),
            max_finite_r_decomposition_residual=decomp,
            reference_forward_max_error=forward_max_error,
            antithetic_weight_symmetry_max_error=symmetry_max_error,
            note='development train/val diagnostic; no fitting or held-out claim'))
    key = f'{task}_{seed}_{mode}_cap{cap:.2f}_{stage}_{split}'
    np.savez_compressed(OUT/'arrays'/(key+'.npz'),
        per_input_losses=all_losses.mean(2), per_draw_losses=all_losses.mean(1),
        per_input_mean_predictions=pred.mean(2), per_input_prediction_var0=pred.var(axis=2),
        base_predictions=base_pred, mean_weight_predictions=pred[0, :, 0],
        alphas=np.asarray(AMPLITUDES), y=y)
    return rows


def dependence_probe(task, seed, model, phi, data, split):
    x, y = data['x_'+split], data['y_'+split]
    n = len(x)
    permutation = stream(task, seed, split, 7201).permutation(n)
    noise = stream(task, seed, split, 7202)
    preds = np.empty((3, n, DRAWS))
    for lo in range(0, n, CHUNK):
        hi = min(lo+CHUNK, n)
        e = noise.normal(size=(hi-lo, DRAWS, SPEC.P))
        for index, context, independent in (
            (0, x[lo:hi], False), (1, x[permutation[lo:hi]], False),
            (2, x[lo:hi], True)):
            dist = model.distribution(phi, context)
            A = dist['A']
            pre = e*np.linalg.norm(A, axis=2)[:, None, :] if independent else np.matmul(e, A.transpose(0,2,1))
            delta = dist['mu'][:, None, :]+dist['s'][:, None, :]*np.tanh(pre)
            preds[index, lo:hi] = independent_effective_forward(model.theta0[None,None,:]+delta, x[lo:hi])
    losses = (preds-y[None,:,None])**2
    rows = []
    original = float(losses[0].mean())
    for k, name in enumerate(('original', 'input_context_shuffled', 'marginal_preserving_independent')):
        mse, se = mean_and_se(losses[k])
        delta, paired = mean_and_se(losses[k]-losses[0])
        rows.append(dict(task=task, seed=seed, mode='S0', cap=.50, stage='selected',
            split=split, diagnostic=name, mse=mse, conditional_mc_se=se,
            ratio_to_original=mse/original, delta_mse_vs_original=delta,
            paired_mc_se_vs_original=paired, n_inputs=n, draws=DRAWS,
            note='same fitted model intervention; not a retrained independence control'))
    np.savez_compressed(OUT/'arrays'/f'{task}_{seed}_dependence_{split}.npz',
        per_input_losses=losses.mean(2), per_draw_losses=losses.mean(1), permutation=permutation)
    return rows


def hessian(theta, x, y, relative_step):
    h = relative_step*np.maximum(1., np.abs(theta))
    H = np.empty((SPEC.P, SPEC.P))
    for j in range(SPEC.P):
        plus, minus = theta.copy(), theta.copy()
        plus[j] += h[j]; minus[j] -= h[j]
        H[:, j] = (base_loss_grad(SPEC, plus, x, y)[1]-base_loss_grad(SPEC, minus, x, y)[1])/(2*h[j])
    return (H+H.T)/2, float(np.linalg.norm(H-H.T, ord=2))


def common_direction_probe(task, seed, theta, data):
    hrows, drows = [], []
    matrices = {}
    for split in ('train', 'val'):
        x, y = data['x_'+split], data['y_'+split]
        hm = [hessian(theta, x, y, h) for h in HESSIAN_STEPS]
        diff = float(np.linalg.norm(hm[0][0]-hm[1][0], ord=2))
        threshold = max(1.e-7, 10*diff)
        for (h, (H, asym)) in zip(HESSIAN_STEPS, hm):
            eig = np.linalg.eigvalsh(H)
            loss, grad = base_loss_grad(SPEC, theta, x, y)
            hrows.append(dict(task=task, seed=seed, split=split, step=h,
                base_mse=loss, gradient_l2=float(np.linalg.norm(grad)),
                min_eigenvalue=float(eig[0]), max_eigenvalue=float(eig[-1]),
                negative_count_at_threshold=int(np.count_nonzero(eig < -threshold)),
                eigenvalue_threshold=threshold, step_sensitivity_spectral_norm=diff,
                unsymmetrized_antisymmetry_spectral_norm=asym,
                note='numerical local curvature at selected base; no stationary-point certification'))
        matrices[split] = hm[-1][0]
    # The directions are selected from TRAIN curvature, then used unchanged on
    # both train and val. They are common to every example, unlike the policy.
    direction_rng = np.random.default_rng(np.random.SeedSequence([20261202,TASKS.index(task),seed,7203]))
    random_direction = direction_rng.normal(size=SPEC.P)
    for cap in CAPS:
        model = PerturbationModel(SPEC, theta, 'S0', kappa=cap)
        scaled_H = model.caps[:,None]*matrices['train']*model.caps[None,:]
        eig, vec = np.linalg.eigh(scaled_H)
        vectors = {'train_cap_metric_min_eigenvector':vec[:,0], 'fixed_random_direction':random_direction}
        for name, v in vectors.items():
            # Unit infinity norm in coordinate-cap units; |t|<=1 respects cap.
            d = model.caps*v/np.max(np.abs(v))
            for split in ('train','val'):
                x, y = data['x_'+split], data['y_'+split]
                base_loss, g = base_loss_grad(SPEC, theta, x, y)
                directional_grad = float(g @ d)
                curvature = float(d @ matrices[split] @ d)
                for t in STEPS:
                    pred = base_forward(SPEC, theta+t*d, x)
                    loss = float(np.mean((pred-y)**2))
                    second_order = base_loss+t*directional_grad+.5*t*t*curvature
                    drows.append(dict(task=task, seed=seed, split=split, cap=cap,
                        direction=name, t=t, mse=loss, base_mse=base_loss,
                        ratio_to_base=loss/base_loss, first_derivative=directional_grad,
                        second_derivative=curvature, quadratic_approximation=second_order,
                        taylor_residual=loss-second_order,
                        max_abs_delta_over_cap=float(np.max(np.abs(t*d)/model.caps)),
                        perturbation_rms=float(np.sqrt(np.mean((t*d)**2))),
                        note='one common effective weight vector for all inputs; finite direction scan'))
        np.savez_compressed(OUT/'arrays'/f'{task}_{seed}_curvature_cap{cap:.2f}.npz',
            train_hessian=matrices['train'], val_hessian=matrices['val'],
            cap_metric_eigenvalues=eig, cap_metric_min_eigenvector=vec[:,0],
            random_direction=random_direction, caps=model.caps, theta0=theta)
    return hrows, drows


def job(task, seed):
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        folder = PREVIOUS/'results'/f'{task}_{seed}'
        data = dict(np.load(folder/'data.npz', allow_pickle=False))
        b = dict(np.load(folder/'B.npz', allow_pickle=False))
        theta = b['phi']
        prows, arows = [], []
        for cap in CAPS:
            for mode in ('S0','S'):
                checkpoint = folder/f'{mode}_cap{cap:.2f}_init0.20.npz'
                c = dict(np.load(checkpoint, allow_pickle=False))
                assert np.array_equal(c['theta0'], theta)
                assert str(c['core_sha256']) == filehash(PREVIOUS/'core.py')
                model = PerturbationModel(SPEC, theta, mode, kappa=cap, init_scale=.20)
                for stage, key in (('initial','initial_phi'), ('selected','phi')):
                    for split in ('train','val'):
                        prows += policy_probe(task,seed,mode,cap,stage,model,c[key],data,split)
                if cap == .50 and mode == 'S0':
                    for split in ('train','val'):
                        arows += dependence_probe(task,seed,model,c['phi'],data,split)
        hrows, drows = common_direction_probe(task,seed,theta,data)
    print(json.dumps({'kind':'mechanism_group_done','task':task,'seed':seed,
        'policy_rows':len(prows),'wall_seconds':time.perf_counter()-started}),flush=True)
    return prows,arows,hrows,drows


def plots(policy, directions):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
    for row,task in enumerate(TASKS):
        for col,mode in enumerate(('S0','S')):
            ax = axs[row,col]
            for cap,color in ((.10,'#245baa'),(.50,'#b04c00')):
                z = policy[(policy.task==task)&(policy['mode']==mode)&(policy.cap==cap)&
                    (policy.stage=='selected')&(policy.split=='val')]
                a=z.groupby('alpha').ratio_to_mean_weights.agg(['median','min','max'])
                ax.plot(a.index,a['median'],marker='o',color=color,label=f'cap {cap:.2f}')
                ax.fill_between(a.index,a['min'],a['max'],color=color,alpha=.15)
            ax.axhline(1,color='gray',lw=1,ls='--')
            ax.set_title(f'{task}: {mode}')
            ax.set_xlabel('Noise amplitude multiplier (mean shift held fixed)')
            ax.set_ylabel('Validation single-draw MSE / mean-weight MSE')
            ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Input-conditioned policy amplitude response\nSelected development models; 128 iid draws/input; median and seed range (n=3)')
    fig.savefig(OUT/'policy_amplitude.png',dpi=170);fig.savefig(OUT/'policy_amplitude.svg');plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
    for row,task in enumerate(TASKS):
        for col,split in enumerate(('train','val')):
            ax=axs[row,col]
            for name,color in (('train_cap_metric_min_eigenvector','#245baa'),('fixed_random_direction','#b04c00')):
                z=directions[(directions.task==task)&(directions.split==split)&(directions.cap==.5)&(directions.direction==name)]
                a=z.groupby('t').ratio_to_base.agg(['median','min','max'])
                ax.plot(a.index,a['median'],marker='o',color=color,label=name.replace('_',' '))
                ax.fill_between(a.index,a['min'],a['max'],color=color,alpha=.15)
            ax.axhline(1,color='gray',lw=1,ls='--');ax.set_yscale('log')
            ax.set_title(f'{task}: {split}, cap=0.50')
            ax.set_xlabel('Signed distance in a fixed cap-normalized direction')
            ax.set_ylabel('MSE / frozen-base MSE');ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.suptitle('Common-weight loss slices (same weights for all inputs)\nDirections chosen from train Hessian or fixed RNG; median and seed range (n=3)')
    fig.savefig(OUT/'common_weight_slices.png',dpi=170);fig.savefig(OUT/'common_weight_slices.svg');plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True);(OUT/'arrays').mkdir(exist_ok=True)
    protocol={'date_jst':'2026-12-02','purpose':'post-hoc development mechanism diagnosis, no fitting',
        'tasks':TASKS,'seeds':SEEDS,'caps':CAPS,'modes':['S0','S'],
        'states':['initial','selected'],'splits':['train','val'],'draws_per_input':DRAWS,
        'alphas':AMPLITUDES,'common_direction_steps':STEPS,'hessian_difference_steps':HESSIAN_STEPS,
        'common_random_numbers':True,'parameter_unit':'dimensionless after train standardization',
        'mc_se':'SD of paired noise-replication means / sqrt(R), conditional on fixed inputs',
        'prediction_decomposition':'finite-R squared prediction-mean error + ddof0 variance equals empirical mean loss; ddof1 bias corrections also recorded',
        'hypotheses':['S0 gain can persist at a fixed base through finite amplitude input-conditioned perturbations',
            'mean-shift S may not benefit from nonzero inference noise',
            'correlation/context intervention may degrade the same fitted distribution'],
        'cautions':['A policy curve is not a common-weight loss slice',
            'negative local curvature does not specify the whole loss landscape',
            'nonzero gradient means a stationary local minimum has not been established',
            'selected validation checkpoints are reused: no fresh generalization claim',
            'no alpha greater than1 and no outside-cap scan'],
        'core_sha256':filehash(PREVIOUS/'core.py'),'source_sha256':filehash(__file__),
        'python':platform.python_version(),'numpy':np.__version__,'workers':args.workers}
    (OUT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2)+'\n')
    started=time.perf_counter();groups=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(job,t,s) for t in TASKS for s in SEEDS]
        for f in concurrent.futures.as_completed(futures):groups.append(f.result())
    frames=[pd.DataFrame([r for g in groups for r in g[i]]) for i in range(4)]
    for df,name in zip(frames,('policy_amplitude','dependence_interventions','hessian','common_weight_slices')):
        keys=[k for k in ['task','seed','mode','cap','stage','split','alpha','step','direction','t','diagnostic'] if k in df]
        df.sort_values(keys).to_csv(OUT/(name+'.csv'),index=False)
    policy,dependence,hess,directions=frames
    plots(policy,directions)
    summary={'completed':True,'policy_rows':len(policy),'dependence_rows':len(dependence),
        'hessian_rows':len(hess),'direction_rows':len(directions),
        'max_forward_check_error':float(policy.reference_forward_max_error.max()),
        'max_symmetry_error':float(policy.antithetic_weight_symmetry_max_error.max()),
        'max_cap_violation':float(policy.max_bound_violation.max()),
        'max_decomposition_error':float(policy.max_finite_r_decomposition_residual.max()),
        'wall_seconds':time.perf_counter()-started,'source_sha256':filehash(__file__),
        'scope':'train/validation-only post-hoc development mechanism diagnostics; no new fitting'}
    (OUT/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
