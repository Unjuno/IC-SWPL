#!/usr/bin/env python3
"""Independent Phase 3 evaluator; never imports the training implementation.

Effective weight matrices are explicitly reconstructed for each finite sign
state. The training implementation instead contracts factor preactivations.
All error comparisons use float64 and independently regenerated inputs.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit

HERE = Path(__file__).resolve().parent
TOL = 1e-9


def target(task, raw):
    u, v = raw[:, 0], raw[:, 1]
    if task == 'smooth2':
        return np.sin(np.pi*u)*np.cos(np.pi*v) + 0.3*u*v + 0.2*u*u
    if task == 'switch2':
        return np.where(v >= 0, np.cos(2*np.pi*u)+0.35*u,
                        np.sin(np.pi*u)-0.35*u)
    raise ValueError(task)


def datasets(task, seed):
    ti = ('smooth2', 'switch2').index(task)
    rng = np.random.default_rng(np.random.SeedSequence([741, seed, ti]))
    raw = {key: rng.uniform(-1, 1, (n, 2)) for key, n in
           [('train', 256), ('val', 512), ('test', 2048), ('audit', 4096)]}
    ood = rng.uniform(-1, 1, (2048, 2))
    ood[:, 0] = rng.choice([-1, 1], len(ood))*rng.uniform(1, 1.5, len(ood))
    raw['ood'] = ood
    raw['fresh'] = np.random.default_rng(np.random.SeedSequence(
        [553099, seed, ti])).uniform(-1, 1, (8192, 2))
    raw['probe'] = np.random.default_rng(np.random.SeedSequence(
        [20261128, 3, seed, ti, 0])).uniform(-1, 1, (8192, 2))
    rng = np.random.default_rng(np.random.SeedSequence([20261128, 3, seed, ti, 1]))
    ood_new = rng.uniform(-1, 1, (4096, 2))
    ood_new[:, 0] = rng.choice([-1, 1], len(ood_new))*rng.uniform(1, 1.5, len(ood_new))
    raw['probe_ood'] = ood_new
    all_raw = np.concatenate(list(raw.values()), axis=0)
    if len(np.unique(all_raw, axis=0)) != len(all_raw):
        raise AssertionError('Duplicate raw points across splits')
    tr = raw['train']; yt = target(task, tr)
    xm, xs, ym, ys = tr.mean(0), tr.std(0), yt.mean(), yt.std()
    return {key: (np.column_stack(((value-xm)/xs, np.ones(len(value)))),
                  (target(task, value)-ym)/ys) for key, value in raw.items()}


def fixed_forward(x, pars):
    B, v, b = pars
    return np.tanh(x@B.T)@v + b[0]


def full_box_oracle(x, y, base, rho, chunk=256):
    """Exact per-input coordinate-box optimum; target-aware, not deployable."""
    B, v, b = base
    pieces = []
    for start in range(0, len(x), chunk):
        xx, yy = x[start:start+chunk], y[start:start+chunk]
        z = xx@B.T
        delta = rho*np.abs(xx).sum(axis=1, keepdims=True)
        a, d = np.tanh(z-delta), np.tanh(z+delta)
        lo = np.where(v >= 0, a, d)@v+b[0]
        hi = np.where(v >= 0, d, a)@v+b[0]
        if np.any(lo > hi+1e-12):
            raise AssertionError('Invalid oracle interval')
        pieces.append(np.maximum(np.maximum(lo-yy, yy-hi), 0)**2)
    return float(np.concatenate(pieces).mean())


def independently_evaluate(x, y, base, pars, rho, mode, seed,
                           chunk=256, diagnostics=False):
    B, v, b = base
    center = fixed_forward(x, base)
    if mode in ('base', 'continue', 'resid'):
        prediction = center if mode == 'base' else fixed_forward(x, pars)
        if mode == 'resid':
            prediction = center + prediction
        return {'mse': float(np.mean((prediction-y)**2)),
                'success': float(np.mean(np.abs(prediction-y) <= .5)),
                '_point_loss': (prediction-y)**2}
    U, C = pars
    A = np.asarray(U, dtype=np.float64)*rho
    k, m, q = A.shape
    if B.shape != (m, q):
        raise AssertionError('Incompatible perturbation and base shape')
    half = np.abs(A).sum(axis=0)
    violation = max(0., float(half.max()-rho))
    if violation > 1e-12:
        raise AssertionError(f'Coordinate bound violated by {violation}')
    pp = expit((x[:, -1:] if mode == 'uncond' else x)@C.T)
    signs = list(itertools.product([-1., 1.], repeat=k))
    nstates = len(signs)
    outputs = np.empty((len(x), nstates), dtype=np.float64)
    prob = np.empty_like(outputs)
    mean_weights = np.empty(len(x), dtype=np.float64)
    break_units = np.empty(len(x), dtype=np.float64) if diagnostics else None
    lower_bound_loss = np.empty(len(x), dtype=np.float64)
    probability_error = 0.
    weight_shift_square_sum = 0.
    for start in range(0, len(x), chunk):
        end = min(start+chunk, len(x)); xx=x[start:end]; p=pp[start:end]
        hm = np.zeros((len(xx), m)); hs = np.zeros_like(hm)
        for si, s in enumerate(signs):
            weight = B.copy()
            for factor, direction in zip(A, s):
                weight += direction*factor
            hidden = np.tanh(xx@weight.T)
            outputs[start:end, si] = hidden@v+b[0]
            pr = np.prod(np.where(np.asarray(s)[None, :] > 0, p, 1-p), axis=1)
            prob[start:end, si] = pr
            if diagnostics:
                hm += pr[:, None]*hidden
                hs += pr[:, None]*hidden*hidden
        probability_error = max(probability_error,
            float(np.max(np.abs(prob[start:end].sum(axis=1)-1))))
        # Construct the input-specific mean matrix, independently of root's
        # factor-preactivation contraction. At most chunk*m*q numbers.
        mean_matrix = np.broadcast_to(B, (len(xx), m, q)).copy()
        for j, factor in enumerate(A):
            mean_matrix += (2*p[:, j]-1)[:, None, None]*factor[None]
        weight_shift_square_sum += float(np.sum((mean_matrix-B[None])**2))
        mean_hidden = np.tanh(np.sum(mean_matrix*xx[:, None, :], axis=2))
        mean_weights[start:end] = mean_hidden@v+b[0]
        movement = np.minimum(np.abs(xx)@half.T, 2)@np.abs(v)
        lower_bound_loss[start:end] = np.maximum(
            np.abs(center[start:end]-y[start:end])-movement, 0)**2
        if diagnostics:
            break_units[start:end] = (hm@v+b[0]-y[start:end])**2 + (hs-hm*hm)@(v*v)
    errors2 = (outputs-y[:, None])**2
    random_risk = float(np.mean(np.sum(prob*errors2, axis=1)))
    ensemble = np.sum(prob*outputs, axis=1)
    ensemble_mse = float(np.mean((ensemble-y)**2))
    variance = float(np.mean(np.sum(prob*(outputs-ensemble[:, None])**2, axis=1)))
    # Product Bernoulli mode is componentwise sign(p-.5), ties choose +1.
    map_idx = (pp >= .5)@2**np.arange(k-1, -1, -1)
    map_prediction = outputs[np.arange(len(x)), map_idx]
    rng = np.random.default_rng(seed)
    draw_idx = None if mode == 'det' else (rng.random(pp.shape) < pp)@2**np.arange(k-1, -1, -1)
    prediction = mean_weights if mode == 'det' else outputs[np.arange(len(x)), draw_idx]
    ref = float(np.sqrt(np.mean(B*B)))
    bound = float(lower_bound_loss.mean())
    box = full_box_oracle(x, y, base, rho, chunk)
    result = {
        'mse': float(np.mean((mean_weights-y)**2)) if mode == 'det' else random_risk,
        'center': float(np.mean((center-y)**2)),
        'meanweight': float(np.mean((mean_weights-y)**2)),
        'map': float(np.mean((map_prediction-y)**2)),
        'oracle': float(np.min(errors2, axis=1).mean()),
        'ensemble_mse': ensemble_mse,
        'output_variance': variance,
        'one_draw': float(np.mean((prediction-y)**2)),
        'success': float(np.mean(np.abs(prediction-y) <= .5)) if mode == 'det' else
                   float(np.mean(np.sum(prob*(errors2 <= .25), axis=1))),
        'half_rms_ratio': float(np.sqrt(np.mean(half*half))/ref),
        'half_max_ratio': float(half.max()/ref),
        'noise_sd_ratio': float(np.sqrt(np.mean(np.sum(
            (4*pp*(1-pp)).mean(axis=0)[:, None, None]*A*A, axis=0)))/ref),
        'p_input_sd': float(np.sqrt(np.mean(pp.var(axis=0)))),
        'p_certainty': float(np.abs(2*pp-1).mean()),
        'lower_bound': bound,
        'box_oracle_mse': box,
        'coordinate_saturation_fraction': float(np.mean(np.abs(U).sum(axis=0) >= 1-1e-6)),
        '_probability_error': probability_error,
        '_decomposition_error': abs(random_risk-ensemble_mse-variance),
        '_bound_violation': violation,
        '_point_loss': (mean_weights-y)**2 if mode == 'det' else np.sum(prob*errors2, axis=1),
        '_point_map_loss': (map_prediction-y)**2,
    }
    if len(x) <= 512:
        result['mean_abs_weight_shift_ratio'] = float(np.sqrt(weight_shift_square_sum/(len(x)*m*q))/ref)
    if diagnostics:
        # Use the same independent RNG after drawing, consistent with the
        # Phase 2 convention if root keeps it. Schema can omit this metric.
        shuffled_prob = prob[rng.permutation(len(x))]
        result['shuffle'] = float(np.mean(np.sum(shuffled_prob*errors2, axis=1)))
        result['break_units'] = float(break_units.mean())
    if result['mse'] < max(bound, box)-1e-9:
        raise AssertionError('Learned-model risk below valid relaxation bound')
    return result


def verify_group(path):
    path = Path(path)
    z = np.load(path, allow_pickle=False)
    rows = json.loads(str(z['rows']))
    if not rows:
        raise AssertionError('Empty group')
    first = rows[0]
    task, seed, width = first['task'], int(first['seed']), int(first['width'])
    data = datasets(task, seed)
    base = [np.asarray(z[f'base_{j}']) for j in range(3)]
    source = path.parent.parent/'phase2_inputs'/'groups'/path.name
    old = np.load(source, allow_pickle=False)
    frozen_errors = [float(np.max(np.abs(base[j]-old[f'base_{j}']))) for j in range(3)]
    if any(e != 0 for e in frozen_errors):
        raise AssertionError('Base differs from archived Phase 2 selected base')
    if any(a.dtype != np.float64 or not np.all(np.isfinite(a)) for a in base):
        raise AssertionError('Base must contain finite float64 arrays')
    nbase = sum(a.size for a in base)
    count = 0; bad = []; max_error = 0.; max_prob = 0.; max_decomp = 0.; max_bound = 0.
    records = []; reproduction = []; seen = set(); history_checks = 0; archived_parameter_checks = 0
    for row in rows:
        if (row['task'], int(row['seed']), int(row['width'])) != (task, seed, width):
            raise AssertionError('Mixed groups')
        key = row['model_key']; mode = row['method']; k = int(row['rank'])
        if key in seen:
            raise AssertionError(f'Duplicate model_key {key}')
        seen.add(key)
        pars = None if mode == 'base' else [np.asarray(z[f'{key}__{j}']) for j in
                range(3 if mode in ('continue', 'resid') else 2)]
        if pars is not None and any(a.dtype != np.float64 or not np.all(np.isfinite(a)) for a in pars):
            raise AssertionError(f'Invalid selected arrays: {key}')
        nstored = nbase if mode == 'base' else (0 if mode == 'continue' else nbase) + sum(a.size for a in pars)
        if int(row['stored_params']) != nstored:
            raise AssertionError(f'Parameter-count mismatch: {key}, {nstored}, {row["stored_params"]}')
        rho = float(row['rho'])
        if mode in ('cond', 'det', 'uncond'):
            if pars[0].shape != (k, width, 3):
                raise AssertionError(f'Unexpected factor shape: {key}')
            if pars[1].shape != (k, 1 if mode == 'uncond' else 3):
                raise AssertionError(f'Unexpected controller shape: {key}')
            normalized_violation = max(0., float(np.abs(pars[0]).sum(axis=0).max()-1))
            if normalized_violation > 1e-12:
                raise AssertionError(f'Normalized bound violation: {key}')
            expected_rho = float(row['cap']) if row['cap_mode'] == 'absolute' else float(row['cap'])*np.sqrt(np.mean(base[0]**2))
            if abs(rho-expected_rho) > 1e-12:
                raise AssertionError(f'Incorrect effective rho: {key}')
            max_bound = max(max_bound, normalized_violation)
        if mode in ('continue', 'resid') and int(row['budget']) == 600 and (mode == 'continue' or k == 2):
            diffs = [float(np.max(np.abs(p-old[f'{mode}_{j}']))) for j,p in enumerate(pars)]
            if max(diffs) > TOL:
                bad.append({'model_key':key,'column':'reproduction_coefficients','max_absolute_error':max(diffs)})
            reproduction.append({'task':task,'width':width,'seed':seed,'method':mode,
                                 'model_key':key,'origin':row['origin'],
                                 'max_coefficient_error':max(diffs)})
        model_max = 0.
        if row['origin'] != 'phase2_archive':
            hkey = key.rsplit('_b', 1)[0]+'_b0__history'
            hist = np.asarray(z[hkey]); hist = hist[hist[:, 0] <= int(row['budget'])]
            if hist.ndim != 2 or hist.shape[1] != 2 or len(hist) == 0:
                raise AssertionError(f'Invalid validation history: {key}')
            min_index = int(np.argmin(hist[:, 1])); selected_step = int(hist[min_index, 0])
            if int(row['best_step']) != selected_step:
                raise AssertionError(f'Best step is not earliest cumulative validation minimum: {key}')
            err = abs(float(row['val_mse'])-float(hist[min_index, 1]))
            history_checks += 1; count += 1; max_error=max(max_error,err)
            if err > TOL:
                bad.append({'model_key':key,'column':'history_selected_val','absolute_error':err})
        else:
            if mode == 'base':
                original = [old[f'base_{j}'] for j in range(3)]
                selected = base
            elif mode in ('continue','resid'):
                original = [old[f'{mode}_{j}'] for j in range(3)]
                selected = pars
            else:
                okey = f'k{k}_{float(row["cap"]):g}_{mode}'
                original = [old[okey+'_U'],old[okey+'_C']]
                selected = pars
            if any(not np.array_equal(a,b) for a,b in zip(original,selected)):
                raise AssertionError(f'Archived reference parameters changed: {key}')
            archived_parameter_checks += 1
            if mode == 'base':
                hkey = 'base_history'
            elif mode in ('continue', 'resid'):
                hkey = mode+'_history'
            else:
                hkey = f'k{k}_{float(row["cap"]):g}_{mode}_history'
            hist = np.asarray(old[hkey]); min_index=int(np.argmin(hist[:, 1]))
            if int(row['best_step']) != int(hist[min_index,0]):
                raise AssertionError(f'Archived best step mismatch: {key}')
            err=abs(float(row['val_mse'])-float(hist[min_index,1]))
            history_checks += 1;count += 1;max_error=max(max_error,err)
            if err > TOL:
                bad.append({'model_key':key,'column':'archived_history_selected_val','absolute_error':err})
        for split in ('val', 'probe', 'probe_ood'):
            xx, yy = data[split]
            vals = independently_evaluate(xx, yy, base, pars, rho, mode,
                    seed+867, diagnostics=(split == 'probe' and mode != 'det'))
            for metric, val in vals.items():
                if metric.startswith('_'):
                    continue
                column = split+'_'+metric
                if column not in row:
                    # Root may omit optional diagnostics, but all recorded ones
                    # are checked. Coverage is separately enumerated below.
                    continue
                error = abs(float(row[column])-float(val))
                count += 1; max_error = max(max_error, error); model_max=max(model_max,error)
                if not np.isfinite(error) or error > TOL:
                    bad.append({'model_key':key,'column':column,'recorded':row[column],
                                'recomputed':float(val),'absolute_error':error})
            recorded_metrics = [name[len(split)+1:] for name in row if name.startswith(split+'_')
                                and not (split == 'probe' and name.startswith('probe_ood_'))]
            unchecked = sorted(set(recorded_metrics)-set(vals))
            if unchecked:
                bad.append({'model_key':key,'split':split,'unverified_metric_names':unchecked})
            if mode in ('cond', 'det', 'uncond'):
                max_prob=max(max_prob,vals['_probability_error'])
                max_decomp=max(max_decomp,vals['_decomposition_error'])
                max_bound=max(max_bound,vals['_bound_violation'])
            if split == 'probe':
                saved_losses=np.asarray(z[f'{key}__probe_loss'])
                if saved_losses.shape != (len(xx),):
                    raise AssertionError(f'Invalid saved probe loss shape: {key}')
                error=float(np.max(np.abs(saved_losses-vals['_point_loss'])))
                count += len(xx);max_error=max(max_error,error);model_max=max(model_max,error)
                if not np.isfinite(error) or error > TOL:
                    bad.append({'model_key':key,'column':'saved_probe_loss',
                                'max_absolute_error':error})
                if mode in ('cond', 'uncond'):
                    saved_map=np.asarray(z[f'{key}__probe_map_loss'])
                    if saved_map.shape != (len(xx),):
                        raise AssertionError(f'Invalid saved MAP loss shape: {key}')
                    error=float(np.max(np.abs(saved_map-vals['_point_map_loss'])))
                    count += len(xx);max_error=max(max_error,error);model_max=max(model_max,error)
                    if not np.isfinite(error) or error > TOL:
                        bad.append({'model_key':key,'column':'saved_probe_map_loss',
                                    'max_absolute_error':error})
        records.append({name:row[name] for name in
            ('task','width','seed','model_key','method','rank','cap_mode','cap','rho','budget','origin')})
        records[-1].update({'max_abs_error':model_max,'probe_mse':row['probe_mse']})
    return {'group':path.name,'models':len(rows),'numeric_items':count,'history_checks':history_checks,
            'max_abs_error':max_error,'max_probability_error':max_prob,
            'max_decomposition_error':max_decomp,'max_bound_violation':max_bound,
            'frozen_base_max_error':max(frozen_errors),'archived_parameter_checks':archived_parameter_checks,'bad':bad,
            'verified':records,'reproduction':reproduction,
            'split_sizes':{k:len(v[0]) for k,v in data.items()}}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=HERE)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--limit-groups',type=int,default=0,
                        help='Debug only: verify first N sorted groups')
    args=parser.parse_args()
    files=sorted(p for p in (args.out/'groups').glob('*.npz') if not p.name.endswith('.partial.npz'))
    if args.limit_groups:
        files=files[:args.limit_groups]
    if not files:
        raise RuntimeError('No saved groups are available')
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(verify_group,p) for p in files]
        for i,future in enumerate(as_completed(futures),1):
            result=future.result();results.append(result)
            print(f'Verified {i}/{len(files)} groups; {sum(r["models"] for r in results)} models',flush=True)
    results.sort(key=lambda r:r['group'])
    verified=[r for g in results for r in g['verified']]
    reproduced=[r for g in results for r in g['reproduction']]
    errors=[r for g in results for r in g['bad']]
    summary={
        'groups':len(results), 'models':len(verified),
        'numeric_items':sum(r['numeric_items'] for r in results),
        'history_checks':sum(r['history_checks'] for r in results),
        'max_abs_error':max(r['max_abs_error'] for r in results),
        'max_probability_error':max(r['max_probability_error'] for r in results),
        'max_decomposition_error':max(r['max_decomposition_error'] for r in results),
        'max_bound_violation':max(r['max_bound_violation'] for r in results),
        'frozen_base_max_error':max(r['frozen_base_max_error'] for r in results),
        'archived_parameter_checks':sum(r['archived_parameter_checks'] for r in results),
        'reproduction_models':len(reproduced),
        'fresh_reproduction_models':sum(r['origin']=='phase3_reproduction' for r in reproduced),
        'fresh_reproduction_max_coefficient_error':max((r['max_coefficient_error'] for r in reproduced if r['origin']=='phase3_reproduction'),default=0),
        'reproduction_max_coefficient_error':max((r['max_coefficient_error'] for r in reproduced),default=0),
        'bad_count':len(errors), 'errors':errors[:100],
        'numerical_tolerance':TOL,
        'scope':'partial debugging subset' if args.limit_groups else 'all available saved groups',
        'expected_complete_groups':40,'expected_complete_models':750,
        'complete':len(results)==40 and len(verified)==750,
        'split_sizes':results[0]['split_sizes'],
        'independent_implementation':True,
        'finite_state_evaluation':'Explicit effective matrices; all 2**K sign states',
        'notes':['No imports from training or phase2_core.',
                 'The coordinate-box oracle uses targets and is not a deployable predictor.',
                 'Risk decomposition verified for the hypothetical random distribution even for separately trained deterministic models.']
    }
    name='_partial' if args.limit_groups else ''
    (args.out/f'verification_phase3{name}.json').write_text(json.dumps(summary,indent=2))
    pd.DataFrame(verified).to_csv(args.out/f'verified_phase3{name}.csv',index=False)
    pd.DataFrame(reproduced).to_csv(args.out/f'reproduction_phase3{name}.csv',index=False)
    checks=[{k:v for k,v in r.items() if k not in ('bad','verified','reproduction','split_sizes')}
            for r in results]
    pd.DataFrame(checks).to_csv(args.out/f'verification_groups{name}.csv',index=False)
    print(json.dumps(summary,indent=2),flush=True)
    if errors or summary['max_probability_error']>1e-12 or summary['max_decomposition_error']>1e-10:
        raise AssertionError('Independent verification failed; see verification JSON')

if __name__ == '__main__':
    main()
