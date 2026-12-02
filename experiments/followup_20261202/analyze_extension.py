#!/usr/bin/env python3
"""Paired-seed analysis for the frozen IC-SWPL follow-up protocol.

No training, hyperparameter choice, or new data evaluation occurs here.
The primary gate is conditional on separate output verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'analysis'
PRIMARY = [('S0_full', 'B'), ('S_full', 'B'),
           ('S_full', 'D_full'), ('S_full', 'C_full')]
TASKS = ['quartic', 'sine']
SEEDS = list(range(200, 220))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def boolean(series):
    if series.dtype == bool:
        return series
    lookup = {'True': True, 'False': False, 'true': True, 'false': False,
              '1': True, '0': False}
    result = series.astype(str).map(lookup)
    if result.isna().any():
        raise ValueError('Invalid Boolean values')
    return result.astype(bool)


def median_range(values, prefix):
    a = np.asarray(values, dtype=float)
    if len(a) == 0 or not np.isfinite(a).all():
        raise ValueError('Missing or nonfinite effect estimates')
    return {prefix + '_median': float(np.median(a)),
            prefix + '_min': float(a.min()), prefix + '_max': float(a.max())}


def primary_gate(adjusted, complete=True, precision=True, verified=False):
    a = np.sort(np.asarray(adjusted, dtype=float))
    if len(a) != 20 or not np.isfinite(a).all() or not complete:
        return 'UNCERTAIN', 'missing_or_invalid_trials'
    if not verified:
        return 'UNCERTAIN', 'independent_verification_pending_or_failed'
    if not precision:
        return 'UNCERTAIN', 'required_MC_precision_not_met'
    if a[3] > 0:
        return 'PASS', 'fourth_order_statistic_above_zero'
    if a[16] < 0:
        return 'FAIL', 'seventeenth_order_statistic_below_zero'
    return 'UNCERTAIN', 'practical_effect_interval_contains_zero'


def load_tables():
    models = pd.read_csv(ROOT / 'evaluations/all_models.csv')
    pairs = pd.read_csv(ROOT / 'evaluations/paired_comparisons.csv')
    for column in ['is_primary', 'is_mean_weight_diagnostic',
                   'precision_ok', 'precision_required']:
        pairs[column] = boolean(pairs[column])
    models['is_reference'] = boolean(models['is_reference'])
    pkey = ['stage', 'task', 'seed', 'budget', 'split', 'arm', 'reference']
    mkey = ['stage', 'task', 'seed', 'budget', 'label']
    if pairs.duplicated(pkey).any() or models.duplicated(mkey).any():
        raise ValueError('Duplicate trial identity')
    for column, expected in [
        ('gain', pairs.reference_mse - pairs.arm_mse),
        ('tau', np.maximum(.05 * pairs.reference_mse, 1.e-4)),
        ('adjusted_gain', pairs.reference_mse - pairs.arm_mse - pairs.tau),
        ('ratio', pairs.arm_mse / pairs.reference_mse),
    ]:
        if not np.allclose(pairs[column], expected, rtol=1.e-9, atol=1.e-12):
            raise ValueError('Inconsistent paired metric: ' + column)
    if not np.array_equal(pairs.precision_ok, pairs.mc_se <= .1 * pairs.tau):
        raise ValueError('MC precision flag mismatch')
    actual = pairs[pairs.is_primary]
    if len(actual):
        if not ((actual.stage == 'confirmation') & (actual.split == 'iid')).all():
            raise ValueError('Unexpected primary comparison scope')
        if not set(zip(actual.arm, actual.reference)).issubset(set(PRIMARY)):
            raise ValueError('Unexpected primary comparison')
    return models, pairs


def aggregate_models(models):
    rows = []
    keys = ['stage', 'task', 'budget', 'label', 'is_reference']
    for key, group in models.groupby(keys, sort=True):
        row = dict(zip(keys, key))
        row['n_seeds'] = len(group)
        for c in ['iid_mse', 'ood_mse', 'iid_mean_weight_mse',
                  'iid_prediction_variance_mean', 'iid_first_draw_p95_loss',
                  'iid_first_draw_p99_loss', 'ood_first_draw_p99_loss']:
            row.update(median_range(group[c], c))
        for c in ['trainable_params', 'fixed_params', 'stored_params']:
            if group[c].nunique() != 1:
                raise ValueError('Parameter count differs within model condition')
            row[c] = int(group[c].iloc[0])
        row.update(median_range(group.best_step, 'best_step'))
        row['iid_group_draws_min'] = int(group.iid_group_draws.min())
        row['iid_group_draws_max'] = int(group.iid_group_draws.max())
        row['ood_group_draws_min'] = int(group.ood_group_draws.min())
        row['ood_group_draws_max'] = int(group.ood_group_draws.max())
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_pairs(pairs):
    rows = []
    keys = ['stage', 'task', 'budget', 'split', 'arm', 'reference',
            'is_mean_weight_diagnostic', 'is_primary']
    for key, group in pairs.groupby(keys, sort=True):
        row = dict(zip(keys, key))
        row['n_seeds'] = len(group)
        for c in ['ratio', 'gain', 'adjusted_gain', 'mc_se', 'tau']:
            row.update(median_range(group[c], c))
        row['improved_seeds'] = int((group.gain > 0).sum())
        row['practical_improved_seeds'] = int((group.adjusted_gain > 0).sum())
        row['precision_ok_seeds'] = int(group.precision_ok.sum())
        row['precision_required'] = bool(group.precision_required.any())
        row['draws_min'] = int(group.group_draws.min())
        row['draws_max'] = int(group.group_draws.max())
        rows.append(row)
    return pd.DataFrame(rows)


def analyze_primary(pairs, verified):
    rows = []
    for task in TASKS:
        for arm, ref in PRIMARY:
            group = pairs[(pairs.stage == 'confirmation') &
                          (pairs.task == task) & (pairs.split == 'iid') &
                          (pairs.arm == arm) & (pairs.reference == ref)]
            complete = (sorted(group.seed.tolist()) == SEEDS and
                        group.is_primary.all() and
                        (group.budget == 4000).all())
            gate, reason = primary_gate(group.adjusted_gain, complete,
                                       bool(group.precision_ok.all()), verified)
            row = dict(task=task, arm=arm, reference=ref, n_seeds=len(group),
                       decision=gate, reason=reason, complete=complete,
                       independent_verification_passed=verified,
                       precision_ok_seeds=int(group.precision_ok.sum()))
            if len(group):
                for c in ['ratio', 'gain', 'adjusted_gain', 'mc_se', 'tau']:
                    row.update(median_range(group[c], c))
                row['improved_seeds'] = int((group.gain > 0).sum())
                row['practical_improved_seeds'] = int((group.adjusted_gain > 0).sum())
                if complete:
                    for c in ['gain', 'adjusted_gain']:
                        sorted_values = np.sort(group[c].to_numpy())
                        row[c + '_order4'] = float(sorted_values[3])
                        row[c + '_order17'] = float(sorted_values[16])
            rows.append(row)
    return pd.DataFrame(rows)


def plots(models, pairs, primary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'svg.fonttype': 'none'})
    draws_min = int(models[['iid_group_draws','ood_group_draws']].min().min())
    draws_max = int(models[['iid_group_draws','ood_group_draws']].max().max())
    draw_text = str(draws_min) if draws_min == draws_max else f'{draws_min}-{draws_max}'
    note = ('CPU AMD EPYC 9V74; observed 2.596 GHz (not fixed); FP64; '
            f'train batch 64; test one-draw risk estimated with {draw_text} draws/input. '
            'Dots: paired-seed median; bars: observed min-max.')
    colors = {'S0': '#19658c', 'S': '#e48129', 'D': '#7967a4', 'C': '#545454'}

    def save(fig, name):
        fig.text(.01, .015, note, fontsize=7, wrap=True)
        fig.tight_layout(rect=(0, .07, 1, 1))
        for ext in ['png', 'svg']:
            fig.savefig(OUT / (name + '.' + ext), dpi=165)
        plt.close(fig)

    if (primary.n_seeds == 20).all():
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for ax, task in zip(axes, TASKS):
            frame = primary[primary.task == task]
            ylabels = []
            for y, (arm, ref) in enumerate(PRIMARY):
                r = frame[(frame.arm == arm) & (frame.reference == ref)].iloc[0]
                x = r.ratio_median
                ax.errorbar(x, y, xerr=[[x-r.ratio_min], [r.ratio_max-x]],
                            fmt='o', capsize=4, color=colors[arm.split('_')[0]])
                ylabels.append(arm.split('_')[0]+' / '+ref.split('_')[0]+' ('+r.decision+')')
            ax.set_yticks(range(4), ylabels)
            ax.axvline(1, color='#555', ls='--', lw=1)
            ax.set_xscale('log'); ax.invert_yaxis()
            ax.set_xlabel('IID MSE ratio (smaller is better)')
            ax.set_title(task + ': 20 new seeds, 4k updates')
        fig.suptitle('Primary confirmation: gain over base and gain over alternatives')
        save(fig, 'confirmation')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, task in zip(axes, TASKS):
        for mode in ['S0', 'S', 'D', 'C']:
            g = pairs[(pairs.stage == 'continuation') & (pairs.task == task) &
                      (pairs.split == 'iid') & (pairs.arm == mode+'_full') &
                      (pairs.reference == 'B_frozen')]
            if g.empty: continue
            xs, ys, lo, hi = [], [], [], []
            for budget, h in g.groupby('budget'):
                x = float(np.median(h.ratio)); xs.append(budget/1000); ys.append(x)
                lo.append(x-h.ratio.min()); hi.append(h.ratio.max()-x)
            ax.errorbar(xs, ys, yerr=[lo, hi], marker='o', capsize=4,
                        label=mode, color=colors[mode])
        ax.set_yscale('log'); ax.axhline(1, color='#555', ls='--', lw=1)
        ax.set_xlabel('Posttraining updates (thousands)'); ax.set_ylabel('IID MSE / frozen old B')
        ax.set_title(task + ': same three development seeds'); ax.legend(ncol=2)
    fig.suptitle('Continuation: longer learning, with the original base still frozen')
    save(fig, 'continuation')

    if (pairs.stage == 'structure').any():
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
        labels = ['full', 'independent', 'rank4', 'rank8']
        for ax, (task, mode) in zip(axes.flat,
                                 [(t, m) for t in TASKS for m in ['S0', 'S']]):
            for budget, offset, color in [(4000, -.12, '#19658c'), (8000, .12, '#e48129')]:
                for x, name in enumerate(labels):
                    g = pairs[(pairs.stage == 'structure') & (pairs.task == task) &
                              (pairs.budget == budget) & (pairs.split == 'iid') &
                              (pairs.arm == mode+'_'+name) & (pairs.reference == 'B_frozen')]
                    if g.empty: continue
                    mid = float(np.median(g.ratio))
                    ax.errorbar(x+offset, mid, yerr=[[mid-g.ratio.min()], [g.ratio.max()-mid]],
                                fmt='o', capsize=4, color=color,
                                label=str(budget)+' updates' if x == 0 else None)
            ax.set_xticks(range(4), labels); ax.set_yscale('log')
            ax.axhline(1, color='#555', ls='--', lw=1)
            ax.set_title(task+' / '+mode); ax.set_ylabel('IID MSE / frozen old B'); ax.legend()
        fig.suptitle('Dependence structures: three development seeds, paired comparisons')
        save(fig, 'structure')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verification', type=Path)
    parser.add_argument('--self-check-only', action='store_true')
    args = parser.parse_args()
    # Exact boundary checks for the prespecified rank rule, including a practical
    # failure despite a positive raw improvement. No effect data are used here.
    assert primary_gate([1.]*20, verified=True)[0] == 'PASS'
    assert primary_gate([-1.]*20, verified=True)[0] == 'FAIL'
    assert primary_gate([-1.]*4+[1.]*16, verified=True)[0] == 'UNCERTAIN'
    assert primary_gate([-1.]*16+[1.]*4, verified=True)[0] == 'UNCERTAIN'
    assert primary_gate([0.]*20, verified=True)[0] == 'UNCERTAIN'
    assert primary_gate([1.]*20, precision=False, verified=True)[0] == 'UNCERTAIN'
    assert primary_gate([1.]*20, verified=False)[0] == 'UNCERTAIN'
    alpha = 2 * sum(math.comb(20, j) for j in range(4)) / 2**20
    assert alpha == .0025768280029296875
    if args.self_check_only:
        print(json.dumps({'passed': True, 'interval_miscoverage': alpha}))
        return
    OUT.mkdir(exist_ok=True)
    verified = False
    evidence = None
    if args.verification:
        from run_extension import source_hashes
        evidence = json.loads(args.verification.read_text())
        expected_counts = {'checkpoint_count': 356, 'evaluated_model_count': 440,
                           'evaluation_split_files': 880, 'paired_rows': 2264}
        required_inputs = ['evaluations/all_models.csv',
                           'evaluations/paired_comparisons.csv',
                           'evaluations/state_probes.csv']
        current_inputs = {name: digest(ROOT/name) for name in required_inputs}
        current_sources = source_hashes()
        current_sources.update({name: digest(ROOT/name) for name in
                                ['analyze_extension.py', 'evaluate_extension.py', 'ANALYSIS_PLAN.md']})
        verified = (evidence.get('passed') is True and
                    evidence.get('verifier_sha256') == digest(ROOT/'verify_outputs.py') and
                    all(evidence.get(k) == v for k, v in expected_counts.items()) and
                    all(evidence.get('input_hashes', {}).get(k) == v
                        for k, v in current_inputs.items()) and
                    all(evidence.get('sources', {}).get(k) == v
                        for k, v in current_sources.items()))
    models, pairs = load_tables()
    model_summary = aggregate_models(models)
    pair_summary = aggregate_pairs(pairs)
    primary = analyze_primary(pairs, verified)
    model_summary.to_csv(OUT/'model_summary.csv', index=False)
    pair_summary.to_csv(OUT/'paired_summary.csv', index=False)
    primary.to_csv(OUT/'primary_decisions.csv', index=False)
    plots(models, pairs, primary)
    summary = dict(
        scope='Development: descriptive. Confirmation: eight prespecified IID comparisons.',
        primary_n=8, confirmation_seeds=SEEDS, interval_miscoverage=alpha,
        single_interval_coverage=1-alpha, simultaneous_coverage_lower_bound=1-8*alpha,
        coverage_assumptions='iid continuous seed effects; finite test/MC estimates add uncertainty',
        decision_meaning='PASS/FAIL apply to the 5% (or 1e-4 absolute) practical median-gain claim.',
        independent_verification=verified,
        verification_path=str(args.verification) if args.verification else None,
        verification_sha256=digest(args.verification) if args.verification else None,
        input_rows={'models':len(models), 'paired':len(pairs)},
        required_precision_failures=int((pairs.precision_required & ~pairs.precision_ok).sum()),
        all_precision_failures=int((~pairs.precision_ok).sum()),
        maximum_mse_decomposition_error=float(models[['iid_mse_decomposition_error',
                                                      'ood_mse_decomposition_error']].max().max()),
        decisions=primary.to_dict(orient='records'),
        sources={p.name:digest(p) for p in [ROOT/'PROTOCOL.md', ROOT/'ANALYSIS_PLAN.md',
                   Path(__file__),ROOT/'evaluations/all_models.csv',ROOT/'evaluations/paired_comparisons.csv']},
        uncertainty={'combined_standard_uncertainty_u_c':None, 'coverage_factor_k':None,
                     'note':'Order-statistic intervals, finite seed range, and paired MCSE are reported separately.'})
    (OUT/'SUMMARY.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(primary[['task','arm','reference','n_seeds','decision','reason']].to_string(index=False))
    print(json.dumps({'models':len(models), 'pairs':len(pairs),
                      'required_precision_failures':summary['required_precision_failures']}))


if __name__ == '__main__':
    main()
