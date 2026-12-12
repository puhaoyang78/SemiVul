"""Recompute matched risks, detection metrics and dropout stability by baseline correctness."""

import argparse
from statistics import mean

import numpy as np
import torch

from scripts.analyze_factorial import read_json, reveal_unique_test
from scripts.analyze_pnu_tapt import evaluate_paths
from scripts.run_icvul import read_csv, write_json
from scripts.run_pnu_consistency import ARMS, DATASETS, OUTPUT, SEED, SEEDS
from src.evaluation import CLASSIFICATION_METRICS
from src.pnu import symmetric_kl


def training(out, cfg):
    usage, reference = {}, None
    for name, (risk, con) in ARMS.items():
        record = read_json(out / f'{name}_usage.json')
        evaluation = read_json(out / f'{name}_evaluation.json')
        record['evaluation_seconds'] = evaluation['seconds']
        trace = np.genfromtxt(out / f'{name}_risks.csv', delimiter=',', names=True)
        if not np.array_equal(trace['update'], np.arange(1, cfg['steps'] + 1)):
            raise ValueError(f'Invalid step sequence for {name}')
        base = trace['pn'] if risk == 'pn' else .5 * (trace['pn'] + trace[cfg['pnu_mode']])
        penalty = trace['kl_' + con] if con != 'none' else 0.
        np.testing.assert_allclose(trace['base'], base, rtol=1e-6)
        np.testing.assert_allclose(trace['loss'], base + cfg['consistency_weight'] * penalty, rtol=1e-6)
        if record['forward_samples'] != 64 * cfg['steps'] or record['forward_batches'] != 2 * cfg['steps']:
            raise ValueError('Forward budget mismatch')
        for key in ('kl_l', 'kl_u'):
            if np.any(trace[key] < 0) or not np.any(trace[key] > 0):
                raise ValueError('Expected distinct stochastic passes')
        exposure = {k: record[k] for k in ('prior', 'sample_draws', 'unique_samples', 'forward_tokens')}
        first = [trace[k][0] for k in ('pn', 'kl_l', 'kl_u')]
        if reference is None:
            reference = exposure, first
        if reference[0] != exposure:
            raise ValueError('Training exposures differ across arms')
        np.testing.assert_allclose(reference[1], first, rtol=1e-6)
        usage[name] = record
    return usage


def stability(out, metrics, keep=None):
    stats, correct, sample_keys = {}, {}, None
    for name, (risk, _) in ARMS.items():
        data = [r for r in read_csv(out / f'{name}_predictions.csv') if r['split'] == 'test']
        probe = read_csv(out / f'{name}_dropout.csv')
        margins = {int(r['source_row']): [float(r['margin1']), float(r['margin2'])] for r in probe}
        if len(margins) != len(probe) or margins.keys() != {int(r['source_row']) for r in data}:
            raise ValueError(f'Dropout panel mismatch for {name}')
        if keep is not None:
            data = [r for r in data if int(r['source_row']) in keep]
        ids = [int(r['source_row']) for r in data]
        if sample_keys is None:
            sample_keys = ids
        if ids != sample_keys:
            raise ValueError('Unpaired predictions')
        y = np.array([int(r['label']) for r in data], dtype=bool)
        scores = np.array([float(r['probability']) for r in data])
        threshold = metrics[name]['threshold']
        decision = scores >= threshold
        correct[name] = decision == y
        z = torch.tensor([margins[i] for i in ids], dtype=torch.float64).T
        a, b = z.sigmoid().numpy()
        divergence = symmetric_kl(*z).numpy()
        gap = np.abs(a - b)
        flips = (a >= threshold) != (b >= threshold)
        flips_half = (a >= .5) != (b >= .5)
        views = {'all': np.ones_like(y), 'correct': correct[name], 'wrong': ~correct[name],
                 'baseline_correct': correct[risk], 'baseline_wrong': ~correct[risk],
                 'positive': y, 'negative': ~y}
        summaries = {}
        for key, mask in views.items():
            summaries[key] = dict(n=int(mask.sum()))
            if mask.any():
                summaries[key].update(kl=float(divergence[mask].mean()), gap=float(gap[mask].mean()),
                                      flip=float(flips[mask].mean()), flip_half=float(flips_half[mask].mean()),
                                      mean_probability=float(scores[mask].mean()),
                                      accuracy=float(correct[name][mask].mean()))
        stats[name] = dict(stability=summaries, threshold=threshold, std=float(scores.std()),
                           quantiles_05_50_95=np.quantile(scores, [.05, .5, .95]).tolist(),
                           positive_rate=float(decision.mean()), positive_rate_half=float((scores >= .5).mean()),
                           below_01=float((scores < .01).mean()), above_99=float((scores > .99).mean()))
    return stats


def analyze(dataset, seed):
    out = OUTPUT / dataset / f'seed{seed}' / 'label5'
    cfg = read_json(out / 'config.json')
    usage = training(out, cfg)
    metrics, _ = evaluate_paths(dataset, {arm: (out, arm) for arm in ARMS})
    diagnostics = {'test': stability(out, metrics)}
    if dataset == 'reveal':
        diagnostics['test_unique'] = stability(out, metrics, reveal_unique_test())
    effects = {}
    for view in ('valid', *diagnostics):
        diffs = {f'{a}_minus_{b}': {m: metrics[a][view][m] - metrics[b][view][m] for m in CLASSIFICATION_METRICS}
                 for a, b in [('pn_u', 'pn'), ('pnu_u', 'pnu'), ('pnu_u', 'pnu_l'), ('pnu_l', 'pnu')]}
        diffs['interaction'] = {m: diffs['pnu_u_minus_pnu'][m] - diffs['pn_u_minus_pn'][m]
                                for m in CLASSIFICATION_METRICS}
        effects[view] = diffs
    return dict(metrics=metrics, effects=effects, usage=usage, diagnostics=diagnostics)


def validation_gate(results):
    pairs = ('pnu_u_minus_pnu', 'pnu_u_minus_pnu_l')
    changes = [r['effects']['valid'] for r in results.values()]
    wins = sum(all(d[k]['pr_auc'] > 0 for k in pairs) for d in changes)
    deltas = {k: mean(d[k]['mcc'] for d in changes) for k in pairs}
    return dict(joint_pr_wins=wins, mean_mcc_changes=deltas, expand=wins >= 2 and min(deltas.values()) >= 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=SEEDS, default=SEED)
    args = parser.parse_args()
    results = {d: analyze(d, args.seed) for d in DATASETS}
    gate = validation_gate(results)
    print(gate)
    write_json(OUTPUT / f'seed{args.seed}.json', dict(datasets=results, validation_gate=gate))
