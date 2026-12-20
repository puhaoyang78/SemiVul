"""Independent validation diagnostics and paired comparisons for crossfit_mix."""

import argparse
from collections import defaultdict
from statistics import mean, stdev

import numpy as np
from scipy.stats import spearmanr

from scripts.run_crossfit_mix import DATASETS, ROOT, SEEDS, TEACHERS, read, teacher_gate
from scripts.run_icvul import write_csv, write_json
from src.evaluation import CLASSIFICATION_METRICS as KEYS, REVIEW_BUDGETS

PAIRS = (('ea', 'eb', 'cf'), ('full', 'alt1', 'homo2'), ('cf', 'full', 'mix'))


def table(name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    write_csv(ROOT/f'{name}.csv', fields, ([row.get(k, '') for k in fields] for row in rows), lineterminator='\n')


def aggregate(rows, by, measures):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in by)].append(row)
    results = []
    for group, entries in groups.items():
        if [row['seed'] for row in entries] != list(SEEDS):
            raise ValueError(f'Missing or duplicate seeds for {group}')
        result = dict(zip(by, group, strict=True), n_seeds=len(entries))
        for key in measures:
            scores = [row[key] for row in entries if row[key] is not None]
            result[key] = mean(scores) if scores else None
            result[key+'_sd'] = stdev(scores) if len(scores) > 1 else None
        results.append(result)
    return results


def comparisons(prefix, rows, main):
    table(prefix+'_metrics', rows)
    summary = aggregate(rows, ('dataset', 'split', 'method'), KEYS)
    table(prefix+'_aggregate', summary)
    reference = {(r['dataset'], r['split'], r['seed']): r for r in rows if r['method'] == main}
    paired = []
    for row in rows:
        if row['method'] == main:
            continue
        ref = reference[row['dataset'], row['split'], row['seed']]
        paired.append(dict(dataset=row['dataset'], split=row['split'], seed=row['seed'],
                           method=main, control=row['method'], **{k: ref[k]-row[k] for k in KEYS}))
    contrasts = aggregate(paired, ('dataset', 'split', 'method', 'control'), KEYS)
    table(prefix+'_paired', paired)
    table(prefix+'_contrasts', contrasts)
    return summary, contrasts


def ranking(y, a, b):
    # All P x N pairs, including ties. Rows/columns are wrong, tie, correct.
    joint = np.zeros((3, 3), dtype=np.int64)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for start in range(0, len(pos), 64):
        batch = pos[start:start+64, None]
        left, right = [np.sign(p[batch]-p[neg]).astype(np.int8)+1 for p in (a, b)]
        joint += np.bincount((3*left+right).ravel(), minlength=9).reshape(3, 3)
    total = len(pos)*len(neg)
    if joint.sum() != total:
        raise ValueError('Pair count mismatch')
    credits = np.arange(3)/2
    best = np.maximum.outer(credits, credits)
    result = dict(pairs=total, a_auc=float((joint.sum(1)@credits)/total),
                  b_auc=float((joint.sum(0)@credits)/total), oracle_auc=float((joint*best).sum()/total),
                  a_correct_b_wrong=joint[2, 0]/total, b_correct_a_wrong=joint[0, 2]/total,
                  both_wrong=joint[0, 0]/total, either_tied=(joint[1].sum()+joint[:, 1].sum()-joint[1, 1])/total)
    labels = ('wrong', 'tie', 'right')
    result.update({f'n_a_{a}_b_{b}': int(joint[i, j])
                   for i, a in enumerate(labels) for j, b in enumerate(labels)})
    return result


def agreement(y, a, b, mix):
    n = len(y)
    masks = dict(a_only=a & ~b, b_only=b & ~a, both_right=a & b, both_wrong=~a & ~b)
    row = dict(n=n, a_accuracy=a.mean(), b_accuracy=b.mean(), oracle_accuracy=(a | b).mean(),
               fused_accuracy=mix.mean())
    for key, mask in masks.items():
        row['n_'+key] = int(mask.sum())
        row[key] = mask.mean()
        row['n_fused_correct_'+key] = int((mix & mask).sum())
    return row


def review(y, a, b, mix, tie_order):
    top = [np.lexsort((tie_order, -p))[:max(REVIEW_BUDGETS)] for p in (a, b, mix)]
    for k in REVIEW_BUDGETS:
        left, right, fused = [set(idx[:k][y[idx[:k]] == 1]) for idx in top]
        yield dict(budget=k, positives=int(y.sum()), a_tp=len(left), b_tp=len(right),
                   shared_tp=len(left & right), a_only_tp=len(left-right), b_only_tp=len(right-left),
                   union_tp=len(left | right), fused_tp=len(fused), fused_gain_vs_a=len(fused)-len(left),
                   fused_from_a_only=len(fused & (left-right)), fused_from_b_only=len(fused & (right-left)),
                   fused_outside_union=len(fused-(left | right)))


def diagnose(datasets):
    scores, usage, corr, classes, ranks, reviews = [], [], [], [], [], []
    for dataset in datasets:
        for seed in SEEDS:
            out = ROOT/dataset/f'seed{seed}'
            result = read(out/'teachers.json')
            config = read(out/'config.json')
            with np.load(out/'validation.npz') as f:
                y = f['y']
                probs = {k: f[k] for k in TEACHERS}
            record = dict(dataset=dataset, seed=seed)
            for method in TEACHERS:
                scores.append(dict(**record, split='valid', method=method, n=len(y), positives=int(y.sum()),
                                   **result[method]))
            for name in ('alt1', 'alt2'):
                usage.append(dict(**record, method=name, train_seed=read(out/name/'config.json')['seed'],
                                  visible=config['labeled'], **read(out/name/'usage.json')))
            tie_order = np.random.default_rng(seed).permutation(len(y))
            for left, right, mix in PAIRS:
                group = dict(**record, a=left, b=right, fusion=mix)
                a, b, m = (probs[k] for k in (left, right, mix))
                corr.append(dict(**group, pearson=np.corrcoef(a, b)[0, 1], spearman=spearmanr(a, b).statistic))
                correct = [(probs[k] >= result[k]['threshold']) == y for k in (left, right, mix)]
                for c in (1, 0):
                    mask = y == c
                    classes.append(dict(**group, label=c, **agreement(y[mask], *(p[mask] for p in correct))))
                rank = ranking(y, a, b)
                np.testing.assert_allclose([rank['a_auc'], rank['b_auc']],
                                           [result[k]['roc_auc'] for k in (left, right)], atol=1e-12, rtol=0)
                auc = result[mix]['roc_auc']
                ranks.append(dict(**group, **rank, fused_auc=auc, oracle_gain_vs_a=rank['oracle_auc']-rank['a_auc'],
                                  actual_gain_vs_a=auc-rank['a_auc']))
                reviews.extend(dict(**group, **item) for item in review(y, a, b, m, tie_order))
    summary, contrasts = comparisons('teacher', scores, 'mix')
    table('teacher_usage', usage)
    for name, rows, extra in [('correlation', corr, ()), ('correctness', classes, ('label',)),
                              ('ranking', ranks, ()), ('review', reviews, ('budget',))]:
        by = ('dataset', 'a', 'b', 'fusion', *extra)
        table(name, rows)
        table(name+'_aggregate', aggregate(rows, by, [k for k in rows[0] if k not in (*by, 'seed')]))
    for row in contrasts:
        if row['control'] in ('cf', 'full', 'homo', 'homo2'):
            print(row['dataset'], 'Mix minus', row['control'], 'validation PR-AUC', row['pr_auc'])
    if tuple(datasets) == tuple(DATASETS):
        gate = teacher_gate()
        write_json(ROOT/'gate.json', gate)
        print(gate)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teachers', action='store_true', required=True)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    args = parser.parse_args()
    diagnose(args.datasets)
