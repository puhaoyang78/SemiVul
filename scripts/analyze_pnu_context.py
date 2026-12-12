"""Verify matched exposures and recompute variable recovery and vulnerability metrics."""

import json

import numpy as np

from scripts.analyze_factorial import read_json
from scripts.analyze_pnu_tapt import evaluate_paths
from scripts.prepare_variable_context import OUTPUT
from scripts.run_icvul import read_csv, write_json
from scripts.run_pnu import BATCH, DATASETS, SEED
from scripts.run_pnu_tapt import MLM
from src.evaluation import CLASSIFICATION_METRICS
from src.pnu import sample_schedule


def check_draws(root, group):
    with (root / f'{group}_sites.jsonl').open() as stream:
        sources = [source for source, _ in map(json.loads, stream)]
    order = sample_schedule(sources, BATCH, MLM['steps'], SEED)
    folder = root / group
    draws = read_csv(folder / 'context_draws.csv')
    if [int(r['source_row']) for r in draws] != order.flatten().tolist():
        raise ValueError('Context draws differ from the shared schedule')
    lengths = np.array([int(r['end']) - int(r['start']) for r in draws])
    removed = (lengths.reshape(order.shape) - 1).sum(axis=1)
    mlm, context = (read_csv(folder / f'{name}_loss.csv') for name in ('mlm', 'context'))
    for m, c, diff in zip(mlm, context, removed, strict=True):
        if int(m['unpadded']) - int(c['unpadded']) != diff:
            raise ValueError('Unexpected token difference outside masked identifiers')
    return dict(distinct_functions=int(np.unique(order).size), multi_token_uses=int((lengths > 1).sum()),
                distinct_sites=len({(r['source_row'], r['start']) for r in draws}))


def analyze(dataset):
    root = OUTPUT / dataset / f'seed{SEED}/label5'
    filters = {group: read_json(root / f'{group}_filter.json') for group in ('l', 'u', 'valid')}
    draws = {group: check_draws(root, group) for group in ('l', 'u')}
    paths, recovery, usage = {}, {}, {}
    expected = None
    for group in ('l', 'u'):
        folder = root / group
        for task in ('mlm', 'context'):
            arm = f'{task}_{group}'
            paths[arm] = folder, task + '_pnu'
            usage[arm] = read_json(folder / f'{task}_usage.json')
            rows = read_csv(folder / f'{task}_recovery.csv')
            questions = [(r['source_row'], r['start'], r['end'], r['candidates'], r['target']) for r in rows]
            if expected is None:
                expected = questions
            if questions != expected or len(rows) != filters['valid']['counts']['eligible']:
                raise ValueError('Validation sites differ across pretraining tasks')
            k = np.array([int(r['candidates']) for r in rows])
            if np.any(k < 2) or any(not 0 <= int(r['prediction']) < count for r, count in zip(rows, k, strict=True)):
                raise ValueError('Invalid variable candidate or prediction')
            correct = sum(r['prediction'] == r['target'] for r in rows)
            recovery[arm] = dict(n=len(rows), correct=correct, accuracy=correct/len(rows),
                                 random_accuracy=float((1/k).mean()), mean_candidates=float(k.mean()))
    metrics, seconds = evaluate_paths(dataset, paths)
    effects = {}
    for view in ('valid', 'test', 'test_unique') if dataset == 'reveal' else ('valid', 'test'):
        effects[view] = {f'{a}_minus_{b}': {m: metrics[a][view][m] - metrics[b][view][m]
                                          for m in CLASSIFICATION_METRICS}
                         for a, b in [('context_u', 'mlm_u'), ('context_u', 'context_l'),
                                      ('context_l', 'mlm_l'), ('mlm_u', 'mlm_l')]}
        changes = effects[view]
        changes['interaction'] = {m: changes['context_u_minus_context_l'][m] - changes['mlm_u_minus_mlm_l'][m]
                                  for m in CLASSIFICATION_METRICS}
    return dict(filters=filters, draws=draws, recovery=recovery, pretraining=usage, classification_seconds=seconds,
                metrics=metrics, effects=effects)


if __name__ == '__main__':
    write_json(OUTPUT / 'analysis.json', {dataset: analyze(dataset) for dataset in DATASETS})
