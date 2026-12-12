"""Recompute matched TAPT contrasts and the validation-only expansion decision."""

import argparse

import numpy as np

from scripts.analyze_factorial import read_json, reveal_unique_test
from scripts.analyze_pnu import evaluate_saved
from scripts.run_icvul import read_csv, write_json
from scripts.run_pnu import DATASETS, ROOT, SEED
from scripts.run_pnu_tapt import BASELINES, OUTPUT
from src.evaluation import CLASSIFICATION_METRICS, evaluate


def prediction_metrics(dataset, paths):
    records = read_csv(ROOT / dataset / f'seed{SEED}' / 'reference_labels.csv')
    reference = {int(r['source_row']): int(r['label']) for r in records if r['split'] in ('valid', 'test')}
    splits = {s: {int(r['source_row']) for r in records if r['split'] == s} for s in ('valid', 'test')}
    unique = reveal_unique_test() if dataset == 'reveal' else None
    metrics = {}
    for arm, (folder, name) in paths.items():
        predictions = folder / f'{name}_predictions.csv'
        report = evaluate_saved(folder / f'{name}.json', predictions, reference, splits)
        if unique is not None:
            scores = {int(r['source_row']): float(r['probability']) for r in read_csv(predictions)
                      if r['split'] == 'test' and int(r['source_row']) in unique}
            if scores.keys() != unique:
                raise ValueError(f'Incomplete deduplicated predictions for {arm}')
            report['test_unique'] = evaluate([reference[i] for i in scores], np.array(list(scores.values())),
                                             report['threshold'])
        metrics[arm] = report
    return metrics


def evaluate_paths(dataset, paths):
    metrics = prediction_metrics(dataset, paths)
    seconds = {arm: read_json(folder / f'{name}_usage.json')['optimization_seconds']
               for arm, (folder, name) in paths.items()}
    return metrics, seconds


def analyze(dataset, controls):
    suffix = f'{dataset}/seed{SEED}/label5'
    out = OUTPUT / suffix
    paths = {arm: (BASELINES / suffix if arm in ('pn', 'pnu') else out, arm)
             for arm in ('pn', 'pnu', 'tapt_pn', 'tapt_pnu')}
    if controls:
        paths.update(labeled_pn=(out / 'labeled', 'tapt_pn'), labeled_pnu=(out / 'labeled', 'tapt_pnu'),
                     continued_pnu=(out / 'continued', 'pnu'))
    metrics, seconds = evaluate_paths(dataset, paths)
    if controls:
        seconds['continued_pnu'] += seconds['pnu']

    effects = {}
    for view in ('valid', 'test', 'test_unique') if dataset == 'reveal' else ('valid', 'test'):
        gains = {arm: {m: metrics['tapt_' + arm][view][m] - metrics[arm][view][m] for m in CLASSIFICATION_METRICS}
                 for arm in ('pn', 'pnu')}
        gains['interaction'] = {m: gains['pnu'][m] - gains['pn'][m] for m in CLASSIFICATION_METRICS}
        if controls:
            for arm in ('labeled_pn', 'labeled_pnu', 'continued_pnu'):
                tapt = 'tapt_' + arm.split('_')[-1]
                gains['vs_' + arm] = {m: metrics[tapt][view][m] - metrics[arm][view][m]
                                      for m in CLASSIFICATION_METRICS}
        effects[view] = gains
    result = dict(mlm=read_json(out / 'mlm_usage.json'), classification_seconds=seconds, metrics=metrics, effects=effects)
    if controls:
        result.update(labeled_mlm=read_json(out / 'labeled/mlm_usage.json'),
                      continuation=read_json(out / 'continued/pnu_usage.json'))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controls', action='store_true')
    args = parser.parse_args()
    results = {d: analyze(d, args.controls) for d in DATASETS}
    decision = {}
    for arm in ('pn', 'pnu'):
        changes = [r['effects']['valid'][arm] for r in results.values()]
        wins = sum(c['mcc'] > 0 and c['pr_auc'] > 0 for c in changes)
        mean_pr = sum(c['pr_auc'] for c in changes) / len(changes)
        decision[arm] = dict(joint_wins=wins, mean_pr_gain=mean_pr, expand=wins >= 2 and mean_pr > 0)
    print(decision)
    write_json(OUTPUT / 'analysis.json', dict(validation_gate=decision, datasets=results))
