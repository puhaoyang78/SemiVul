import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
from matplotlib import pyplot as plt

from scripts.analyze_factorial import reveal_unique_test, summarize
from scripts.analyze_prior_weak import save
from scripts.run_factorial import SEEDS
from scripts.run_icvul import read_csv, write_json
from scripts.run_polarity import ARMS, DATASETS, OUTPUT, POOLS, PRIOR
from src.evaluation import (CLASSIFICATION_METRICS, FPR_BPS, budgeted_ranking, evaluate, fpr_threshold,
                            operating_point, validation_threshold)


PRIOR_ARMS = ('p1', 'p5', 'p10', 'natural', 'n1000', 'n2500')
CONTRASTS = (('positive_only', 'supervised'), ('negative_only', 'supervised'),
             ('positive_only', 'negative_only'), ('negative_only', 'both'), ('negative_only', 'random_negative'))
REPLICATION_METRICS = {'partial_auc_100bp': .01, 'top_100_recall': 1.}
TEST_VIEWS = (('reveal', 'test'), ('reveal', 'test_unique'), ('devign', 'test'))
VIEW_LABELS = ('ReVeal', 'ReVeal, deduplicated', 'Devign')
METRIC_LABELS = {'pr_auc': 'PR-AUC', 'roc_recall_100bp': 'Recall at test FPR ≤1%',
                 'top_100_recall': 'Recall at Top-100', 'cal_100bp_recall': 'Recall at validation 1% FPR'}


def prediction_arrays(rows):
    return (np.array([int(r['label']) for r in rows]), np.array([float(r['probability']) for r in rows]))


def evaluate_file(path, unique_ids):
    rows = read_csv(path)
    valid = [r for r in rows if r['split'] == 'valid']
    test = [r for r in rows if r['split'] == 'test']
    y_valid, s_valid = prediction_arrays(valid)
    threshold = validation_threshold(y_valid, s_valid)
    thresholds = {f'cal_{bps}bp': fpr_threshold(y_valid, s_valid, bps) for bps in FPR_BPS}
    thresholds.update({'mcc': threshold, 'score_0_5': .5})
    splits = {'valid': valid, 'test': test}
    if unique_ids is not None:
        splits['test_unique'] = [r for r in test if int(r['source_row']) in unique_ids]
        if len(splits['test_unique']) != len(unique_ids):
            raise ValueError(f'{path} does not match the ReVeal deduplicated test set')
    result = {}
    for split, predictions in splits.items():
        labels, scores = prediction_arrays(predictions)
        result[split] = {'functions': len(labels), 'positives': int(labels.sum()),
                         **{m: value for m, value in evaluate(labels, scores, threshold).items()
                            if m in CLASSIFICATION_METRICS},
                         **budgeted_ranking(labels, scores)}
        for name, cutoff in thresholds.items():
            result[split][f'{name}_threshold'] = cutoff
            result[split].update({f'{name}_{k}': v for k, v in operating_point(labels, scores, cutoff).items()})
    return result


def paired_rows(scope, measurements, baseline):
    for view, metrics in measurements.items():
        reference = baseline[view]
        if (metrics['functions'], metrics['positives']) != (reference['functions'], reference['positives']):
            raise ValueError(f'Mismatched evaluation cohort for {scope}, {view}')
        yield {**scope, 'split': view, **metrics, **{f'delta_{k}': metrics[k] - reference[k] for k in metrics
               if k not in ('functions', 'positives') and not k.endswith('_threshold')}}


def collect():
    unique_ids = reveal_unique_test()
    detection, polarity, pseudo, status = [], [], [], []
    for dataset in DATASETS:
        unique = unique_ids if dataset == 'reveal' else None
        for seed in SEEDS:
            prior = PRIOR / f'{dataset}_seed{seed}'
            prior_config = json.loads((prior / 'config.json').read_text())
            baseline = evaluate_file(Path(prior_config['supervised_from']), unique)
            scope = {'dataset': dataset, 'seed': seed}
            a_results = {'supervised': baseline}
            for arm in PRIOR_ARMS:
                a_results[arm] = evaluate_file(prior / f'{arm}_predictions.csv', unique)
            for arm, values in a_results.items():
                detection.extend(paired_rows({**scope, 'arm': arm}, values, baseline))
            for pool in POOLS:
                folder = OUTPUT / f'{dataset}_seed{seed}' / pool
                selection_path = folder / 'selection.json'
                if not selection_path.is_file():
                    continue
                pool_scope = {**scope, 'pool': pool}
                status.append({**pool_scope, **json.loads(selection_path.read_text())})
                for arm, values in (('supervised', baseline), ('unrestricted_both', a_results[pool])):
                    polarity.extend(paired_rows({**pool_scope, 'arm': arm}, values, baseline))
                selection = json.loads((prior / f'{pool}_selection.json').read_text())
                gold_positive = sum(selection['selected_metrics']['confusion_matrix'][1])
                pseudo.append(pseudo_row(pool_scope, 'unrestricted_both', {
                    **selection['selected_metrics'], 'samples': selection['selected'],
                    'positive': selection['selected_positive'], 'gold_positive': gold_positive}))
                for arm in ARMS:
                    path = folder / f'{arm}_predictions.csv'
                    if not (folder / f'{arm}.json').is_file() or not path.is_file():
                        continue
                    polarity.extend(paired_rows({**pool_scope, 'arm': arm}, evaluate_file(path, unique), baseline))
                    pseudo.append(pseudo_row(pool_scope, arm, json.loads((folder / f'{arm}_pseudo.json').read_text())))
    return detection, polarity, pseudo, status


def pseudo_row(scope, arm, stats):
    tn, fp = stats['confusion_matrix'][0]
    fn, tp = stats['confusion_matrix'][1]
    return {**scope, 'arm': arm, 'samples': stats['samples'], 'gold_positive': stats['gold_positive'],
            'pseudo_positive': stats['positive'], 'pseudo_negative': stats['samples'] - stats['positive'],
            'true_negative': tn, 'false_positive': fp, 'false_negative': fn, 'true_positive': tp,
            'accuracy': stats['accuracy'], 'positive_precision': tp / (tp + fp) if tp + fp else None,
            'negative_precision': tn / (tn + fn) if tn + fn else None,
            'positive_recall_on_selected': tp / (tp + fn) if tp + fn else None, 'mcc': stats['mcc']}


def replication(rows):
    index = {(r['dataset'], r['pool'], r['split'], r['arm']): r for r in rows if r['seed'] == 42}
    details = []
    for pool in POOLS:
        for left, right in CONTRASTS:
            for metric, scale in REPLICATION_METRICS.items():
                deltas = {}
                for dataset, split in (*TEST_VIEWS, ('reveal', 'valid'), ('devign', 'valid')):
                    a, b = index.get((dataset, pool, split, left)), index.get((dataset, pool, split, right))
                    if a is not None and b is not None:
                        deltas[f'{dataset}_{split}'] = (a[metric] - b[metric]) / scale
                test = [deltas.get(f'{d}_test') for d in DATASETS]
                complete = len(deltas) == 5
                direction = np.sign(test[0]) if complete else 0
                clear = complete and all(direction * x >= .01 for x in test) and all(direction * x > 0 for x in deltas.values())
                details.append({'pool': pool, 'left': left, 'right': right, 'metric': metric,
                                'deltas': deltas, 'follow_up': bool(clear)})
    return {'test_min_delta_per_dataset': .01,
            'partial_auc_scale': 'raw area divided by FPR limit for the replication check',
            'requires_direction_agreement': ['both tests', 'both validation sets', 'ReVeal deduplicated test'],
            'any_follow_up': any(x['follow_up'] for x in details), 'contrasts': details}


def plot(rows, arms, labels, metrics, grouping, path):
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharey='col', layout='constrained')
    for row, view, view_label in zip(axes, TEST_VIEWS, VIEW_LABELS, strict=True):
        series = [x for x in rows if (x['dataset'], x['split']) == view and x['arm'] in arms]
        groups = sorted({grouping(x) for x in series})
        for ax, metric in zip(row, metrics, strict=True):
            for group, marker, offset in zip(groups, ('o', 's', '^', 'D', 'v', 'P'),
                                              np.linspace(-.24, .24, len(groups))):
                by_arm = {x['arm']: x for x in series if grouping(x) == group}
                y = [100 * by_arm[arm][f'delta_{metric}'] if arm in by_arm else np.nan for arm in arms]
                ax.plot(np.arange(len(arms)) + offset, y, linestyle='', marker=marker, label=str(group))
            ax.axhline(0, color='.55', linestyle=':')
            ax.set(xticks=range(len(arms)), xticklabels=labels, title=METRIC_LABELS[metric])
            ax.tick_params(axis='x', labelrotation=20)
        row[0].set_ylabel(f'{view_label}\nDifference vs. supervised (pp)')
    axes[0][-1].legend(fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    detection, polarity, pseudo, status = collect()
    for prefix, rows, keys in (('detection', detection, ('dataset', 'split', 'arm')),
                               ('polarity', polarity, ('dataset', 'split', 'pool', 'arm'))):
        save(output, f'{prefix}_seed', rows)
        if rows:
            save(output, f'{prefix}_summary', summarize(rows, keys))
    save(output, 'polarity_pseudo', pseudo)
    save(output, 'polarity_status', status)
    write_json(output / 'replication.json', replication(polarity))
    plot(detection, PRIOR_ARMS, ('1%', '5%', '10%', 'Natural', '1k · 1%', '2.5k · 1%'),
         ('roc_recall_100bp', 'top_100_recall', 'cal_100bp_recall'), lambda x: x['seed'], output / 'detection.png')
    if polarity:
        arms = (*ARMS, 'unrestricted_both')
        plot(polarity, arms, ('Positive', 'Negative', 'Both', 'Random neg.', 'Full Both'),
             ('pr_auc', 'roc_recall_100bp', 'top_100_recall'),
             lambda x: f'{x["seed"]} {"1%" if x["pool"] == "p1" else "Natural"}', output / 'polarity.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Measure detection under false positive and human review budgets')
    parser.add_argument('--output', type=Path, default=Path('results/detection_summary'))
    run(parser.parse_args().output)
