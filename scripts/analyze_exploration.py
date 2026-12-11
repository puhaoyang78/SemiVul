import json
from collections import defaultdict
from itertools import combinations
from math import isclose
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt

from scripts.analyze_detection import evaluate_file, paired_rows
from scripts.analyze_factorial import reveal_unique_test, summarize
from scripts.analyze_prior_weak import save
from scripts.audit_events import DATASETS as EVENT_DATASETS, FIELDS, OUTPUT as EVENT_AUDIT
from scripts.run_icvul import read_csv, write_json
from scripts.run_event_training import OUTPUT as EVENT_RUNS
from scripts.run_review import ARMS, DATASETS as REVIEW_DATASETS, OUTPUT as REVIEW_RUNS, selected_coverage
from src.data import Function


REVIEW_OUT = Path('results/review_summary')
REVIEW_METRICS = {'pr_auc': .01, 'roc_auc': .01, 'top_100_recall': .01, 'roc_recall_100bp': .02}
REVIEW_NAMES = {'random': 'Random', 'high_risk': 'High-risk', 'uncertainty': 'Uncertainty', 'mixed': 'Mixed'}
DATASET_NAMES = {'reveal': 'ReVeal', 'devign': 'Devign', 'diversevul': 'DiverseVul'}
ORDER_METRICS = ('mcc', 'roc_auc', 'pr_auc')


def review_results():
    unique = reveal_unique_test()
    discovery, scores, coverage = [], [], []
    archive = {}
    for folder in sorted(REVIEW_RUNS.glob('*_seed*')):
        config_path = folder / 'config.json'
        if not config_path.is_file():
            continue
        dataset, seed = folder.name.rsplit('_seed', 1)
        scope = {'dataset': dataset, 'seed': int(seed)}
        case = json.loads(config_path.read_text())
        unique_ids = unique if dataset == 'reveal' else None
        baseline_path = Path(case['supervised_from'])
        baseline = evaluate_file(baseline_path, unique_ids) if baseline_path.is_file() else None
        if baseline is not None:
            scores.extend(paired_rows({**scope, 'arm': 'supervised'}, baseline, baseline))
        if dataset in ('reveal', 'devign'):
            root = REVIEW_RUNS.parent / f'factorial_{dataset}'
            if dataset not in archive:
                refs = read_csv(root / 'splits.csv')
                archive[dataset] = {int(r['source_row']): Function(int(r['source_row']), '', int(r['label']),
                                                                 r['project'], r['commit'], (), ()) for r in refs}
            initial = {int(r['source_row']): int(r['label']) for r in read_csv(root / f'seed{seed}' / 'labeled.csv')}
        for path in sorted(folder.glob('*_review.json')):
            arm = path.stem.removesuffix('_review')
            result = json.loads(path.read_text())
            fields = ('samples', 'reference_positive', 'reference_negative', 'teacher_errors')
            tn, fp = result['confusion_matrix'][0]
            fn, tp = result['confusion_matrix'][1]
            discovery.append({**scope, 'arm': arm, **{k: result[k] for k in fields},
                              'teacher_tn': tn, 'teacher_fp': fp, 'teacher_fn': fn, 'teacher_tp': tp})
            details = result.get('coverage', {})
            if dataset in archive:
                chosen = [int(r['source_row']) for r in read_csv(folder / f'{arm}_review.csv')]
                details = selected_coverage(archive[dataset], chosen, initial)
            for subset, metadata in details.items():
                count = result['samples' if subset == 'all' else 'reference_positive']
                for field, values in metadata.items():
                    coverage.append({**scope, 'arm': arm, 'subset': subset, 'field': field, 'rows': count,
                                     'known_rows': values['known_rows'], 'missing_rows': count - values['known_rows'],
                                     'distinct': values['distinct'], 'new_vs_initial': values['new_vs_initial']})
            predictions = folder / f'{arm}_predictions.csv'
            if baseline is not None and (folder / f'{arm}.json').is_file() and predictions.is_file():
                scores.extend(paired_rows({**scope, 'arm': arm}, evaluate_file(predictions, unique_ids), baseline))
    return discovery, scores, coverage


def review_ordering(discovery, scores):
    positives = {(r['dataset'], r['seed'], r['arm']): r['reference_positive'] for r in discovery}
    groups = defaultdict(dict)
    for r in scores:
        if r['split'] in ('test', 'test_unique'):
            groups[r['dataset'], r['seed'], r['split']][r['arm']] = r
    rows = []
    for (dataset, seed, split), by_arm in sorted(groups.items()):
        if not all(arm in by_arm for arm in ARMS):
            continue
        found = {arm: positives[dataset, seed, arm] for arm in ARMS}
        for metric in ORDER_METRICS:
            ordered = {arm: by_arm[arm][metric] for arm in ARMS}
            maximum = max(ordered.values())
            best = [arm for arm in ARMS if isclose(ordered[arm], maximum, rel_tol=0, abs_tol=1e-12)]
            concordant = reversed_pairs = ties = 0
            for a, b in combinations(ARMS, 2):
                gap = ordered[a] - ordered[b]
                difference = found[a] - found[b]
                if not difference or isclose(gap, 0., rel_tol=0, abs_tol=1e-12):
                    ties += 1
                elif difference * gap > 0:
                    concordant += 1
                else:
                    reversed_pairs += 1
            matched = by_arm.get('high_risk_matched')
            rows.append({'dataset': dataset, 'seed': seed, 'split': split, 'metric': metric,
                         'strict_reversals': reversed_pairs, 'concordant': concordant, 'ties': ties,
                         'top_discovery': '|'.join(arm for arm in ARMS if found[arm] == max(found.values())),
                         'top_learning': '|'.join(best),
                         'high_risk_minus_random_findings': found['high_risk'] - found['random'],
                         'high_risk_minus_mixed_findings': found['high_risk'] - found['mixed'],
                         'high_risk_minus_random': ordered['high_risk'] - ordered['random'],
                         'high_risk_minus_mixed': ordered['high_risk'] - ordered['mixed'],
                         'matched_high_risk_minus_random': matched[metric] - ordered['random'] if matched else None})
    return rows


def review_gate(discovery, scores):
    positives = {(r['dataset'], r['arm']): r['reference_positive'] for r in discovery if r['seed'] == 42}
    metrics = {(r['dataset'], r['arm'], r['split']): r for r in scores if r['seed'] == 42}
    details = []
    for dataset in sorted({r['dataset'] for r in discovery} - {'diversevul'}):
        for other in ('random', 'uncertainty', 'mixed'):
            gap = positives[dataset, 'high_risk'] - positives[dataset, other]
            for metric, limit in REVIEW_METRICS.items():
                deltas = {split: metrics[dataset, 'high_risk', split][metric] - metrics[dataset, other, split][metric]
                          for split in ('valid', 'test', 'test_unique')
                          if (dataset, 'high_risk', split) in metrics and (dataset, other, split) in metrics}
                test = float(deltas.get('test', 0.))
                notable = gap >= 20 and abs(test) >= limit
                complete = len(deltas) == (3 if dataset == 'reveal' else 2)
                details.append({'dataset': dataset, 'other': other, 'metric': metric, 'extra_positive_findings': gap,
                                'high_risk_minus_other': deltas,
                                'match_classes': notable and other in ('random', 'uncertainty'),
                                'replicate': notable and complete and all(d * test > 0 for d in deltas.values())})
    return {'minimum_positive_count_gap': 20, 'minimum_absolute_test_difference': REVIEW_METRICS,
            'requires_validation_and_dedup_test_agreement_for_replication': True,
            'match_classes': any(r['match_classes'] for r in details),
            'replicate': any(r['replicate'] for r in details), 'contrasts': details}


def review_figure(discovery, scores):
    datasets = [name for name in REVIEW_DATASETS if any(r['dataset'] == name and r['arm'] in ARMS for r in scores)]
    if not datasets:
        return
    fig, axs = plt.subplots(len(datasets), 3, figsize=(13, 3.3 * len(datasets)),
                            sharex=True, sharey='col', squeeze=False, layout='constrained')
    seen = {(r['dataset'], r['seed'], r['arm']): r['reference_positive'] for r in discovery}
    for dataset, axes in zip(datasets, axs, strict=True):
        points = [r for r in scores if r['dataset'] == dataset and r['split'] == 'test' and r['arm'] in ARMS]
        for ax, metric, title in zip(axes, ORDER_METRICS, ('MCC', 'ROC-AUC', 'PR-AUC'), strict=True):
            for arm, marker in zip(ARMS, ('o', 's', '^', 'D'), strict=True):
                values = [r for r in points if r['arm'] == arm]
                x = [seen[dataset, r['seed'], arm] for r in values]
                y = [100 * r[f'delta_{metric}'] for r in values]
                ax.plot(x, y, linestyle='', marker=marker, label=REVIEW_NAMES[arm])
            ax.axhline(0, color='.55', linestyle=':')
            ax.set(xlim=(0, 204), title=f'{DATASET_NAMES[dataset]} · {title}')
        axes[0].set_ylabel('Difference vs. supervised (pp)')
    for ax in axs[-1]:
        ax.set_xlabel('Reference positives found in 200 reviews')
    axs[0, -1].legend()
    fig.savefig(REVIEW_OUT / 'discovery_learning.png', dpi=180)
    plt.close(fig)


def event_figure():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, layout='constrained')
    for dataset, ax in zip(EVENT_DATASETS, axes, strict=True):
        path = EVENT_AUDIT / f'{dataset}_coverage.csv'
        if not path.is_file():
            continue
        curves = read_csv(path)
        for field, marker in zip(FIELDS, ('o', 's'), strict=True):
            rows = [r for r in curves if r['field'] == field and r['class'] == 'positive' and r['coverage']]
            ax.plot([int(r['sample_percent']) for r in rows], [100 * float(r['coverage']) for r in rows],
                    marker=marker, label=field.upper() if field == 'cve' else 'Commit')
        ax.set(xlabel='Labeled reference positives (%)', title='ICVul' if dataset == 'icvul' else 'DiverseVul',
               ylim=(0, 104), ylabel='Known positive events covered (%)')
        ax.legend()
    fig.savefig(EVENT_AUDIT / 'coverage.png', dpi=180)
    plt.close(fig)


def event_results():
    results, pseudolabels = [], []
    for dataset in EVENT_DATASETS:
        folder = EVENT_RUNS / dataset
        for view in ('concentrated', 'dispersed'):
            for stage in ('teacher', 'supervised', 'student'):
                arm = f'{view}_{stage}'
                path = folder / f'{arm}_predictions.csv'
                if not (folder / f'{arm}.json').is_file() or not path.is_file():
                    continue
                for split, values in evaluate_file(path, None).items():
                    results.append({'dataset': dataset, 'coverage': view, 'stage': stage, 'split': split, **values})
            path = folder / f'{view}_teacher_pseudo.json'
            if path.is_file():
                row = json.loads(path.read_text())
                pseudo = row.get('selected_metrics', {})
                pseudolabels.append({'dataset': dataset, 'coverage': view, 'status': row['status'],
                                     **{k: pseudo.get(k) for k in ('accuracy', 'precision', 'recall', 'mcc')},
                                     'pool_positive_recall': row.get('pool_positive_recall')})
    save(EVENT_AUDIT, 'training_metrics', results)
    save(EVENT_AUDIT, 'pseudo_metrics', pseudolabels)


if __name__ == '__main__':
    REVIEW_OUT.mkdir(parents=True, exist_ok=True)
    counts, performance, metadata = review_results()
    save(REVIEW_OUT, 'discovery', counts)
    save(REVIEW_OUT, 'metrics', performance)
    save(REVIEW_OUT, 'coverage', metadata)
    save(REVIEW_OUT, 'ordering', review_ordering(counts, performance))
    if performance:
        save(REVIEW_OUT, 'metrics_summary', summarize(performance, ('dataset', 'split', 'arm')))
    write_json(REVIEW_OUT / 'replication.json', review_gate(counts, performance))
    if performance:
        review_figure(counts, performance)
    if EVENT_AUDIT.is_dir():
        event_figure()
        event_results()
