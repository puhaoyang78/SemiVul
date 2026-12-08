import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
from matplotlib import pyplot as plt

from scripts.analyze_factorial import reveal_unique_test, summarize
from scripts.run_icvul import read_csv, write_csv, write_json
from scripts.run_prior import PRIOR_CASES
from src.evaluation import CLASSIFICATION_METRICS, evaluate_fixed


METRICS = (*CLASSIFICATION_METRICS, 'recall_at_1pct_fpr', 'fpr_at_1pct_fpr')
SIZE_CASES = ('n1000', 'n2500', 'p1')
WEAK_CASES = ('clean_only', 'score3_weak', 'score3_pseudo', 'score12_weak', 'score12_pseudo', 'more_clean')
PRIOR_CONTRASTS = (('natural', 'p1'), ('p5', 'p1'), ('p1', 'n1000'))
WEAK_CONTRASTS = tuple((method, 'clean_only') for method in WEAK_CASES if method not in ('clean_only', 'more_clean')) + (
    ('score3_weak', 'score3_pseudo'), ('score12_weak', 'score12_pseudo'))


def read(path):
    return json.loads(path.read_text())


def record_scores(scope, folder, cases, reference):
    baseline = read(folder / f'{reference}.json')
    return [{**scope, 'case': case, 'split': split,
             **{metric: result[split][metric] for metric in METRICS},
             **{f'delta_{metric}': result[split][metric] - baseline[split][metric] for metric in METRICS}}
            for case in cases if (folder / f'{case}.json').is_file()
            for result in [read(folder / f'{case}.json')] for split in ('valid', 'test')]


def unique_test_scores(folder, scope, cases, ids):
    results = {}
    for case in cases:
        if not (folder / f'{case}.json').is_file():
            continue
        data = read(folder / f'{case}.json')
        path = (Path(read(folder / 'config.json')['supervised_from']) if case == 'supervised'
                else folder / f'{case}_predictions.csv')
        rows = [r for r in read_csv(path) if r['split'] == 'test' and int(r['source_row']) in ids]
        results[case] = evaluate_fixed([int(r['label']) for r in rows],
                                       np.asarray([float(r['probability']) for r in rows]),
                                       data['threshold'], data['low_fpr_threshold'])
    return [{**scope, 'case': case, 'split': 'test_unique', **{m: data[m] for m in METRICS},
             **{f'delta_{m}': data[m] - results['supervised'][m] for m in METRICS}}
            for case, data in results.items()]


def gate(rows, contrasts):
    data = {(r['case'], r['split']): r for r in rows if r['seed'] == 42}
    detail = []
    for left, right in contrasts:
        if (left, 'test') not in data or (right, 'test') not in data:
            continue
        valid = data[left, 'valid']['pr_auc'] - data[right, 'valid']['pr_auc']
        test = data[left, 'test']['pr_auc'] - data[right, 'test']['pr_auc']
        mcc = data[left, 'test']['mcc'] - data[right, 'test']['mcc']
        detail.append({'contrast': f'{left}-{right}', 'valid_pr_auc': valid, 'test_pr_auc': test, 'test_mcc': mcc,
                       'follow_up': abs(test) >= .015 and abs(valid) >= .005 and valid * test > 0 and mcc * test > 0})
    return detail


def save(out, name, rows):
    if rows:
        columns = tuple(rows[0])
        write_csv(out / f'{name}.csv', columns, ([row[key] for key in columns] for row in rows))


def plot_prior(scores, selections, out):
    fig, axs = plt.subplots(2, 3, figsize=(12, 6), sharey='col', layout='constrained')
    for axes, dataset in zip(axs, ('reveal', 'devign'), strict=True):
        truth = [x for x in scores if x['dataset'] == dataset and x['split'] == 'test']
        chosen = [x for x in selections if x['dataset'] == dataset and x['seed'] == 42]
        left = {x['case']: x for x in chosen}
        if not truth or not chosen:
            continue
        axes[0].plot(range(5), [left[case]['pseudo_precision'] for case in PRIOR_CASES], 'o-', label='Pseudo precision')
        axes[0].plot(range(5), [left[case]['coverage'] for case in PRIOR_CASES], 's--', label='Coverage')
        name = 'ReVeal' if dataset == 'reveal' else 'Devign'
        axes[0].set(title=f'{name} · Seed 42 selection', xticks=range(5),
                    xticklabels=['0.1%', '1%', '5%', '10%', 'Natural'], ylim=(-.04, 1.04))
        axes[0].legend(fontsize=8)
        for ax, cases, names, title in [(axes[1], PRIOR_CASES[1:], ['1%', '5%', '10%', 'Natural'], 'Prior at n=5,000'),
                                        (axes[2], SIZE_CASES, ['1,000', '2,500', '5,000'], 'Pool size at 1%')]:
            for seed, marker in zip(sorted({r['seed'] for r in truth}), ('o', 's', '^')):
                values = {r['case']: r['delta_pr_auc'] for r in truth if r['seed'] == seed}
                ax.plot(range(len(cases)), [values.get(case) for case in cases], marker=marker, label=str(seed))
            ax.axhline(0, color='0.45', linestyle=':')
            ax.set(title=title, ylabel='Test PR-AUC minus supervised', xticks=range(len(cases)), xticklabels=names)
            ax.legend(fontsize=8)
    fig.savefig(out / 'prior.png', dpi=180)
    plt.close(fig)


def plot_weak(scores, out):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout='constrained')
    rows = [r for r in scores if r['split'] == 'test']
    order = WEAK_CASES[1:]
    for ax, metric in zip(axes, ('mcc', 'pr_auc', 'recall_at_1pct_fpr'), strict=True):
        seeds = sorted({r['seed'] for r in rows})
        for seed, marker, offset in zip(seeds, ('o', 's', '^'), np.linspace(-.12, .12, len(seeds))):
            values = {r['case']: r[f'delta_{metric}'] for r in rows if r['seed'] == seed}
            ax.plot(np.arange(len(order)) + offset, [values.get(case) for case in order],
                    linestyle='', marker=marker, label=str(seed))
        ax.axhline(0, color='0.45', linestyle=':')
        ax.set(title={'mcc': 'MCC', 'pr_auc': 'PR-AUC', 'recall_at_1pct_fpr': 'Recall at validation 1% FPR'}[metric],
               ylabel='Test difference vs. Clean-only', xticks=range(len(order)),
               xticklabels=['S3 weak', 'S3 pseudo', 'S1–2 weak', 'S1–2 pseudo', 'More clean'])
        ax.tick_params(axis='x', labelrotation=25)
        ax.legend(fontsize=8)
    fig.savefig(out / 'weak.png', dpi=180)
    plt.close(fig)


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    selections, prior, weak, matching = [], [], [], []
    prior_cases = ('supervised', *PRIOR_CASES[1:], 'n1000', 'n2500')
    unique = reveal_unique_test()
    for folder in sorted(Path('results/prior_runs').glob('*_seed*')):
        if not (folder / 'supervised.json').is_file():
            continue
        dataset, seed = folder.name.split('_seed')
        scope = {'dataset': dataset, 'seed': int(seed)}
        prior.extend(record_scores(scope, folder, prior_cases, 'supervised'))
        if dataset == 'reveal':
            prior.extend(unique_test_scores(folder, scope, prior_cases, unique))
        for case in (*PRIOR_CASES, 'n1000', 'n2500'):
            path = folder / f'{case}_selection.json'
            if not path.is_file():
                continue
            data = read(path)
            metrics = data['selected_metrics'] or {}
            fields = ('pool', 'pool_positives', 'selected', 'selected_positive', 'selected_negative', 'coverage',
                      'pool_positive_recall')
            selected_positives = sum(metrics['confusion_matrix'][1]) if metrics else 0
            selections.append({**scope, 'case': case, **{k: data[k] for k in fields},
                               'pool_projects': json.dumps(data['pool_projects'], sort_keys=True),
                               'selected_gold_positive': selected_positives,
                               'pseudo_accuracy': metrics.get('accuracy'),
                               'pseudo_precision': metrics.get('precision') if data['selected_positive'] else None,
                               'pseudo_recall': metrics.get('recall') if selected_positives else None,
                               'pseudo_mcc': metrics.get('mcc')})
    for folder in sorted(Path('results/weak_runs').glob('seed*')):
        scope = {'seed': int(folder.name.removeprefix('seed'))}
        if not (folder / 'clean_only.json').exists():
            continue
        weak.extend(record_scores(scope, folder, ('teacher', *WEAK_CASES), 'clean_only'))
        for case, info in read(folder / 'matching.json').items():
            path = folder / f'{case}_relabel.json'
            relabeled = read(path) if path.exists() else {}
            matching.append({**scope, 'case': case, **info, 'pseudo_positive': relabeled.get('pseudo_positive'),
                             'agreement_with_weak_label': relabeled.get('agrees_with_original_noisy_tag')})
    save(output, 'prior_selection', selections)
    save(output, 'prior_metrics', prior)
    save(output, 'weak_metrics', weak)
    save(output, 'weak_matching', matching)
    for name, rows, keys in (('prior', prior, ('dataset', 'case', 'split')), ('weak', weak, ('case', 'split'))):
        if rows:
            save(output, f'{name}_aggregate', summarize(rows, keys))
    initial_arms = [r for r in prior if r['seed'] == 42 and r['split'] == 'test' and r['case'] != 'supervised']
    write_json(output / 'decision.json', {
        'contrast_rule': {'test_abs_pr_auc_min': .015, 'valid_abs_pr_auc_min': .005,
                          'same_direction_valid_pr_auc_and_test_mcc': True},
        'prior': {dataset: gate([r for r in prior if r['dataset'] == dataset], PRIOR_CONTRASTS)
                  for dataset in ('reveal', 'devign')},
        'prior_all_seed42_arms': {'n': len(initial_arms),
                                  'positive_test_pr_auc_and_mcc': sum(r['delta_pr_auc'] > 0 and r['delta_mcc'] > 0
                                                                     for r in initial_arms),
                                  'reveal_lower_low_fpr_recall': sum(r['dataset'] == 'reveal'
                                                                     and r['delta_recall_at_1pct_fpr'] < 0
                                                                     for r in initial_arms)},
        'weak': gate(weak, WEAK_CONTRASTS),
    })
    if len([r for r in selections if r['seed'] == 42]) == 14:
        plot_prior(prior, selections, output)
    if weak:
        plot_weak(weak, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Summarize the prior and weak-label diagnostics')
    parser.add_argument('--output', type=Path, default=Path('results/prior_weak_summary'))
    run(parser.parse_args().output)
