import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import spearmanr

matplotlib.use('Agg')
from matplotlib import pyplot as plt

from scripts.run_icvul import read_csv, write_csv, write_json
from scripts.run_motivation import PROPORTIONS, load_dataset
from src.evaluation import CLASSIFICATION_METRICS, evaluate, label_metrics
from src.neighbors import KS, nearest_statistics


MODELS = ['pretrained', *(f'supervised_{p}' for p in PROPORTIONS), *(f'student_{p}' for p in PROPORTIONS[:-1])]
LABELS = ['Pretrained', *(f'Sup. {p}%' for p in PROPORTIONS), *(f'Self-tr. {p}%' for p in PROPORTIONS[:-1])]


def read_json(path):
    return json.loads(path.read_text())


def collect(paths):
    sources = {}
    tables = {}
    summary = {}
    for path in paths:
        dataset = read_json(path / 'config.json')['dataset']
        rows = read_csv(path / 'representation_rows.csv')
        if dataset in tables and tables[dataset] != rows:
            raise ValueError(f'{dataset} representation rows differ between runs')
        tables[dataset] = rows
        for file in sorted(path.glob('*_cls.npy')):
            name = file.name.removesuffix('_cls.npy')
            key = dataset, name
            if key in sources:
                raise ValueError(f'Duplicate model result {key}')
            sources[key] = file
            if name != 'pretrained':
                summary[key] = read_json(path / f'{name}.json')
    return sources, tables, summary


def historical_icvul(path, out):
    result = {}
    for method in ('supervised', 'confidence'):
        threshold = read_json(path / f'{method}.json')['threshold']
        rows = read_csv(path / f'{method}_predictions.csv')
        result[method] = {}
        for split in ('valid', 'test'):
            y, p = zip(*[(int(row['label']), float(row['p_vulnerable'])) for row in rows if row['split'] == split],
                       strict=True)
            result[method][split] = evaluate(y, np.asarray(p), threshold)
    selected = [row for row in read_csv(path / 'pseudo_labels.csv') if row['method'] == 'confidence']
    result['confidence']['pseudo'] = label_metrics([int(row['gold_label']) for row in selected],
                                                   [int(row['pseudo_label']) for row in selected])
    write_json(out / 'historical_icvul_5.json', result)


def cold_rows(paths, summary):
    result = []
    for path in paths:
        dataset = read_json(path / 'config.json')['dataset']
        for file in sorted(path.glob('supervised_*_predictions.csv')):
            teacher = file.name.removesuffix('_predictions.csv')
            percent = int(teacher.rsplit('_', 1)[1])
            student = f'student_{percent}'
            teacher_result = summary[dataset, teacher]
            if percent < 100:
                pseudo = read_json(path / f'{teacher}_pseudo.json')
            else:
                pseudo = {'status': 'not_applicable'}
            student_result = summary.get((dataset, student), {})
            test_confusion = teacher_result['test']['confusion_matrix']
            entry = {'dataset': dataset, 'percent': percent, 'status': pseudo['status'],
                     'test_prevalence': sum(test_confusion[1]) / sum(map(sum, test_confusion))}
            for split in ('valid', 'test'):
                for metric in CLASSIFICATION_METRICS:
                    initial = teacher_result[split][metric]
                    trained = student_result.get(split, {}).get(metric)
                    entry[f'teacher_{split}_{metric}'] = initial
                    entry[f'student_{split}_{metric}'] = trained
                    entry[f'delta_{split}_{metric}'] = trained - initial if trained is not None else None
            for metric in ('accuracy', 'precision', 'recall', 'mcc'):
                entry[f'pseudo_{metric}'] = pseudo.get('selected_metrics', {}).get(metric)
            entry['pool_positive_recall'] = pseudo.get('pool_positive_recall')
            entry['pool_roc_auc'] = pseudo.get('pool_metrics', {}).get('roc_auc')
            result.append(entry)
    return sorted(result, key=lambda row: (row['dataset'], row['percent']))


def reveal_duplicate_sensitivity(sources, summary):
    if ('reveal', 'pretrained') not in sources:
        return []
    functions, splits = load_dataset('reveal')
    code = [' '.join(row.code.split()) for row in functions]
    development = {code[i] for i in splits['train'] + splits['valid']}
    counts = Counter(code[i] for i in splits['test'])
    retained = {functions[i].source_row for i in splits['test'] if counts[code[i]] == 1 and code[i] not in development}
    output = []
    for model in MODELS[1:]:
        key = 'reveal', model
        if key not in sources:
            continue
        predictions = read_csv(sources[key].parent / f'{model}_predictions.csv')
        filtered = [row for row in predictions if row['split'] == 'test' and int(row['source_row']) in retained]
        labels = [int(row['label']) for row in filtered]
        scores = np.asarray([float(row['probability']) for row in filtered])
        metrics = evaluate(labels, scores, summary[key]['threshold'])
        output.append({'model': model, 'samples': len(filtered), 'positives': sum(labels),
                       **{metric: metrics[metric] for metric in CLASSIFICATION_METRICS}})
    return output


def balanced_lift(neighbors, dataset, model, scope='all', k=10):
    selected = [r for r in neighbors if (r['dataset'], r['model'], r['scope'], r['k']) == (dataset, model, scope, k)
                and r['query_class'] in ('positive', 'negative')]
    if len(selected) != 2 or any(not row['queries'] for row in selected):
        return None
    return float(np.mean([r['label_agreement'] - r['label_random_project_matched'] for r in selected]))


def associations(cold, neighbors):
    result = {}
    for dataset in sorted({row['dataset'] for row in cold}):
        usable = [r for r in cold if r['dataset'] == dataset and r['status'] == 'complete']
        candidate = [r for r in neighbors if (r['dataset'], r['model'], r['scope'], r['k'], r['query_class'])
                     == (dataset, 'pretrained', 'all', 10, 'all')]
        if not candidate:
            continue
        project_lift = candidate[0]['project_agreement'] - candidate[0]['project_random']
        label_lift = balanced_lift(neighbors, dataset, 'pretrained')
        if label_lift is None:
            continue
        low = next((r for r in usable if r['percent'] == 5), None)
        improved = [] if low is None else [r['percent'] for r in usable if r['percent'] > 5
                                            and r['teacher_valid_roc_auc'] - low['teacher_valid_roc_auc'] >= 0.03
                                            and r['pseudo_mcc'] - low['pseudo_mcc'] >= 0.05]
        weak_initial = low is not None and low['teacher_valid_roc_auc'] <= 0.55 and low['pseudo_mcc'] <= 0.10
        correlations = {}
        for a, b in (('teacher_valid_roc_auc', 'pseudo_mcc'), ('teacher_valid_roc_auc', 'delta_test_mcc'),
                     ('pseudo_mcc', 'delta_test_mcc'), ('pseudo_mcc', 'delta_test_pr_auc')):
            x, y = [r[a] for r in usable], [r[b] for r in usable]
            correlations[f'{a} vs {b}'] = float(spearmanr(x, y).statistic) if len(set(x)) > 1 and len(set(y)) > 1 else None
        result[dataset] = {'n_paired_proportions': len(usable), 'pretrained_top10_project_lift': project_lift,
                           'pretrained_top10_balanced_label_lift': label_lift, 'cold_start_ratios_meeting_gate': improved,
                           'weak_initial_teacher_and_pseudo_labels': weak_initial,
                           'run_checkpoint_control': project_lift >= 0.05 and project_lift - label_lift >= 0.05
                           and (weak_initial or bool(improved)), 'descriptive_spearman': correlations}
    return result


def stage_rows(paths, summary, neighbors):
    result = []
    for path in paths:
        config = read_json(path / 'config.json')
        dataset = config['dataset']
        stages = [file.name.removesuffix('_pseudo.json') for file in sorted(path.glob('teacher_10_step*_pseudo.json'))]
        if not stages:
            continue
        final_teacher = summary[dataset, 'supervised_10']['test']
        for teacher in [*stages, 'supervised_10']:
            step = config['low_steps'] if teacher == 'supervised_10' else int(teacher.rsplit('step', 1)[1])
            student = 'student_10' if teacher == 'supervised_10' else f'student_{teacher}'
            pseudo = read_json(path / f'{teacher}_pseudo.json')
            t, s = summary[dataset, teacher], summary.get((dataset, student))
            row = {'dataset': dataset, 'step': step, 'status': pseudo['status'],
                   'teacher_balanced_top10_label_lift': balanced_lift(neighbors, dataset, teacher),
                   'teacher_valid_roc_auc': t['valid']['roc_auc'], 'teacher_valid_mcc': t['valid']['mcc'],
                   'pool_roc_auc': pseudo['pool_metrics']['roc_auc'],
                   'pseudo_precision': pseudo.get('selected_metrics', {}).get('precision'),
                   'pseudo_mcc': pseudo.get('selected_metrics', {}).get('mcc')}
            for metric in ('roc_auc', 'pr_auc', 'mcc', 'f1'):
                row[f'teacher_test_{metric}'] = t['test'][metric]
                row[f'student_test_{metric}'] = s['test'][metric] if s else None
                row[f'delta_test_{metric}'] = s['test'][metric] - t['test'][metric] if s else None
                row[f'delta_final_teacher_test_{metric}'] = s['test'][metric] - final_teacher[metric] if s else None
            result.append(row)
    return result


def plot_cold(rows, out):
    datasets = sorted({r['dataset'] for r in rows})
    fig, axes = plt.subplots(len(datasets), 4, squeeze=False, sharey='col', figsize=(12, 3 * len(datasets)),
                            layout='constrained')
    for axs, dataset in zip(axes, datasets, strict=True):
        part = [r for r in rows if r['dataset'] == dataset]
        x = [PROPORTIONS.index(r['percent']) for r in part]
        ticks, labels = range(len(PROPORTIONS)), [str(p) for p in PROPORTIONS]
        references = {'mcc': 0, 'roc_auc': .5, 'pr_auc': part[0]['test_prevalence']}
        for ax, (metric, title) in zip(axs[:-1], [('mcc', 'MCC'), ('roc_auc', 'ROC-AUC'), ('pr_auc', 'PR-AUC')], strict=True):
            ax.plot(x, [r[f'teacher_test_{metric}'] for r in part], 'o-', color='#0072B2', label='Supervised')
            ax.plot(x, [r[f'student_test_{metric}'] for r in part], 's--', color='#D55E00', label='Self-training')
            ax.axhline(references[metric], color='0.45', linestyle=':', linewidth=1)
            ax.set(title=f'{dataset} · Test {title}', xticks=ticks, xticklabels=labels, xlabel='Labeled (%)')
            ax.grid(alpha=.2)
        ax = axs[-1]
        ax.plot(x, [r['pseudo_mcc'] for r in part], 'D-', color='#009E73', label='MCC')
        ax.plot(x, [r['pseudo_precision'] for r in part], '^--', color='#882255', label='Precision')
        ax.set(title=f'{dataset} · Selected pseudo-labels', xticks=ticks, xticklabels=labels, xlabel='Labeled (%)')
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(out / 'cold_start.png', dpi=180)
    plt.close(fig)


def plot_stages(rows, out):
    datasets = sorted({r['dataset'] for r in rows})
    measures = [('teacher_balanced_top10_label_lift', 'Balanced Top-10\nlabel lift (pp)', 100, 0),
                ('teacher_valid_roc_auc', 'Teacher validation\nROC-AUC', 1, .5),
                ('pseudo_mcc', 'Selected pseudo-label\nMCC', 1, 0),
                ('delta_final_teacher_test_mcc', 'Test MCC gain\nvs. final teacher', 1, 0)]
    fig, axes = plt.subplots(len(datasets), len(measures), squeeze=False, sharey='col',
                            figsize=(12, 3 * len(datasets)), layout='constrained')
    for axs, dataset in zip(axes, datasets, strict=True):
        part = [r for r in rows if r['dataset'] == dataset]
        steps = [r['step'] for r in part]
        for ax, (key, label, scale, reference) in zip(axs, measures, strict=True):
            ax.plot(steps, [r[key] * scale if r[key] is not None else None for r in part], 'o-', color='#0072B2')
            ax.axhline(reference, color='0.45', linestyle=':', linewidth=1)
            ax.set(title=label, xticks=steps, xlabel=f'{dataset} · Teacher updates')
            ax.grid(alpha=.2)
    fig.savefig(out / 'checkpoint_control.png', dpi=180)
    plt.close(fig)


def plot_neighbors(rows, out):
    datasets = sorted({r['dataset'] for r in rows})
    fields = [('all', 'all', 'project_agreement', 'project_random', 'Project agreement'),
              ('all', 'positive', 'label_agreement', 'label_random_project_matched', 'All candidates\nPositive labels'),
              ('all', 'negative', 'label_agreement', 'label_random_project_matched', 'All candidates\nNegative labels')]
    for scope, title in [('within_project', 'Same project'), ('cross_project', 'Other projects')]:
        for label in ('positive', 'negative'):
            fields.append((scope, label, 'label_agreement', 'label_random_project_matched', f'{title}\n{label.capitalize()} labels'))
    fig, axes = plt.subplots(len(datasets), len(fields), squeeze=False, figsize=(19, 4 * len(datasets)),
                            layout='constrained')
    values = {(r['dataset'], r['model'], r['scope'], r['k'], r['query_class']): r for r in rows}
    matrices = []
    for dataset in datasets:
        for scope, label, observed, reference, title in fields:
            matrix = np.full((len(MODELS), len(KS)), np.nan)
            for i, model in enumerate(MODELS):
                for j, k in enumerate(KS):
                    row = values.get((dataset, model, scope, k, label))
                    if row and row['queries']:
                        matrix[i, j] = 100 * (row[observed] - row[reference])
            matrices.append((dataset, title, matrix))
    bound = max(1, float(np.nanmax([np.abs(matrix) for _, _, matrix in matrices])))
    for j, (ax, (dataset, title, matrix)) in enumerate(zip(axes.flat, matrices, strict=True)):
        handle = ax.imshow(matrix, cmap='RdBu_r', vmin=-bound, vmax=bound, aspect='auto')
        ax.set(title=f'{dataset}\n{title}' if j % len(fields) == 0 else title, xticks=range(len(KS)), xticklabels=KS,
               yticks=range(len(LABELS)), yticklabels=LABELS if j % len(fields) == 0 else [], xlabel='Neighbors (k)')
        for r, c in zip(*np.where(np.isfinite(matrix)), strict=True):
            ax.text(c, r, f'{round(float(matrix[r, c]), 1) + 0.0:.1f}', va='center', ha='center', fontsize=7,
                    color='white' if abs(matrix[r, c]) > .65 * bound else 'black')
    fig.colorbar(handle, ax=axes, label='Agreement above random (percentage points)', shrink=.8)
    fig.savefig(out / 'neighbors.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Summarize completed motivation experiments and render figures')
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    sources, tables, summary = collect(args.runs)
    neighbors = [{**row, 'dataset': dataset, 'model': model}
                 for (dataset, model), file in sources.items()
                 for row in nearest_statistics(np.load(file), tables[dataset])]
    cold = cold_rows(args.runs, summary)
    stages = stage_rows(args.runs, summary, neighbors)
    sensitivity = reveal_duplicate_sensitivity(sources, summary)
    for name, rows in [('neighbors', neighbors), ('cold_start', cold), ('checkpoint_control', stages),
                       ('reveal_test_without_duplicates', sensitivity)]:
        if rows:
            write_csv(out / f'{name}.csv', tuple(rows[0]), (tuple(row[key] for key in rows[0]) for row in rows))
    write_json(out / 'associations.json', associations(cold, neighbors))
    historical_icvul(Path('results/icvul_seed42'), out)
    plot_cold(cold, out)
    plot_neighbors(neighbors, out)
    if stages:
        plot_stages(stages, out)


if __name__ == '__main__':
    main()
