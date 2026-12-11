import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
from matplotlib import pyplot as plt

from scripts.analyze_detection import prediction_arrays
from scripts.analyze_factorial import summarize
from scripts.analyze_prior_weak import save
from scripts.run_density import DIAGNOSTIC, FORMAL, OUTPUT as RUNS
from scripts.run_factorial import SEEDS
from scripts.run_icvul import read_csv, write_json
from scripts.run_review import DATASETS
from src.evaluation import evaluate, validation_threshold


OUTPUT = Path('results/density_summary')
METRICS = ('mcc', 'pr_auc', 'roc_auc', 'recall')
CONTRASTS = (('density_weighted', 'standard'), ('density_diverse', 'standard'),
             ('concentrated_errors', 'dispersed_errors'))
NAMES = ('ReVeal', 'Devign', 'DiverseVul')


def evaluate_run(scope, holdout, paths):
    signature = None
    for method, path in paths.items():
        predictions = read_csv(path)
        current = [(r['source_row'], r['split'], r['label']) for r in predictions]
        if signature is not None and current != signature:
            raise ValueError(f'Mismatched predictions in {path}')
        signature = current
        clean = [r for r in predictions if (r['split'], r['source_row']) in holdout]
        if len(clean) != len(holdout):
            raise ValueError(f'Incomplete deduplicated holdout in {path}')
        valid = [r for r in clean if r['split'] == 'valid']
        test = [r for r in clean if r['split'] == 'test']
        threshold = validation_threshold(*prediction_arrays(valid))
        for view, members in (('valid', valid), ('test', test),
                              ('near_errors', [r for r in test if holdout['test', r['source_row']]]),
                              ('other_test', [r for r in test if not holdout['test', r['source_row']]])):
            labels, probabilities = prediction_arrays(members)
            if not 0 < int(labels.sum()) < len(labels):
                raise ValueError(f'{view} has no class comparison in {path}')
            values = evaluate(labels, probabilities, threshold)
            yield {**scope, 'method': method, 'view': view, 'functions': len(labels),
                   'positives': int(labels.sum()), **{m: values[m] for m in METRICS}}


def error_boundaries(folder, cutoff):
    original = read_csv(folder / 'concentrated_errors_selection.csv')
    ids = [int(r['source_row']) for r in original]
    with np.load(folder / 'embeddings.npz') as archive:
        index = {i: j for j, i in enumerate(archive['source_row'])}
        x = archive['vectors'][[index[i] for i in ids]].astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    result = {}
    for arm in DIAGNOSTIC:
        incorrect = {int(r['source_row']) for r in read_csv(folder / f'{arm}_selection.csv') if r['label'] == '1'}
        mask = np.array([i in incorrect for i in ids])
        similarity = x[mask] @ x[~mask].T
        result[arm] = {'correct_neighbors_per_error': float((similarity >= cutoff).sum() / mask.sum()),
                       'fraction_with_high_cosine_correct_neighbor': float((similarity.max(1) >= cutoff).mean())}
    return result


def collect(seeds):
    per_bin, controls, metrics, cases = [], [], [], []
    for dataset in DATASETS:
        for seed in seeds:
            folder = RUNS / f'{dataset}_seed{seed}'
            scope = {'dataset': dataset, 'seed': seed}
            per_bin.extend({**scope, **r} for r in read_csv(folder / 'density_diagnostics.csv'))
            controls.extend({**scope, **r} for r in read_csv(folder / 'matched_density.csv'))
            case = json.loads((folder / 'analysis.json').read_text())
            case['noise']['mixed_label_edges'] = error_boundaries(folder, case['cosine_cutoff'])
            cases.append({**scope, **case, 'cohort': json.loads((folder / 'cohort.json').read_text())})
            holdout = {(r['split'], r['source_row']): bool(int(r['near_errors']))
                       for r in read_csv(folder / 'holdout_regions.csv')}
            paths = {'supervised': Path(case['supervised_predictions']),
                     **{a: folder / f'{a}_predictions.csv' for a in (*FORMAL, *DIAGNOSTIC)}}
            metrics.extend(evaluate_run(scope, holdout, paths))
    return per_bin, controls, metrics, cases


def differences(metrics):
    index = {(r['dataset'], r['seed'], r['view'], r['method']): r for r in metrics}
    for (dataset, seed, view, method), r in index.items():
        for focal, control in CONTRASTS:
            if focal == method:
                other = index[dataset, seed, view, control]
                yield {'dataset': dataset, 'seed': seed, 'view': view, 'method': focal, 'reference': control,
                       **{m: r[m] - other[m] for m in METRICS}}


def density_figure(per_bin):
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.6), sharex=True, layout='constrained')
    for dataset, name, ax in zip(DATASETS, NAMES, axes, strict=True):
        for scheme, color, marker in (('cosine', '#0072b2', 'o'), ('jaccard', '#d55e00', 's')):
            selected = [r for r in per_bin if r['dataset'] == dataset and r['metric'] == scheme
                        and r['k'] == '20' and r['prediction'] == '0']
            values = []
            for group in range(1, 6):
                rows = [r for r in selected if r['quintile'] == str(group) and r['pseudo_accuracy']]
                values.append(100 * np.average([float(r['pseudo_accuracy']) for r in rows],
                                                weights=[int(r['confident']) for r in rows]) if rows else np.nan)
            ax.plot(range(1, 6), values, marker=marker, color=color, label=scheme.capitalize())
        ax.set(title=name, xticks=range(1, 6))
        ax.grid(axis='y', alpha=.22)
    axes[1].set_xlabel('Within-class density quintile (sparse to dense)')
    fig.supylabel('Negative pseudo-label accuracy (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=2, frameon=False)
    fig.savefig(OUTPUT / 'density_quality.png', dpi=220)
    plt.close(fig)


def effect_figure(deltas):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True, layout='constrained')
    titles = ('Weighted vs. standard', 'Diverse vs. standard', 'Concentrated vs. dispersed')
    for (arm, _), title, ax in zip(CONTRASTS, titles, axes, strict=True):
        for j, dataset in enumerate(DATASETS):
            cases = [r for r in deltas if r['dataset'] == dataset and r['view'] == 'test' and r['method'] == arm]
            ax.scatter([j] * len(cases), [100 * r['pr_auc'] for r in cases], s=48,
                       marker=('o', 's', 'D')[j], color=('#0072b2', '#d55e00', '#007e66')[j])
        ax.axhline(0, color='.55', linestyle=':')
        ax.set(title=title, xticks=range(3), xticklabels=NAMES, xlim=(-.5, 2.5))
        ax.grid(axis='y', alpha=.22)
    fig.supylabel('Test PR-AUC difference (pp)')
    fig.savefig(OUTPUT / 'paired_effects.png', dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Summarize deduplicated density experiment results')
    parser.add_argument('--seed', nargs='+', type=int, choices=SEEDS, default=[42])
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    per_bin, controls, metrics, cases = collect(args.seed)
    delta = list(differences(metrics))
    save(OUTPUT, 'density_diagnostics', per_bin)
    save(OUTPUT, 'matched_density', controls)
    save(OUTPUT, 'metrics', metrics)
    save(OUTPUT, 'paired_deltas', delta)
    save(OUTPUT, 'metrics_summary', summarize(metrics, ('dataset', 'method', 'view')))
    write_json(OUTPUT / 'cases.json', cases)
    density_figure(per_bin)
    effect_figure(delta)
