import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from scripts.analyze_detection import evaluate_file
from scripts.analyze_exploration import DATASET_NAMES, REVIEW_NAMES, REVIEW_OUT
from scripts.analyze_factorial import reveal_unique_test, summarize
from scripts.analyze_prior_weak import save
from scripts.run_factorial import SEEDS
from scripts.run_icvul import read_csv
from scripts.run_review import ARMS, DATASETS
from scripts.run_review_ssl import BADGE_ARMS, JOINT_ARMS, OUTPUT as RUNS, REVIEWS


OUTPUT = Path('results/review_ssl_summary')
STRATEGIES = (*ARMS, *BADGE_ARMS)
METRICS = ('mcc', 'pr_auc', 'roc_auc', 'top_100_recall')
NAMES = {**REVIEW_NAMES, 'badge': 'BADGE', 'risk_badge': 'Risk-BADGE'}


def load(path):
    return json.loads(path.read_text())


def collect(seeds):
    unique = reveal_unique_test()
    stage1, followup, pseudo, coverage, replay = [], [], [], [], []
    for row in read_csv(REVIEW_OUT / 'coverage.csv'):
        if int(row['seed']) in seeds and row['arm'] in ARMS:
            coverage.append({**row, **{k: int(v) for k, v in row.items()
                                       if k not in ('dataset', 'arm', 'subset', 'field')}})
    for dataset in DATASETS:
        view = unique if dataset == 'reveal' else None
        for seed in seeds:
            key = f'{dataset}_seed{seed}'
            old, run = REVIEWS / key, RUNS / key
            saved = load(run / 'config.json')
            baseline = evaluate_file(Path(saved['review']['supervised_from']), view)
            scope = {'dataset': dataset, 'seed': seed}
            for arm in STRATEGIES:
                folder = run if arm in BADGE_ARMS else old
                series = {**scope, 'arm': arm}
                review = load(folder / f'{arm}_review.json')
                found = review['reference_positive']
                for split, values in evaluate_file(folder / f'{arm}_predictions.csv', view).items():
                    stage1.append({**series, 'split': split, 'reference_positive': found,
                                   **{m: values[m] for m in METRICS},
                                   **{f'delta_{m}': values[m] - baseline[split][m] for m in METRICS}})
                if arm in BADGE_ARMS:
                    for subset, details in review['coverage'].items():
                        n = review['samples'] if subset == 'all' else found
                        for field, values in details.items():
                            coverage.append({**series, 'subset': subset, 'field': field, 'rows': n,
                                             'known_rows': values['known_rows'], 'missing_rows': n - values['known_rows'],
                                             'distinct': values['distinct'], 'new_vs_initial': values['new_vs_initial']})
                if arm in JOINT_ARMS:
                    sup = evaluate_file(run / f'{arm}_supervised_predictions.csv', view)
                    ssl = evaluate_file(run / f'{arm}_ssl_predictions.csv', view)
                    for split in sup:
                        followup.append({**series, 'split': split,
                                         **{f'supervised_{m}': sup[split][m] for m in METRICS},
                                         **{f'ssl_{m}': ssl[split][m] for m in METRICS},
                                         **{f'delta_{m}': ssl[split][m] - sup[split][m] for m in METRICS}})
                    use = load(run / f'{arm}_pseudo.json')
                    counts = Counter({int(k): v for k, v in use['counts'].items()})
                    pseudo.append({**series, 'pool': use['pool'], 'scanned': use['scanned'],
                                   'accepted': use['accepted'], 'negative': counts[0], 'positive': counts[1]})
                    if arm not in BADGE_ARMS:
                        archived, rebuilt = (load(path / f'{arm}.json')['test'] for path in (old, run))
                        replay.append({**series, **load(run / f'{arm}_replay.json'),
                                       **{f'delta_test_{m}': rebuilt[m] - archived[m]
                                          for m in ('mcc', 'pr_auc', 'roc_auc')}})
    return stage1, followup, pseudo, coverage, replay


def scatter(stage1, seeds):
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(10.5, 4), layout='constrained', sharex=True)
    colors = ('#767676', '#d55e00', '#0072b2', '#009e73', '#6f488e', '#af7300')
    markers = ('o', 's', '^', 'D', 'P', 'v')
    for dataset, ax in zip(DATASETS, axes, strict=True):
        for arm, color, marker in zip(STRATEGIES, colors, markers, strict=True):
            points = [r for r in stage1 if r['dataset'] == dataset and r['split'] == 'test' and r['arm'] == arm]
            ax.scatter([r['reference_positive'] for r in points], [100 * r['pr_auc'] for r in points],
                       c=color, marker=marker, s=46, alpha=.82, edgecolors='white', linewidths=.45)
        ax.set(title=DATASET_NAMES[dataset], xlim=(-5, 205), xticks=(0, 50, 100, 150, 200))
        ax.grid(axis='y', alpha=.22)
        ax.set_axisbelow(True)
    legend = [Line2D([], [], marker=m, color=c, linestyle='', markersize=6, label=NAMES[a])
              for a, c, m in zip(STRATEGIES, colors, markers, strict=True)]
    seed_text = ', '.join(str(seed) for seed in seeds)
    fig.legend(handles=legend, loc='outside lower center', ncols=len(STRATEGIES), frameon=False)
    fig.suptitle(f'Test performance after 200 human reviews ({seed_text})', fontsize=12)
    axes[1].set_xlabel('Reference-positive functions found', fontsize=11)
    fig.supylabel('Test PR-AUC (%)', fontsize=11)
    fig.savefig(OUTPUT / 'discovery_pr_auc.png', dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Summarize BADGE reviews and paired semi-supervised continuations')
    parser.add_argument('--seed', nargs='+', type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stage1, followup, pseudo, coverage, replay = collect(args.seed)
    by_group = ('dataset', 'arm', 'split')
    save(OUTPUT, 'review_metrics', stage1)
    save(OUTPUT, 'review_summary', summarize(stage1, by_group))
    save(OUTPUT, 'followup_metrics', followup)
    save(OUTPUT, 'followup_summary', summarize(followup, by_group))
    save(OUTPUT, 'pseudo_counts', pseudo)
    save(OUTPUT, 'coverage', coverage)
    save(OUTPUT, 'checkpoint_replay', replay)
    scatter(stage1, args.seed)
