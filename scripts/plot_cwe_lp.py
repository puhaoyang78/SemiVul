import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from scripts.run_icvul import read_csv


ROOT = Path('results/cwe_lp')
DATASETS = {'diversevul': 'DiverseVul', 'bigvul': 'BigVul', 'icvul': 'ICVul'}
COLORS = ('#16425b', '#b65730', '#387a54')


def load(dataset, name):
    return json.loads((ROOT / dataset / name).read_text())


def plot_distributions():
    fig, ax = plt.subplots(figsize=(6.4, 3.5), layout='constrained')
    for (dataset, title), color in zip(DATASETS.items(), COLORS, strict=True):
        counts = sorted(load(dataset, 'data.json')['retained']['cwe_counts'].values(), reverse=True)
        ax.loglog(range(1, len(counts) + 1), counts, label=title, lw=1.8, color=color)
    ax.set(xlabel='CWE rank by frequency', ylabel='Positive functions with the recorded CWE')
    ax.legend(frameon=False)
    ax.grid(alpha=.18)
    fig.savefig(ROOT / 'cwe_long_tail.png', dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2), sharey='row', layout='constrained')
    for dataset, title, axes_column in zip(DATASETS, DATASETS.values(), axes.T, strict=True):
        top, bottom = axes_column
        stats = load(dataset, 'neighbors_fine.json')
        for scope, label, color, key, style in (
            ('all', 'All pairs', '.55', 'macro', '-'),
            ('different_event', 'Different event', COLORS[0], 'macro', '-'),
            ('cross_project', 'Cross-project', COLORS[2], 'macro', '-'),
            ('cross_project', 'Matched random', COLORS[2], 'random_macro', '--'),
        ):
            values = stats[scope]['agreement']
            top.plot([r['k'] for r in values], [r[key] for r in values], marker='o', ms=3, lw=1.5,
                     color=color, ls=style, label=label)
        top.set(title=title, xlabel='Number of neighbors', xticks=[1, 5, 10, 20], ylim=(0, None))
        top.yaxis.set_major_formatter(PercentFormatter(1))
        top.grid(alpha=.18)
        pair_rows = [r for r in read_csv(ROOT / dataset / 'pair_similarities_fine.csv') if r['scope'] == 'cross_project']
        for key, caption, color in zip(('same', 'different', 'sibling'), ('Same CWE', 'Different CWE', 'Sibling CWE'), COLORS, strict=True):
            usable = [r for r in pair_rows if r[key] != '']
            counts = Counter(r['cwe'] for r in usable)
            if usable:
                bottom.ecdf([float(r[key]) for r in usable], weights=[1 / counts[r['cwe']] for r in usable],
                            label=caption, color=color, lw=1.4, compress=True)
        bottom.set(xlabel='Cosine similarity', ylim=(0, 1.02))
        bottom.grid(alpha=.18)
    axes[0, 0].set_ylabel('Macro CWE agreement')
    axes[1, 0].set_ylabel('Cross-project cumulative fraction')
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].legend(frameon=False, fontsize=8)
    fig.savefig(ROOT / 'cwe_similarity.png', dpi=200)
    plt.close(fig)


def plot_fine_tuned():
    fig, (near, intervals) = plt.subplots(1, 2, figsize=(9.4, 3.7), layout='constrained')
    for i, ((dataset, title), color) in enumerate(zip(DATASETS.items(), COLORS, strict=True)):
        old = load(dataset, 'neighbors_fine.json')['cross_project']['agreement']
        new = load(dataset, 'fine_tuned/neighbors_fine.json')['cross_project']
        ks = [r['k'] for r in old]
        f, a = [r['macro'] for r in old], [r['macro'] for r in new['agreement']]
        near.plot(ks, f, '--o', color=color, lw=1.3, ms=3, alpha=.7, label=f'{title} Frozen')
        near.plot(ks, a, '-o', color=color, lw=1.8, ms=3, label=f'{title} Fine-tuned')
        low, high = [100 * v for v in new['paired_project_bootstrap'][-1]['percentile_95']]
        intervals.hlines(i, low, high, color=color, lw=2)
        intervals.scatter(100 * (a[-1] - f[-1]), i, color=color, s=28, zorder=3)
    near.set(xlabel='Number of neighbors', ylabel='Cross-project macro CWE agreement', xticks=[1, 5, 10, 20])
    near.yaxis.set_major_formatter(PercentFormatter(1))
    near.legend(ncol=2, frameon=False, fontsize=7)
    intervals.axvline(0, color='.55', lw=1, ls=':')
    intervals.set(xlabel='Top-20 change (percentage points)', yticks=range(len(DATASETS)),
                  yticklabels=list(DATASETS.values()), ylim=(len(DATASETS) - .5, -.5), title='Paired 95% project bootstrap intervals')
    near.grid(alpha=.18)
    intervals.grid(axis='x', alpha=.18)
    fig.savefig(ROOT / 'cwe_fine_tuned_neighbors.png', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plot CWE frequency and neighborhood comparisons')
    parser.add_argument('--fine-tuned', action='store_true')
    if parser.parse_args().fine_tuned:
        plot_fine_tuned()
    else:
        plot_distributions()
