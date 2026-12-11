import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path('results/pnu_diagnostics')
DATASETS = ('reveal', 'devign', 'diversevul')
NAMES = ('ReVeal', 'Devign', 'DiverseVul')
STYLE = {'pn': ('PN', '#333333', 'o', '-'),
         'nnpu': ('PN + nnPU', '#0072B2', 's', '--'),
         'nnnu': ('PN + nnNU', '#A23E00', '^', ':')}
PRECISION_TARGETS = (.2, .3, .5, .7, .9)


def load():
    return {(ds, ratio): json.loads((ROOT / ds / f'label{ratio}' / 'diagnostics.json').read_text())
            for ds in DATASETS for ratio in (5, 10)}


def save(figure, axes, name, legend):
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        figure.legend(handles, labels, loc='outside upper center', ncol=legend, frameon=False)
    figure.savefig(ROOT / f'{name}.png', dpi=180, facecolor='white')
    plt.close(figure)


def score_plots(data):
    for kind in ('positive_coverage', 'calibration'):
        figure, axes = plt.subplots(2, 3, figsize=(10.8, 5.9), sharex=True, sharey=True, layout='constrained')
        for row, ratio in enumerate((5, 10)):
            for col, (ds, title) in enumerate(zip(DATASETS, NAMES, strict=True)):
                ax = axes[row, col]
                ax.set(title=f'{title}, {ratio}% labeled', xlim=(0, 1), ylim=(0, 1))
                if kind == 'calibration':
                    ax.plot([0, 1], [0, 1], color='#777777', linestyle='--', lw=1, label='Perfect calibration')
                for mode, (label, color, marker, line) in STYLE.items():
                    result = data[ds, ratio]['teachers'][mode]['scores']
                    if kind == 'positive_coverage':
                        values = [result['coverage_at_precision'][str(t)] for t in PRECISION_TARGETS]
                        recall = [v['recall'] if v is not None else np.nan for v in values]
                        ax.plot(PRECISION_TARGETS, recall, color=color, marker=marker, linestyle=line, label=label)
                    else:
                        bins = result['bins']
                        ax.scatter([b['score'] for b in bins], [b['positive_fraction'] for b in bins],
                                   s=23, color=color, marker=marker, label=label)
                ax.grid(alpha=.18)
        figure.supxlabel('Minimum precision' if kind == 'positive_coverage' else 'Mean predicted positive probability')
        figure.supylabel('Maximum positive recall' if kind == 'positive_coverage' else 'Observed positive fraction')
        save(figure, axes, kind, 4)


def risk_plot(data):
    figure, axes = plt.subplots(2, 3, figsize=(10.8, 5.8), sharex=True, sharey=True, layout='constrained')
    for row, ratio in enumerate((5, 10)):
        for col, (ds, title) in enumerate(zip(DATASETS, NAMES, strict=True)):
            ax = axes[row, col]
            ax.set(title=f'{title}, {ratio}% labeled', xticks=range(3), xticklabels=('PN', 'PN+nnPU', 'PN+nnNU'))
            ax.axhline(0, color='#777777', lw=1)
            for j, (risk, label, color, marker) in enumerate((('nnpu', 'Clipped PU', '#0072B2', 's'),
                                                               ('nnnu', 'Clipped NU', '#A23E00', '^'))):
                stats = [data[ds, ratio]['teachers'][mode]['risk']['risk'][risk] for mode in STYLE]
                x = np.arange(3) + (.12 if j else -.12)
                ax.errorbar(x, [v['replay_bias'] for v in stats], yerr=[v['replay_sd'] for v in stats],
                            color=color, markersize=4, linestyle='none', marker=marker, capsize=2, label=label)
                ax.scatter(x, [v['full_bias'] for v in stats], facecolors='none', edgecolors=color, marker=marker,
                           s=50, label='Full pool' if not j else None)
    figure.supylabel('Estimated risk minus reference BCE')
    save(figure, axes, 'risk_bias', 3)


def error_plot(data):
    figure, axes = plt.subplots(2, 3, figsize=(10.8, 5.7), sharex=True, sharey=True, layout='constrained')
    maximum = max(max(r['errors_before'], r['errors_after']) for case in data.values()
                  for turns in case['ssl'].values() for r in turns)
    for row, ratio in enumerate((5, 10)):
        for col, (ds, title) in enumerate(zip(DATASETS, NAMES, strict=True)):
            ax = axes[row, col]
            ax.set(title=f'{title}, {ratio}% labeled', xticks=(0, 1, 2, 3), ylim=(0, 1.07 * maximum))
            for arm, label, color, marker, line in (('pn_ssl', 'PN + SSL', '#333333', 'o', '-'),
                                                     ('pnu_ssl', 'PNU + SSL', '#0072B2', 's', '--')):
                turns = data[ds, ratio]['ssl'][arm]
                ax.plot(range(4), [turns[0]['errors_before'], *(r['errors_after'] for r in turns)],
                        color=color, marker=marker, linestyle=line, label=label)
            ax.grid(alpha=.18)
    figure.supxlabel('Completed SSL rounds')
    figure.supylabel('Wrong predictions on the fixed panel (n=2,048)')
    save(figure, axes, 'panel_errors', 2)


if __name__ == '__main__':
    data = load()
    score_plots(data)
    risk_plot(data)
    error_plot(data)
