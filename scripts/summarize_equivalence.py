import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from scripts.analyze_prior_weak import save
from scripts.run_equivalence import OUTPUT as RUNS
from scripts.run_factorial import SEEDS
from scripts.run_icvul import read_csv, write_json
from scripts.run_review import DATASETS
from src.equivalence import PROTOCOL, VIEWS


OUTPUT = Path('results/equivalence_summary')
NAMES = ('ReVeal', 'Devign', 'DiverseVul')


def original_prediction_audit(record):
    def signature(key):
        path = record[key]
        if path and Path(path).is_file():
            return [(r['split'], r['source_row'], r['label']) for r in read_csv(Path(path))]
        return None

    supervised = signature('supervised_predictions')
    standard = signature('standard_predictions')
    return {'supervised_original_rows': len(supervised) if supervised is not None else None,
            'standard_original_rows': len(standard) if standard is not None else None,
            'original_cohorts_aligned': supervised == standard if supervised is not None and standard is not None else None}


def read(seeds):
    audits, consistency, accuracy, repairs, models = [], [], [], [], []
    for dataset in DATASETS:
        for seed in seeds:
            folder = RUNS / f'{dataset}_seed{seed}'
            complete = json.loads((folder / 'completed.json').read_text())
            if complete['protocol'] != PROTOCOL or set(complete['views']) != set(VIEWS):
                raise ValueError(f'Inconsistent transformation protocol at {folder}')
            scope = {'dataset': dataset, 'seed': seed}
            for name, result in (('transform_audit', audits), ('consistency', consistency), ('matched_accuracy', accuracy)):
                result.extend({**scope, **row} for row in read_csv(folder / f'{name}.csv'))
            repairs.append({**scope, **json.loads((folder / 'repairs.json').read_text())})
            models.append({**complete, **original_prediction_audit(complete)})
    return audits, consistency, accuracy, repairs, models


def decision(rows, accuracy):
    details = []
    for dataset in DATASETS:
        for view in VIEWS:
            condition = {'dataset': dataset, 'seed': 42, 'transform': view, 'scope': 'untruncated'}
            paired = next(r for r in rows if r['split'] == 'unlabeled' and all(r[k] == v for k, v in condition.items()))
            quality = next(r for r in accuracy if r['prediction'] == 'all' and all(r[k] == v for k, v in condition.items()))
            conflict = int(paired['conflicts']) >= 10 and float(paired['conflict_per_original_confident']) >= .005
            reliability = int(quality['matched_per_group']) >= 30 and float(quality['stable_minus_unstable']) >= .02
            details.append({'dataset': dataset, 'transform': view, 'high_confidence_conflicts': conflict,
                            'higher_stable_accuracy': reliability})
    return {'signals': details, 'run_training': any(
        sum(r[s] for r in details if r['transform'] == view) >= 2
        for view in VIEWS for s in ('high_confidence_conflicts', 'higher_stable_accuracy'))}


def figure(rows, seeds):
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.6), sharex=True, layout='constrained')
    styles = (('whitespace', -0.17, '#0072b2', 'o'), ('comments', 0, '#d55e00', 's'),
              ('trailing_comment', 0.17, '#007e66', 'D'))
    for metric, label, ax in zip(('flip_rate', 'conflict_rate'),
                                 ('Label flip rate (%)', 'High-confidence conflict rate (%)'), axes, strict=True):
        for view, offset, color, marker in styles:
            for j, dataset in enumerate(DATASETS):
                values = [100 * float(r[metric]) for r in rows if r['dataset'] == dataset and r['transform'] == view
                          and r['split'] == 'test' and r['scope'] == 'all' and r[metric] != '']
                ax.scatter([j + offset] * len(values), values, color=color, marker=marker, s=33, alpha=.78, clip_on=False)
        ax.set(xticks=range(3), xticklabels=NAMES, ylabel=label, ylim=(0, None), xlim=(-.43, 2.43))
        ax.grid(axis='y', alpha=.25)
    labels = {'whitespace': 'Whitespace', 'comments': 'Comment removal', 'trailing_comment': 'Trailing comment'}
    fig.legend(handles=[Line2D([], [], marker=m, color=c, linestyle='', label=labels[v])
                        for v, _, c, m in styles], loc='outside lower center', ncols=3, frameon=False)
    fig.suptitle('Frozen CodeBERT on equivalent code · ' + ', '.join(map(str, seeds)), fontsize=11)
    fig.savefig(OUTPUT / 'prediction_stability.png', dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Summarize fixed-format CodeBERT equivalence diagnostics')
    parser.add_argument('--seed', nargs='+', type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    if 42 not in args.seed:
        parser.error('The comparison requires seed 42 for the predeclared training decision')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    audit, consistency, matched, repairs, inventory = read(args.seed)
    for filename, rows in (('transform_audit', audit), ('consistency', consistency), ('matched_accuracy', matched),
                           ('repair_pairs', repairs), ('model_inventory', inventory)):
        save(OUTPUT, filename, rows)
    write_json(OUTPUT / 'replication_gate.json', decision(consistency, matched))
    figure(consistency, args.seed)
