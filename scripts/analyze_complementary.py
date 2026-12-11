import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt

from scripts.analyze_detection import evaluate_file, prediction_arrays
from scripts.analyze_factorial import reveal_unique_test, summarize
from scripts.analyze_prior_weak import save
from scripts.analyze_review_ssl import DATASET_NAMES, METRICS, OUTPUT as STANDARD_SUMMARY, STRATEGIES, load
from scripts.run_factorial import SEEDS, load_data
from scripts.run_icvul import read_csv
from scripts.run_review import DATASETS, diverse_split
from scripts.run_review_ssl import BADGE_ARMS, COMPLEMENTARY, CONFIDENCE, JOINT_ARMS, OUTPUT as STANDARD, REVIEWS
from src.data import DEVIGN
from src.evaluation import evaluate, label_metrics
from src.pseudo import risk_deciles


OUTPUT = Path('results/complementary_summary')
COMPLEMENT = 'high_risk_complementary'


def saved_metrics(seeds):
    return {(r['dataset'], int(r['seed']), r['split'], r['arm']): r
            for r in read_csv(STANDARD_SUMMARY / 'followup_metrics.csv') if int(r['seed']) in seeds}


def strategy_gaps(old):
    for (dataset, seed, split, arm), r in old.items():
        if arm == 'high_risk':
            continue
        risk = old[dataset, seed, split, 'high_risk']
        for metric in METRICS:
            sup, ssl = (float(r[f'{group}_{metric}']) - float(risk[f'{group}_{metric}'])
                        for group in ('supervised', 'ssl'))
            yield {'dataset': dataset, 'seed': seed, 'split': split, 'other': arm, 'metric': metric,
                   'other_minus_high_risk_supervised': sup, 'other_minus_high_risk_ssl': ssl,
                   'absolute_gap_reduction': abs(sup) - abs(ssl)}


def diagnostic_metrics(truth, labels, measured=None):
    m = measured or (label_metrics(truth, labels) if len(truth) else {})
    (tn, fp), (fn, tp) = m.get('confusion_matrix', ((0, 0), (0, 0)))
    n = tn + fp + fn + tp
    return {'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
            'accuracy': m['accuracy'] if n else None,
            'precision': m['precision'] if tp + fp else None,
            'recall': m['recall'] if tp + fn else None,
            'mcc': m['mcc'] if all((tp + fp, tp + fn, tn + fp, tn + fn)) else None}


def review_sets(old, standard):
    return {a: {int(r['source_row']) for r in read_csv((standard if a in BADGE_ARMS else old) / f'{a}_review.csv')}
            for a in STRATEGIES}


def pseudo_data(path):
    rows = read_csv(path)
    by_id = {int(r['source_row']): (int(r['pseudo_label']), float(r['probability'])) for r in rows}
    if len(by_id) != len(rows) or any(not 0 <= p <= 1 or y != int(p >= .5) or max(p, 1-p) < CONFIDENCE
                                     for y, p in by_id.values()):
        raise ValueError(f'Invalid pseudo-labels in {path}')
    return by_id


def coverage_stats(scope, truth, scores, bins, reviews, pseudo):
    members = defaultdict(list)
    for i, b in bins.items():
        members[b].append(i)
    common = bins.keys() - set().union(*reviews.values())
    for arm, reviewed in (*reviews.items(), (COMPLEMENT, reviews['high_risk'])):
        extra = pseudo.get(arm, {})
        if not extra.keys() <= common:
            raise ValueError(f'Pseudo-labels overlap with reviewed or outside-pool IDs for {scope}, {arm}')
        for band, ids in members.items():
            human = reviewed.intersection(ids)
            guessed = extra.keys() & set(ids)
            n = len(ids)
            gold = [truth[i] for i in guessed]
            prediction = [extra[i][0] for i in guessed]
            yield {**scope, 'arm': arm, 'risk_decile': band + 1, 'pool': n,
                   'risk_min': scores[ids[0]], 'risk_max': scores[ids[-1]],
                   'pool_reference_positive': sum(truth[i] for i in ids), 'eligible_after_review': sum(i in common for i in ids),
                   'reviewed': len(human), 'reviewed_reference_positive': sum(truth[i] for i in human),
                   'pseudo': len(guessed), 'pseudo_positive': sum(prediction), 'pseudo_reference_positive': sum(gold),
                   'shared_with_standard': len(guessed & pseudo['high_risk'].keys()) if arm == COMPLEMENT else None,
                   'human_fraction': len(human) / n, 'combined_fraction': (len(human) + len(guessed)) / n,
                   'pseudo_mean_confidence': mean(max(extra[i][1], 1 - extra[i][1]) for i in guessed) if guessed else None,
                   **{f'pseudo_{k}': v for k, v in diagnostic_metrics(gold, prediction).items()}}


def detection_by_risk(scope, teacher_path, boundaries, paths, unique):
    ref = read_csv(teacher_path)
    signature = [(r['source_row'], r['split'], r['label']) for r in ref]
    groups = defaultdict(list)
    for j, r in enumerate(ref):
        i = int(r['source_row'])
        band = bisect_right(boundaries, (float(r['probability']), i))
        groups[r['split'], band].append(j)
        if unique is not None and r['split'] == 'test' and i in unique:
            groups['test_unique', band].append(j)
    views = ('valid', 'test', 'test_unique') if unique is not None else ('valid', 'test')
    for name, path in paths.items():
        preds = read_csv(path)
        if [(r['source_row'], r['split'], r['label']) for r in preds] != signature:
            raise ValueError(f'Predictions do not match the initial teacher holdout: {path}')
        y, p = prediction_arrays(preds)
        threshold = load(path.with_name(path.name.removesuffix('_predictions.csv') + '.json'))['threshold']
        for split in views:
            for band in range(10):
                ids = groups[split, band]
                labels, scores = y[ids], p[ids]
                positives = int(labels.sum())
                rank = evaluate(labels, scores, threshold) if 0 < positives < len(labels) else {}
                yield {**scope, 'method': name, 'split': split, 'risk_decile': band + 1,
                       'functions': len(ids), 'reference_positive': positives, 'threshold': threshold,
                       **diagnostic_metrics(labels, scores >= threshold, rank),
                       'pr_auc': rank.get('pr_auc'), 'roc_auc': rank.get('roc_auc')}


def collect(seeds, old_metrics):
    coverage, risk_metrics, methods, deltas = [], [], [], []
    unique = reveal_unique_test()
    for dataset in DATASETS:
        rows = (diverse_split() if dataset == 'diversevul' else load_data(dataset, DEVIGN))[0]
        truth = {r.source_row: r.label for r in rows}
        del rows
        view = unique if dataset == 'reveal' else None
        for seed in seeds:
            key = f'{dataset}_seed{seed}'
            scope = {'dataset': dataset, 'seed': seed}
            old, standard, comp = REVIEWS / key, STANDARD / key, COMPLEMENTARY / key
            pool = read_csv(old / 'teacher_pool.csv')
            probabilities = {int(r['source_row']): float(r['probability']) for r in pool}
            if len(probabilities) != len(pool):
                raise ValueError(f'Duplicate teacher pool IDs in {old}')
            bins, boundaries = risk_deciles(probabilities)
            reviews = review_sets(old, standard)
            selected = {arm: pseudo_data(standard / f'{arm}_pseudo.csv') for arm in JOINT_ARMS}
            selected[COMPLEMENT] = pseudo_data(comp / 'complementary_pseudo.csv')
            count = lambda data: Counter(y for y, _ in data.values())
            if count(selected[COMPLEMENT]) != count(selected['high_risk']):
                raise ValueError(f'Unmatched pseudo-label quotas for {key}')
            coverage.extend(coverage_stats(scope, truth, probabilities, bins, reviews, selected))
            initial = Path(load(comp / 'config.json')['followup']['checkpoint'])
            teacher_path = (comp / 'initial_teacher_predictions.csv' if dataset == 'diversevul' else
                            initial.with_name(f'{initial.name}_predictions.csv'))
            comp_path = comp / 'complementary_predictions.csv'
            paths = {f'{a}_{g}': standard / f'{a}_{g}_predictions.csv' for a in JOINT_ARMS for g in ('supervised', 'ssl')}
            paths[COMPLEMENT] = comp_path
            risk_metrics.extend(detection_by_risk(scope, teacher_path, boundaries, paths, view))
            for split, values in evaluate_file(comp_path, view).items():
                alt = {m: values[m] for m in METRICS}
                base = {f'{a}_{g}': {m: float(old_metrics[dataset, seed, split, a][f'{g}_{m}']) for m in METRICS}
                        for a, g in (('high_risk', 'supervised'), ('high_risk', 'ssl'), ('mixed', 'ssl'))}
                for method, results in {**base, COMPLEMENT: alt}.items():
                    methods.append({**scope, 'split': split, 'method': method, **results})
                deltas.append({**scope, 'split': split, **{m: alt[m] - base['high_risk_ssl'][m] for m in METRICS}})
    return coverage, risk_metrics, methods, deltas


def coverage_figure(coverage, seeds):
    groups = defaultdict(list)
    for r in coverage:
        groups[r['dataset'], r['arm'], r['risk_decile']].append(r)
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.6), sharex=True, layout='constrained')
    series = (('High-risk review', 'high_risk', 'human_fraction', 's', '#6d6d6d'),
              ('High-risk + Standard SSL', 'high_risk', 'combined_fraction', 'o', '#0072b2'),
              ('High-risk + Complementary SSL', COMPLEMENT, 'combined_fraction', 'D', '#d55e00'))
    bands = range(1, 11)
    for dataset, ax in zip(DATASETS, axes, strict=True):
        for label, arm, field, marker, color in series:
            values = [100 * mean(r[field] for r in groups[dataset, arm, b]) for b in bands]
            ax.plot(bands, values, marker=marker, color=color, markersize=4, label=label)
        ax.set(title=DATASET_NAMES[dataset], ylim=(0, None), xticks=list(bands))
        ax.grid(axis='y', alpha=.22)
    axes[1].set_xlabel('Pre-review risk decile (low to high)')
    fig.supylabel('New supervision / original pool (%)')
    fig.suptitle('Risk coverage (' + ', '.join(map(str, seeds)) + ')')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=3, frameon=False)
    fig.savefig(OUTPUT / 'risk_coverage.png', dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyze risk deciles and quota-matched Complementary SSL')
    parser.add_argument('--seed', nargs='+', type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    archived = saved_metrics(args.seed)
    save(OUTPUT, 'strategy_gaps', list(strategy_gaps(archived)))
    coverage, risk_metrics, methods, deltas = collect(args.seed, archived)
    save(OUTPUT, 'pool_coverage', coverage)
    save(OUTPUT, 'risk_performance', risk_metrics)
    save(OUTPUT, 'methods', methods)
    save(OUTPUT, 'methods_summary', summarize(methods, ('dataset', 'split', 'method')))
    save(OUTPUT, 'complementary_delta', deltas)
    save(OUTPUT, 'complementary_summary', summarize(deltas, ('dataset', 'split')))
    coverage_figure(coverage, args.seed)
