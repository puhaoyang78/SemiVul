import argparse
import json

import numpy as np

from scripts.run_icvul import read_csv, write_csv, write_json
from scripts.run_pnu import DATASETS, FOLLOWUP, MODES, ROOT, ROUNDS, SEED
from src.evaluation import CLASSIFICATION_METRICS, evaluate, validation_threshold


THRESHOLDS = (.5, .7, .8, .9, .95)


def probabilities(path, expected):
    records = read_csv(path)
    scores = {int(record['source_row']): float(record['probability']) for record in records}
    if len(scores) != len(records) or scores.keys() != expected:
        raise ValueError(f'Score sample identities differ from the preserved pool in {path}')
    values = np.asarray([scores[i] for i in sorted(expected)])
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError(f'Invalid probabilities in {path}')
    return values


def per_class_quality(truth, scores, threshold):
    predicted = scores >= .5
    keep = np.maximum(scores, 1 - scores) >= threshold
    result = {'coverage': float(keep.mean()), 'retained': int(keep.sum())}
    for y in (0, 1):
        chosen = keep & (predicted == y)
        correct = int((chosen & (truth == y)).sum())
        count = int(chosen.sum())
        result[str(y)] = {'count': count, 'correct': correct,
                          'precision': correct / count if count else None,
                          'recall': correct / int((truth == y).sum())}
    return result


def top_precision(truth, scores, positive_mask, k):
    if not k:
        return None
    ids = np.flatnonzero(positive_mask)
    order = ids[np.argsort(-scores[ids], kind='stable')[:k]]
    return float(truth[order].mean())


def evaluate_saved(path, predictions, reference, split_sets):
    report = json.loads(path.read_text())
    records = read_csv(predictions)
    for split in ('valid', 'test'):
        items = [record for record in records if record['split'] == split]
        ids = [int(record['source_row']) for record in items]
        if len(ids) != len(split_sets[split]) or set(ids) != split_sets[split]:
            raise ValueError(f'Prediction membership mismatch in {predictions}')
        truth = [reference[i] for i in ids]
        if truth != [int(record['label']) for record in items]:
            raise ValueError(f'Prediction references disagree in {predictions}')
        scores = np.asarray([float(record['probability']) for record in items])
        if split == 'valid' and not np.isclose(validation_threshold(truth, scores), report['threshold']):
            raise ValueError(f'Threshold was not selected by the recorded validation rule in {path}')
        verified = evaluate(truth, scores, report['threshold'])
        if any(not np.isclose(verified[key], report[split][key]) for key in CLASSIFICATION_METRICS):
            raise ValueError(f'Cannot recompute the saved {split} metrics in {path}')
    return report


def trajectories(out, arm, panel, reference):
    truth = np.asarray([reference[i] for i in panel], dtype=int)
    predictions, selected = [], []
    for turn in range(1, ROUNDS + 1):
        records = read_csv(out / f'{arm}_round{turn:02d}.csv')
        if [int(r['source_row']) for r in records] != panel:
            raise ValueError(f'Different panel for {arm} round {turn}')
        predictions.append(np.asarray([float(r['probability']) for r in records]))
        selected.append(np.asarray([int(r['times_selected']) for r in records], dtype=bool))
        if not np.array_equal(predictions[-1] >= .5, [int(r['prediction']) for r in records]):
            raise ValueError(f'Invalid pseudo-label classes for {arm} round {turn}')
    predictions.append(probabilities(out / f'{arm}_post_final.csv', set(panel)))
    seen_wrong = np.zeros(len(panel), dtype=bool)
    previous_wrong = seen_wrong.copy()
    result, trace = [], []
    for turn, (scores, after, chosen) in enumerate(zip(predictions[:-1], predictions[1:], selected, strict=True), 1):
        predicted = scores >= .5
        wrong = chosen & (predicted != truth)
        earlier_support = np.where(predicted, scores, 1 - scores)
        later_support = np.where(predicted, after, 1 - after)
        corrected = wrong & ((after >= .5) == truth)
        prior_corrected = seen_wrong & (predicted == truth)
        result.append({'round': turn, 'selected': int(chosen.sum()), 'wrong': int(wrong.sum()),
                       'accuracy': float((~wrong[chosen]).mean()) if chosen.any() else None,
                       'selected_positive': int((chosen & predicted).sum()),
                       'selected_negative': int((chosen & ~predicted).sum()),
                       'repeated_wrong_any_previous': int((wrong & seen_wrong).sum()),
                       'repeated_wrong_previous_round': int((wrong & previous_wrong).sum()),
                       'previous_wrong_currently_correct': int(prior_corrected.sum()),
                       'wrong_corrected_after_update': int(corrected.sum()),
                       'wrong_confidence_before': float(earlier_support[wrong].mean()) if wrong.any() else None,
                       'old_wrong_label_confidence_after': float(later_support[wrong].mean()) if wrong.any() else None,
                       'wrong_label_confidence_change': float((later_support - earlier_support)[wrong].mean()) if wrong.any() else None})
        trace.extend((turn, panel[j], truth[j], int(predicted[j]), int(wrong[j]), int(seen_wrong[j]),
                      float(earlier_support[j]), float(later_support[j]), int(after[j] >= .5), int(corrected[j]))
                     for j in np.flatnonzero(chosen))
        seen_wrong |= wrong
        previous_wrong = wrong
    write_csv(out / f'{arm}_error_trajectories.csv',
              ('round', 'source_row', 'reference_label', 'pseudo_label', 'wrong', 'wrong_in_an_earlier_round',
               'old_label_confidence_before', 'old_label_confidence_after', 'prediction_after', 'corrected_after_update'), trace)
    return result


def analyze(dataset):
    root = ROOT / dataset / f'seed{SEED}'
    records = read_csv(root / 'reference_labels.csv')
    reference = {int(record['source_row']): int(record['label']) for record in records}
    split_sets = {split: {int(r['source_row']) for r in records if r['split'] == split} for split in ('train', 'valid', 'test')}
    full = {int(r['source_row']): int(r['label']) for r in read_csv(root / 'label10' / 'labeled.csv')}
    half = {int(r['source_row']): int(r['label']) for r in read_csv(root / 'label5' / 'labeled.csv')}
    if (not half.items() <= full.items() or not full.keys() <= split_sets['train']
            or any(reference[i] != y for i, y in full.items())):
        raise ValueError('The saved 5% and 10% annotations are not a nested subset of training')
    for percent, visible in ((5, half), (10, full)):
        out = root / f'label{percent}'
        config = json.loads((out / 'config.json').read_text())
        pool = split_sets['train'] - visible.keys()
        truth = np.asarray([reference[i] for i in sorted(pool)], dtype=int)
        if len(pool) != config['unlabeled_pool'] or not np.isclose(config['prior'], sum(visible.values()) / len(visible)):
            raise ValueError('The risk prior or pool differs from the simulated visible data')
        names = {mode: f'teacher_{mode}' for mode in MODES}
        result = {mode: evaluate_saved(out / f'{name}.json', out / f'{name}_predictions.csv', reference, split_sets)
                  for mode, name in names.items()}
        pool_scores = {mode: probabilities(out / f'{name}_pool.csv', pool) for mode, name in names.items()}
        selected = json.loads((out / 'selected_pnu.json').read_text())['mode']
        best = max(MODES[1:], key=lambda mode: (result[mode]['valid']['mcc'], result[mode]['valid']['pr_auc']))
        if selected != best:
            raise ValueError('Chosen PNU variant differs from the validation-only criterion')
        shared = min(200, *(int(np.count_nonzero(scores >= .7)) for scores in pool_scores.values()))
        pseudo = {mode: {'confidence': {str(t): per_class_quality(truth, scores, t) for t in THRESHOLDS},
                         'fixed_positive_count_at_0.7': shared,
                         'fixed_positive_accuracy': top_precision(truth, scores, scores >= .7, shared),
                         'top_risk_precision': {n: top_precision(truth, scores, np.ones_like(truth, dtype=bool), n)
                                                for n in (50, 100, 200)}} for mode, scores in pool_scores.items()}
        matched = {}
        pn_scores = pool_scores['pn']
        for mode in MODES[1:]:
            scores = pool_scores[mode]
            count = min(200, pseudo['pn']['confidence']['0.7']['1']['count'], pseudo[mode]['confidence']['0.7']['1']['count'])
            matched[mode] = {'count': count, 'pn_precision': top_precision(truth, pn_scores, pn_scores >= .7, count),
                             'pnu_precision': top_precision(truth, scores, scores >= .7, count)}
        continuations = {arm: evaluate_saved(out / f'{arm}.json', out / f'{arm}_predictions.csv', reference, split_sets)
                         for arm in FOLLOWUP}
        panel = [int(r['source_row']) for r in read_csv(out / 'pn_ssl_round01.csv')]
        if len(panel) != config['panel_size'] or not set(panel) <= pool or panel != sorted(set(panel)):
            raise ValueError('Invalid fixed SSL panel')
        traces = {arm: trajectories(out, arm, panel, reference) for arm in ('pn_ssl', 'pnu_ssl')}
        if [r['selected'] for r in traces['pn_ssl']] != [r['selected'] for r in traces['pnu_ssl']]:
            raise ValueError('Actual SSL pseudo-label budgets differ')
        write_json(out / 'analysis.json', {'teachers': result, 'selected_pnu': selected,
                                          'pool_reference_positive_rate': float(truth.mean()),
                                          'pseudo_diagnostics': pseudo, 'matched_positive_vs_pn': matched,
                                          'followup': continuations, 'rounds': traces})
        print(dataset, percent, 'verified results, validation selection and SSL trajectories', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Verify PNU results and diagnose pseudo-labels after training')
    parser.add_argument('datasets', nargs='+', choices=DATASETS)
    for dataset in parser.parse_args().datasets:
        analyze(dataset)
