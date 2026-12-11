import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoModel

from scripts.run_baseline_benchmarks import load_model
from scripts.run_icvul import CODEBERT, read_csv, write_json
from scripts.run_pnu import DATASETS, ROOT, ROUNDS, SEED, original_data
from src.evaluation import budgeted_ranking, evaluate, fpr_threshold, operating_point, validation_threshold
from src.model import embed, tokenize


OUTPUT = Path('results/pnu_research')
FULL = Path('results/baseline_reproduction/unified')
RATIOS = (5, 10)


def read(path):
    return json.loads(path.read_text())


def read_predictions(path, reference):
    records = read_csv(path)
    result = {}
    for split in ('valid', 'test'):
        subset = [r for r in records if r['split'] == split]
        by_id = {int(r['source_row']): (int(r['label']), float(r['probability'])) for r in subset}
        expected = reference[split]
        if (by_id.keys() != expected.keys() or len(by_id) != len(subset)
                or any(by_id[i][0] != y for i, y in expected.items())):
            raise ValueError(f'Prediction membership differs from the preserved split in {path}')
        values = np.asarray([by_id[i][1] for i in expected])
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError(f'Invalid probabilities in {path}')
        result[split] = values
    return result


def evaluate_archive(path, scores, labels):
    report = read(path)
    threshold, low = report['threshold'], report['low_fpr_threshold']
    if not np.isclose(threshold, validation_threshold(labels['valid'], scores['valid'])):
        raise ValueError(f'Invalid validation threshold in {path}')
    if low != fpr_threshold(labels['valid'], scores['valid'], 100):
        raise ValueError(f'Invalid validation low-FPR threshold in {path}')
    test, truth = scores['test'], labels['test']
    result = evaluate(truth, test, threshold)
    if any(not np.isclose(result[k], report['test'][k]) for k in ('mcc', 'f1', 'pr_auc', 'roc_auc')):
        raise ValueError(f'Recomputed metrics differ from {path}')
    pred = test >= threshold
    return {**result, **budgeted_ranking(truth, test), 'threshold': threshold, 'low_fpr_threshold': low,
            'test_at_validation_1pct_fpr': operating_point(truth, test, low),
            'average_precision': float(average_precision_score(truth, test)),
            'positive_bce': float(-np.log(np.maximum(test[truth], 1e-15)).mean()),
            'negative_bce': float(-np.log(np.maximum(1 - test[~truth], 1e-15)).mean())}, pred


def paired_errors(truth, before, after):
    a, b = before == truth, after == truth
    return {name: {'before_wrong': int((mask & ~a).sum()), 'after_wrong': int((mask & ~b).sum()),
                   'corrected': int((mask & ~a & b).sum()), 'new_wrong': int((mask & a & ~b).sum()),
                   'persistent': int((mask & ~a & ~b).sum())}
            for name, mask in (('positive', truth), ('negative', ~truth))}


def pseudo_audit(archive, reference, visible, arm):
    pool = reference['train'].keys() - visible
    counts, distinct = [], {0: set(), 1: set()}
    panel = None
    for r in range(1, ROUNDS + 1):
        records = read_csv(archive / f'{arm}_round{r:02d}.csv')
        ids = {int(v['source_row']) for v in records}
        if len(ids) != len(records) or not ids <= pool or (panel is not None and ids != panel):
            raise ValueError(f'Changed pseudo-label panel for {archive} {arm}')
        panel = ids
        chosen = {int(v['source_row']): int(v['prediction']) for v in records if int(v['times_selected'])}
        counts.append({str(y): {'n': sum(y == p for p in chosen.values()),
                                'correct': sum(p == y == reference['train'][i] for i, p in chosen.items())}
                       for y in (0, 1)})
        for i, y in chosen.items():
            distinct[y].add(i)
    result = {str(y): {'exposures': sum(r[str(y)]['n'] for r in counts),
                       'correct': sum(r[str(y)]['correct'] for r in counts),
                       'unique_ids': len(distinct[y]),
                       'unique_correct': sum(reference['train'][i] == y for i in distinct[y])}
              for y in (0, 1)}
    return {'rounds': counts, 'by_class': result, 'pool_size': len(pool),
            'panel_size': len(panel), 'panel_positives': sum(reference['train'][i] for i in panel),
            'pool_positives': sum(reference['train'][i] for i in pool)}


def correlations(rows, pairs):
    def coefficient(x, y):
        if len(set(x)) < 2 or len(set(y)) < 2:
            return None
        return float(spearmanr(x, y).statistic)

    xs = ('teacher_pr_auc', 'teacher_mcc', 'pool_ap_positive', 'pseudo_accuracy', 'pseudo_positive_precision',
          'pseudo_positive_hits')
    ys = ('student_pr_auc', 'student_mcc', 'gain_pr_auc', 'gain_mcc')
    results = {}
    for x in xs:
        results[x] = {}
        for y in ys:
            available = [r for r in rows if r[x] is not None]
            results[x][y] = {'n': len(available), 'rho': coefficient([r[x] for r in available], [r[y] for r in available])}
    relative = {x: {y: coefficient([a[x] - b[x] for a, b in pairs], [a[y] - b[y] for a, b in pairs])
                    for y in ys} for x in xs if x != 'pseudo_positive_precision'}
    return {'arms_pooled': results, 'pnu_minus_pn_within_condition': relative}


def predictions(datasets):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    conditions, rows, pairs = {}, [], []
    for dataset in datasets:
        base = ROOT / dataset / f'seed{SEED}'
        full = FULL / dataset / f'seed{SEED}'
        ref = {split: {} for split in ('train', 'valid', 'test')}
        for r in read_csv(base / 'reference_labels.csv'):
            ref[r['split']][int(r['source_row'])] = int(r['label'])
        truth = {k: np.asarray(list(v.values()), dtype=bool) for k, v in ref.items() if k != 'train'}
        full_result, full_preds = evaluate_archive(full / 'full.json', read_predictions(full / 'full_predictions.csv', ref), truth)
        for ratio in RATIOS:
            suffix = Path(dataset) / f'seed{SEED}' / f'label{ratio}'
            path = ROOT / suffix
            selected = read(path / 'selected_pnu.json')['mode']
            configs = {'full': read(full / 'full_config.json'), 'pnu': read(path / 'config.json')}
            methods = {k: path / k for k in ('teacher_pn', f'teacher_{selected}', 'pn_continue', 'pnu_continue', 'pn_ssl', 'pnu_ssl')}
            methods['joint'] = Path('results/pnu_joint') / suffix / 'pnu_joint'
            positive = read(Path('results/pnu_positive') / suffix / 'analysis.json')
            for method in ('ssl_topk', 'complementary'):
                pred_path = Path(positive['predictions'][method])
                methods[method] = pred_path.with_name(pred_path.name.removesuffix('_predictions.csv'))
            diag = read(Path('results/pnu_diagnostics') / dataset / f'label{ratio}' / 'diagnostics.json')
            metrics, classifications = {'full': full_result}, {'full': full_preds}
            for name, stem in methods.items():
                f = stem.parent / f'{stem.name}_predictions.csv'
                metrics[name], classifications[name] = evaluate_archive(stem.with_suffix('.json'), read_predictions(f, ref), truth)
            visible = {int(v['source_row']) for v in read_csv(path / 'labeled.csv')}
            pseudos = {arm: pseudo_audit(path, ref, visible, arm) for arm in ('pn_ssl', 'pnu_ssl')}
            case = {'selected_mode': selected, 'n_test': len(truth['test']), 'test_positives': int(truth['test'].sum()),
                    'metrics': metrics, 'pseudo': pseudos,
                    'full_budget': {k: configs['full'][k] for k in ('batch_size', 'steps')},
                    'low_budget': {k: configs['pnu'][k] for k in ('batch_size', 'steps', 'rounds', 'followup_steps')},
                    'error_transitions': {name: paired_errors(truth['test'], classifications[a], classifications[b])
                                          for name, a, b in [('pnu_to_ssl', f'teacher_{selected}', 'pnu_ssl'),
                                                             ('pnu_continue_to_ssl', 'pnu_continue', 'pnu_ssl'),
                                                             ('pnu_ssl_to_full', 'pnu_ssl', 'full')]}}
            conditions[f'{dataset}/{ratio}'] = case
            pair = []
            for arm, teacher, continuation, mode in [('pnu_ssl', f'teacher_{selected}', 'pnu_continue', selected),
                                                       ('pn_ssl', 'teacher_pn', 'pn_continue', 'pn')]:
                v = pseudos[arm]['by_class']
                x = {'case': f'{dataset}/{ratio}', 'arm': arm, 'teacher_pr_auc': metrics[teacher]['pr_auc'],
                     'teacher_mcc': metrics[teacher]['mcc'], 'pool_ap_positive': diag['teachers'][mode]['scores']['ap_positive'],
                     'pseudo_accuracy': sum(a['correct'] for a in v.values()) / sum(a['exposures'] for a in v.values()),
                     'pseudo_positive_precision': v['1']['correct'] / v['1']['exposures'] if v['1']['exposures'] else None,
                     'pseudo_positive_hits': v['1']['correct'], 'student_pr_auc': metrics[arm]['pr_auc'],
                     'student_mcc': metrics[arm]['mcc'], 'gain_pr_auc': metrics[arm]['pr_auc'] - metrics[continuation]['pr_auc'],
                     'gain_mcc': metrics[arm]['mcc'] - metrics[continuation]['mcc']}
                pair.append(x)
                rows.append(x)
            pairs.append(pair)
            print(dataset, ratio, 'aligned tests, full reference and pseudo-label trajectories verified', flush=True)
    name = 'prediction_audit' if set(datasets) == set(DATASETS) else 'prediction_audit_' + '_'.join(datasets)
    write_json(OUTPUT / f'{name}.json', {'conditions': conditions, 'branch_rows': rows,
                                        'correlations': correlations(rows, pairs)})


def labeled_probe(features, query_y, support_y):
    queries, support = features[:len(query_y)], features[len(query_y):]
    center = support.mean(axis=0)

    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

    queries, support = unit(queries - center), unit(support - center)
    pos, neg = support[support_y], support[~support_y]
    nearest = (queries @ pos.T).max(axis=1) - (queries @ neg.T).max(axis=1)
    centroid = queries @ (unit(pos.mean(axis=0)) - unit(neg.mean(axis=0)))
    return {'nearest_margin_roc_auc': float(roc_auc_score(query_y, nearest)),
            'centroid_margin_roc_auc': float(roc_auc_score(query_y, centroid))}


def probe(dataset, device):
    out = OUTPUT / 'representation'
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'{dataset}.json'
    if path.is_file():
        return
    rows, splits, labeled = original_data(dataset)
    rng = np.random.default_rng(SEED + 218)
    query, supports = [], {}
    for label in (0, 1):
        eligible = [i for i in splits['test'] if rows[i].label == label]
        query.extend(sorted(rng.choice(eligible, min(256, len(eligible)), replace=False).tolist()))
    for ratio in RATIOS:
        supports[ratio] = []
        for label in (0, 1):
            eligible = [i for i, y in labeled[ratio].items() if y == label]
            supports[ratio].extend(sorted(rng.choice(eligible, min(128, len(eligible)), replace=False).tolist()))
    probe_rows = sorted(set(query).union(*supports.values()))
    indexes = {i: j for j, i in enumerate(probe_rows)}
    y = np.array([rows[i].label == 1 for i in query])
    tokenizer, inputs = tokenize([rows[i] for i in probe_rows], CODEBERT, 512)
    uses_bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    base = ROOT / dataset / f'seed{SEED}'
    full = FULL / dataset / f'seed{SEED}' / 'full'
    plan = [(base / f'label{ratio}', ratio) for ratio in RATIOS]
    results = {}
    checkpoints = {base: {'pretrained': CODEBERT, 'full': full}}
    for archive, ratio in plan:
        selected = read(archive / 'selected_pnu.json')['mode']
        checkpoints[archive] = {
            'pn_teacher': archive / 'teacher_pn',
            'pnu_teacher': archive / f'teacher_{selected}',
            'pnu_continue': archive / f'pnu_continue_round{ROUNDS:02d}',
            'pnu_ssl': archive / f'pnu_ssl_round{ROUNDS:02d}',
        }
        results[str(ratio)] = {'support_ids': [rows[i].source_row for i in supports[ratio]], 'models': {}}
    report = {'query_source_rows': [rows[i].source_row for i in query], 'query_positive': int(y.sum()),
              'query_negative': int((~y).sum()), 'bf16': uses_bf16, 'results': results}
    for archive, models in checkpoints.items():
        ratios = [int(archive.name[5:])] if archive != base else RATIOS
        ids = sorted(set(query).union(*(supports[r] for r in ratios)))
        feature_idx = {i: j for j, i in enumerate(ids)}
        for name, checkpoint in models.items():
            model = (AutoModel.from_pretrained(checkpoint, local_files_only=True).to(device)
                     if name == 'pretrained' else load_model(checkpoint, device).roberta)
            features = embed(model, tokenizer, inputs, [indexes[i] for i in ids], 128, device, uses_bf16)
            del model
            for r in ratios:
                support = supports[r]
                f = features[[feature_idx[i] for i in query + support]]
                s = np.array([rows[i].label == 1 for i in support])
                result = labeled_probe(f, y, s)
                if name != 'pretrained':
                    stem = checkpoint.name if name.endswith('teacher') or name == 'full' else name
                    predictions = checkpoint.parent / f'{stem}_predictions.csv'
                    scores = {int(v['source_row']): float(v['probability']) for v in read_csv(predictions)
                              if v['split'] == 'test'}
                    result['head_roc_auc'] = float(roc_auc_score(y, [scores[rows[i].source_row] for i in query]))
                results[str(r)]['models'][name] = result
            print(dataset, archive.name, name, 'read-only representation probe complete', flush=True)
    write_json(path, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Read-only PNU checkpoint and archival prediction diagnostics')
    parser.add_argument('datasets', nargs='+', choices=DATASETS)
    parser.add_argument('--probe', action='store_true', help='Run the read-only checkpoint representation probe')
    parser.add_argument('--device', default='cuda:0')
    a = parser.parse_args()
    if a.probe:
        for d in a.datasets:
            probe(d, torch.device(a.device))
    else:
        predictions(a.datasets)
