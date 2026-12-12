"""Verify nested budgets, student activation, paired probes and saved predictions."""
import argparse
from collections import Counter

import numpy as np

from scripts.analyze_factorial import read_json, reveal_unique_test
from scripts.analyze_pnu_balance import KEYS
from scripts.analyze_pnu_tapt import prediction_metrics
from scripts.run_baseline_benchmarks import ARMS, OUTPUT, completed
from scripts.run_icvul import read_csv, write_json
from scripts.run_pnu import ROOT as RUNS
from scripts.run_pnu_regions import DATASETS, DRAWS, BASE, ROOT, SEED
from src.evaluation import budgeted_ranking


def visible(path):
    items = read_csv(path)
    result = {int(r['source_row']):int(r['label']) for r in items}
    if len(items) != len(result):
        raise ValueError(f'Duplicate label in {path}')
    return result


def baseline_protocol(folder, mlm, old):
    five = visible(folder/'labeled.csv')
    ten = visible(mlm/'label10/labeled.csv')
    anchors = visible(folder/'pilot_labeled.csv')
    if (five != visible(old/'label5/labeled.csv') or ten != visible(old/'label10/labeled.csv')
            or not five.items() <= ten.items() or anchors != {i:y for i, y in five.items() if y}
            or five != visible(mlm/'label5/random/labeled.csv')):
        raise ValueError('Labeled split or positive anchors mismatch')
    cfg = read_json(folder/'config.json')
    if not all(completed(folder, key) for key in ARMS):
        raise ValueError(f'Incomplete 5% run in {folder}')
    updates, selections, promoted, predictions = [], [], [], []
    parent = folder/'ssvd_teacher'
    for i in range(1, cfg['rounds']+1):
        stage = folder/f'ssvd_round{i:02d}'
        meta = read_json(stage.with_suffix('.json'))
        panel = read_csv(stage.with_suffix('.csv'))
        if set(five).intersection(int(r['source_row']) for r in panel) or str(parent) != meta['parent']:
            raise ValueError('Invalid candidate pool or teacher')
        predictions.append(Counter(r['prediction'] for r in panel))
        selections.append(sum(int(r['times_selected']) for r in panel))
        updates.append(meta['updates'])
        if meta['promoted']:
            promoted.append(i)
            parent = stage
    if read_json(folder/'ssvd_checkpoint.json')['path'] != str(parent):
        raise ValueError('Selected SSVD model differs')
    if (not any(updates) and
            (folder/'ssvd_predictions.csv').read_bytes() != (folder/'ssvd_teacher_predictions.csv').read_bytes()):
        raise ValueError('SSVD without student updates differs from teacher')
    return dict(visible_5=Counter(five.values()), visible_pilot={1:len(anchors), 0:0}, visible_10=Counter(ten.values()),
                visible_full=read_json(mlm/'label100/config.json')['visible_labels'],
                branch_10=read_json(mlm/'label10/config.json')['pnu_mode'],
                ssvd_predictions=predictions, ssvd_draws=selections,
                ssvd_updates=updates, ssvd_promoted=promoted, ssvd_final=parent.name)


def verify_probes(out, diagnosis):
    sensitivity = {}
    for stage, summary in diagnosis['stages'].items():
        sensitivity[stage] = {}
        data = read_csv(out/f'{stage}_gradients.csv')
        for arm in summary:
            rows = [r for r in data if r['arm'] == arm]
            if [int(r['draw']) for r in rows] != list(range(1, DRAWS+1)):
                raise ValueError('Missing paired draws')
            for field in ('mae', 'cos', 'relative_mse', 'positive_norm', 'residual_norm'):
                np.testing.assert_allclose(np.mean([float(r[field]) for r in rows]), summary[arm][field])
            numerator = sum(float(r['error_norm'])**2 for r in rows)
            denominator = sum(float(r['oracle_norm'])**2 for r in rows)
            sensitivity[stage][arm] = dict(ratio_of_sums=numerator/denominator,
                median_relative_mse=float(np.median([float(r['relative_mse']) for r in rows])))
        glob, local = [[r for r in data if r['arm'] == k] for k in ('stratified', 'local')]
        for a, b in zip(glob, local, strict=True):
            for key in ('positives', 'raw_error', 'oracle_norm', 'positive_risk', 'available_mass'):
                assert a[key] == b[key]
            assert float(b['error'])+1e-7 >= float(a['error'])
        sensitivity[stage]['paired'] = dict(
            changed=sum(a['active'] != b['active'] for a, b in zip(glob, local, strict=True)),
            both_better=sum(float(b['cos']) > float(a['cos']) and float(b['relative_mse']) < float(a['relative_mse'])
                            for a, b in zip(glob, local, strict=True)))
    return sensitivity


def analyze(dataset):
    prefix = f'{dataset}/seed{SEED}'
    out = ROOT/prefix/'label5'
    methods = OUTPUT/prefix/'label5'
    mlm = BASE/prefix
    protocol = baseline_protocol(methods, mlm, RUNS/prefix)
    diagnosis = read_json(out/'diagnosis.json')
    sensitivity = verify_probes(out, diagnosis)
    paths = {key:(methods, key) for key in ARMS}
    paths['ssvd_teacher'] = (methods, 'ssvd_teacher')
    paths.update({f'mlm5_{k}':(mlm/'label5/random', k) for k in ('pn', 'pnu')})
    paths.update({f'mlm10_{k}':(mlm/'label10', k) for k in ('pn', 'pnu')})
    paths['mlm_full'] = (mlm/'label100', 'full')
    metrics = prediction_metrics(dataset, paths)
    unique = reveal_unique_test() if dataset == 'reveal' else None
    views = ('valid', 'test', 'test_unique') if unique else ('valid', 'test')
    for model, (folder, key) in paths.items():
        pred = read_csv(folder/f'{key}_predictions.csv')
        for view in views:
            split = 'test' if view == 'test_unique' else view
            rows = [r for r in pred if r['split'] == split and
                    (view != 'test_unique' or int(r['source_row']) in unique)]
            y = np.array([int(r['label']) for r in rows])
            scores = np.array([float(r['probability']) for r in rows])
            ranking = budgeted_ranking(y, scores)
            metrics[model][view].update(recall_1pct=ranking['roc_recall_100bp'],
                                        hits_100=ranking['top_100_recall']*y.sum())
    comparisons = [('mlm5_pnu', 'mlm5_pn'), ('mlm10_pnu', 'mlm10_pn')]
    deltas = {v:{a+'-'+b:{k:metrics[a][v][k]-metrics[b][v][k] for k in KEYS}
                 for a, b in comparisons} for v in views}
    write_json(out/'report.json', dict(protocol=protocol, metrics=metrics, deltas=deltas,
                                       gradient_sensitivity=sensitivity))
    print(dataset, protocol, len(paths), 'verified', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=DATASETS)
    for dataset in parser.parse_args().datasets:
        analyze(dataset)
