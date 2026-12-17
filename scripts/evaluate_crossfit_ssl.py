"""Evaluate saved SemiVul models with validation-selected stages and thresholds."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.crossfit_ssl_data import metrics
from scripts.run_baseline_benchmarks import load_model
from scripts.run_crossfit_probe import ROOT as PROBES, fit_head
from scripts.run_crossfit_ssl import RISK, ROOT
from scripts.run_icvul import read_csv, write_csv, write_json
from scripts.run_label_reuse_probe import ROOT as REUSE, load_features
from scripts.run_pnu import DATASETS, ROOT as PN, original_data
from scripts.run_pnu_representation import read
from src.evaluation import CLASSIFICATION_METRICS
from src.model import predict, tokenize
from src.pnu import sample_schedule


DISTILL_ARMS = tuple(f'A{i}' for i in range(9))
ARMS = (*DISTILL_ARMS, *RISK)
METRICS = (*CLASSIFICATION_METRICS, 'brier', 'mean_probability')


def archived_scores(path, rows, splits):
    records = read_csv(path)
    scores = {}
    for part in ('valid', 'test'):
        subset = [r for r in records if r['split'] == part]
        expected = [(rows[i].source_row, rows[i].label) for i in splits[part]]
        if [(int(r['source_row']), int(r['label'])) for r in subset] != expected:
            raise ValueError(f'{part} rows differ in {path}')
        scores[part] = np.asarray([float(r['probability']) for r in subset])
    return scores


def checked_probe_scores(dataset, arms, rows, splits, nested, tokenizer, inputs, device):
    probe = PROBES / dataset
    cfg_full = read(probe / 'config.json')
    cfg = cfg_full['fold_training']
    a, ten = nested[5], nested[10]
    b = {i: y for i, y in ten.items() if i not in a}
    valid, test = splits['valid'], splits['test']
    positions = sorted(ten.keys() | set(valid) | set(test))
    saved = read_csv(probe / 'validation_predictions.csv')
    if [(int(r['source_row']), int(r['label'])) for r in saved] != [(rows[i].source_row, rows[i].label) for i in valid]:
        raise ValueError(f'Validation probe rows differ for {dataset}')

    result = {}
    if 'A0' in arms:
        path = PN / dataset / 'seed42/label10/teacher_pn_predictions.csv'
        p = archived_scores(path, rows, splits)
        np.testing.assert_array_equal(p['valid'], [float(row['supervised_10_overall']) for row in saved])
        result['A0'] = (p['test'], str(path))
    if not set(arms) & {'A1', 'A2', 'A3'}:
        return result

    previous = REUSE / dataset
    cached = read(previous / 'config.json')['cls_archives']
    out = ROOT / dataset / 'distill'
    original_panel = sorted(a.keys() | set(valid) | set(test))
    encoders = cfg_full['encoders']
    if 'A1' in arms:
        pool = sorted(set(splits['train']) - a.keys())
        previous_draws = sample_schedule(pool, 16, cfg['steps'], cfg['seed'] + 2).ravel()
        panel = sorted(set(original_panel) | set(previous_draws))
        missing = sorted((ten.keys() | set(valid)) - set(panel))
        archives = [(Path(cached['E0']), panel), (previous / 'E0_missing_cls.npz', missing)]
        x, _ = load_features(archives, positions, out / 'E0_test_cls.npz', encoders['E0'],
                             tokenizer, inputs, cfg, device)
        (v, p), _ = fit_head('A1 probe replay', tokenizer, inputs, ten, x, [(valid, x), (test, x)],
                             cfg_full['pooled_training'], device)
        np.testing.assert_array_equal(v, [float(row['frozen_10_overall']) for row in saved])
        result['A1'] = (p, 'frozen-head replay, exact validation probabilities')
        del x
    if set(arms) & {'A2', 'A3'}:
        panel = sorted(ten.keys() | set(valid))
        source = {r.source_row: i for i, r in enumerate(rows)}
        anchors = [source[i] for i in cfg_full['anchor_source_rows']]
        archives = [[(Path(cached['EA']), original_panel), (previous / 'EA_missing_cls.npz', sorted(b))],
                    [(probe / 'eb_cls.npz', sorted(set(panel) | set(anchors)))]]
        features = [load_features(files, positions, out / f'{key}_test_cls.npz', encoders[key],
                                  tokenizer, inputs, cfg, device)[0]
                    for key, files in zip(('EA', 'EB'), archives, strict=True)]
        if 'A2' in arms:
            probabilities = []
            for name, visible, x in zip(('EA', 'EB'), (b, a), features, strict=True):
                (v, p), _ = fit_head(f'A2 {name} probe replay', tokenizer, inputs, visible, x,
                                     [(valid, x), (test, x)], cfg, device)
                np.testing.assert_array_equal(v, [float(r[f'cross_ensemble_{name}']) for r in saved])
                probabilities.append(p)
            result['A2'] = (np.mean(probabilities, axis=0), 'frozen-head replay, exact per-branch validation probabilities')
        if 'A3' in arms:
            head_path = out / 'pooled_teacher/head.pt'
            model = load_model(cfg['model'], device)
            model.classifier.load_state_dict(torch.load(head_path, map_location='cpu', weights_only=True))
            probabilities = []
            for name, x in zip(('EA', 'EB'), features, strict=True):
                v, p = [predict(model, tokenizer, inputs, ids, cfg['eval_batch_size'], device, cfg['bf16'], cls_features=x)
                        for ids in (valid, test)]
                np.testing.assert_array_equal(v, [float(r[f'pooled_cls_{name}']) for r in saved])
                probabilities.append(p)
            result['A3'] = (np.mean(probabilities, axis=0), str(head_path))
    return result


def evaluate_crossfit(dataset, arms, device):
    base = ROOT / dataset
    directories = {a: base / ('distill' if a.startswith('A') else 'risk') / a for a in arms}
    runs = {a: read(directory / 'final.json') for a, directory in directories.items()}
    pending = [a for a in arms if not (directories[a] / 'test.json').is_file()]
    if not pending:
        return
    rows, splits, nested = original_data(dataset)
    test = splits['test']
    truth = np.asarray([rows[i].label for i in test])
    probe_arms = set(pending) & set(DISTILL_ARMS[:4])
    ids = sorted(set(test) | set(splits['valid']) | nested[10].keys()) if probe_arms else test
    cfg = read(PROBES / dataset / 'config.json')['fold_training']
    if cfg['bf16'] and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
        raise ValueError('Evaluation requires BF16-capable CUDA as used for validation')
    tokenizer, tokens = tokenize([rows[i] for i in ids], cfg['model'], cfg['max_length'])
    inputs = dict(zip(ids, tokens, strict=True))
    probes = checked_probe_scores(dataset, probe_arms, rows, splits, nested, tokenizer, inputs, device) if probe_arms else {}
    for arm in pending:
        run, directory = runs[arm], directories[arm]
        phases, done = {}, {}
        for stage in ('selected', 'last'):
            valid = run[stage]
            step = valid.get('step')
            path = directory / f'update_{step}' if step is not None else directory / 'model'
            if arm in probes:
                p, source = probes[arm]
            else:
                source = str(path)
                if read(path / 'decision.json')['threshold'] != valid['threshold']:
                    raise ValueError(f'Validation threshold differs in {path}')
                if path not in done:
                    model = load_model(path, device)
                    done[path] = predict(model, tokenizer, inputs, test, cfg['eval_batch_size'], device, cfg['bf16'])
                    del model
                p = done[path]
            phases[stage] = dict(step=step, training_percent=valid.get('training_percent'), source=source,
                                 **metrics(truth, p, valid['threshold']))
        write_json(directory / 'test.json', dict(dataset=dataset, arm=arm, n=len(test), positives=int(truth.sum()), **phases))
        print(dataset, arm, 'test PR-AUC', *(round(p['pr_auc'], 6) for p in phases.values()), flush=True)


def historical_tests():
    formal = [r for r in read_csv(Path('results/formal/runs.csv')) if r['percent'] == '10']
    output = []
    for dataset in DATASETS:
        rows, splits, labels = original_data(dataset)
        y = np.asarray([rows[i].label for i in splits['test']])
        suffix = Path(dataset) / 'seed42'
        unified = Path('results/baseline_reproduction/unified') / suffix
        seen = {rows[i].source_row: label for i, label in labels[10].items()}
        pilot = Path('results/formal') / suffix / 'label10/pilot/anchors.csv'
        for path, expected in ((unified / 'label10/labeled.csv', seen), (pilot, {i: 1 for i, v in seen.items() if v == 1})):
            recorded = read_csv(path)
            if len(recorded) != len(expected) or {int(r['source_row']): int(r['label']) for r in recorded} != expected:
                raise ValueError(f'Formal baseline label IDs differ in {path}')
        for record in (r for r in formal if r['dataset'] == dataset):
            info = dict(dataset=dataset, method=record['method'], percent=10, protocol='formal CodeBERT',
                        positive=record['positive'], negative=record['negative'], status=record['status'],
                        updates=record['updates'], n=len(y), positives=int(y.sum()), source=record['predictions'])
            if info['source']:
                p = archived_scores(Path(info['source']), rows, splits)
                info.update(metrics(y, p['test'], float(record['threshold'])))
            else:
                info['source'] = record['config']
            output.append(info)
        if any(r['dataset'] == dataset and r['method'] == 'SSVD' and not r['predictions'] for r in formal):
            source = unified / 'label10/ssvd_predictions.csv'
            p = archived_scores(source, rows, splits)
            threshold = read(unified / 'label10/ssvd.json')['threshold']
            positive = sum(labels[10].values())
            output.append(dict(dataset=dataset, method='SSVD', percent=10, protocol='historical short CodeBERT',
                               status='teacher retained', positive=positive, negative=len(labels[10]) - positive,
                               n=len(y), positives=int(y.sum()), source=str(source),
                               **metrics(y, p['test'], threshold)))
        archive = Path('results')
        for percent in (5, 10, 100):
            label = f'label{percent}'
            candidates = []
            if percent != 100:
                cold = PN / suffix / label
                mode = read(cold / 'selected_pnu.json')['mode']
                cfg = read(cold / 'config.json')
                candidates.extend((method, cold / tag, 'CodeBERT', cfg['steps']) for method, tag in
                                  (('PN', 'teacher_pn'), ('PNU', 'teacher_' + mode)))
            if percent == 5:
                stage = archive / 'mlm_pnu' / suffix / label / 'staged/pnu_original_steps'
                cfg = read(stage / 'config.json')['classification']
                candidates.extend([
                    ('MLM → PN', archive / 'pnu_representation' / suffix / label / 'mlm5_full_pn', 'five-epoch full MLM', cfg['steps']),
                    ('MLM → PNU', stage / 'pnu', 'five-epoch full MLM', cfg['steps']),
                ])
                comparison = archive / 'mlm_pnu' / dataset
                for item in read_csv(comparison / 'metrics.csv'):
                    if item['split'] == 'test':
                        path = comparison / 'seed42/label5' / item['arm'] / 'final'
                        candidates.append(('MLM/PNU ' + item['arm'], path, 'five-epoch extended schedule', int(item['updates'])))
            else:
                loc = archive / 'pnu_representativeness' / suffix / label
                cfg = read(loc / 'config.json')
                tags = (('MLM → PN', 'pn'), ('MLM → PNU', 'pnu')) if percent == 10 else (('MLM → Full', 'full'),)
                candidates.extend((method, loc / tag, 'all-train MLM 1000 updates', cfg['steps'])
                                  for method, tag in tags)
                if percent == 100:
                    candidates.append(('Full Supervised', unified / 'full', 'CodeBERT', read(unified / 'full_config.json')['steps']))
            positive = sum(labels[percent].values()) if percent in labels else sum(rows[i].label for i in splits['train'])
            labeled_n = len(labels[percent]) if percent in labels else len(splits['train'])
            for method, path, protocol, steps in candidates:
                source = path.with_name(path.name + '_predictions.csv')
                p = archived_scores(source, rows, splits)
                threshold = read(path.with_suffix('.json'))['threshold']
                output.append(dict(dataset=dataset, method=method, percent=percent, protocol=protocol, status='archived',
                                   positive=positive, negative=labeled_n - positive, updates=steps,
                                   n=len(y), positives=int(y.sum()), source=str(source),
                                   **metrics(y, p['test'], threshold)))
    fields = ('dataset', 'method', 'percent', 'protocol', 'status', 'positive', 'negative', 'updates',
              'n', 'positives', 'threshold', *METRICS, 'source')
    write_csv(ROOT / 'historical_test.csv', fields, ((r.get(k) for k in fields) for r in output), lineterminator='\n')


def summarize_tests():
    fields = ('dataset', 'arm', 'stage', 'training_percent', 'step', 'n', 'positives', 'threshold', *METRICS, 'source')
    rows = []
    for dataset in DATASETS:
        for arm in ARMS:
            directory = ROOT / dataset / ('distill' if arm.startswith('A') else 'risk') / arm
            info = read(directory / 'test.json')
            valid = read(directory / 'final.json')
            if (info['dataset'], info['arm']) != (dataset, arm):
                raise ValueError(f'Mismatched test result for {dataset}/{arm}')
            for stage in ('selected', 'last'):
                phase = info[stage]
                if any(phase[k] != valid[stage].get(k) for k in ('step', 'training_percent', 'threshold')):
                    raise ValueError(f'Test selection differs from validation for {dataset}/{arm}/{stage}')
                rows.append(dict(dataset=dataset, arm=arm, stage=stage, n=info['n'], positives=info['positives'], **phase))
    write_csv(ROOT / 'test_metrics.csv', fields, ((r[k] for k in fields) for r in rows), lineterminator='\n')
    print(f'Verified {len(rows)} held-out test entries on archived stages and thresholds', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('crossfit', 'history', 'summary'))
    parser.add_argument('datasets', nargs='*', metavar='dataset')
    parser.add_argument('--arms', nargs='+', choices=ARMS)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if not set(args.datasets) <= set(DATASETS):
        parser.error(f"datasets must come from {', '.join(DATASETS)}")
    if args.mode == 'history':
        historical_tests()
    elif args.mode == 'summary':
        summarize_tests()
    else:
        for dataset in args.datasets or DATASETS:
            evaluate_crossfit(dataset, args.arms or ARMS, torch.device(args.device))
