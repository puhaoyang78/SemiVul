"""Evaluate fitted group rules and distilled CodeBERT checkpoints without test selection."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from scipy.stats import spearmanr

from scripts.crossfit_ssl_data import metrics
from scripts.run_baseline_benchmarks import load_model
from scripts.run_crossfit_calibration import ROOT, TEACHERS
from scripts.run_crossfit_ssl import CORRECTION_ARMS, DATASETS, ROOT as SOURCE
from scripts.run_icvul import read_csv, write_csv, write_json
from scripts.run_pnu import original_data
from scripts.run_pnu_representation import read
from src.crossfit_calibration import calibrated_probability, group_ids
from src.model import predict, tokenize

METRICS = ('pr_auc', 'roc_auc', 'mcc', 'f1', 'precision', 'recall', 'brier')
CSV_FIELDS = ('dataset', 'arm', 'split', 'stage', 'step', 'n', 'positives', 'threshold', *METRICS, 'source')


def bias_diagnostics(split, arm, stage, rule, scores, truth, before, after):
    output = []
    for teacher, risk in rule['risks'].items():
        assignments = group_ids(scores[teacher], risk['boundaries'])
        for group, (support, error, target) in enumerate(zip(risk['support'], risk['error'], risk['target'], strict=True)):
            mask = assignments == group
            if not mask.any():
                continue
            residual = float((truth[mask] - scores[teacher][mask]).mean())
            output.append(dict(split=split, arm=arm, stage=stage, teacher=teacher, group=group+1, n=int(mask.sum()),
                               oof_support=support, oof_error=error, observed_error=residual,
                               transfer_gap=None if error is None else residual-error, target=target,
                               prevalence=float(truth[mask].mean()), teacher_mean=float(scores[teacher][mask].mean()),
                               before=float(before[mask].mean()), after=float(after[mask].mean())))
    return output


def ranking_change(arm, split, stage, before, after, corrected):
    return dict(arm=arm, split=split, stage=stage, spearman=float(spearmanr(before, after).statistic),
                mean_absolute_change=float(np.abs(before - after).mean()),
                spearman_to_corrected=float(spearmanr(corrected, after).statistic),
                mean_absolute_change_to_corrected=float(np.abs(corrected - after).mean()))


def evaluate(dataset, device):
    out = ROOT / dataset
    origin = SOURCE / dataset
    cfg = read(out / 'config.json')
    if cfg['bf16'] and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
        raise ValueError('Archived validation and test inference use BF16-capable CUDA')
    rules = read(out / 'rules.json')
    results = {arm: read(out / arm / 'final.json') for arm in CORRECTION_ARMS}
    path = out / 'evaluation.json'
    if path.is_file():
        return
    rows, splits, _ = original_data(dataset)
    selected, last, audit = [], [], []
    valid, test = list(splits['valid']), list(splits['test'])
    truth = {key: np.asarray([rows[i].label for i in ids]) for key, ids in (('valid', valid), ('test', test))}
    tokenizer, tokens = tokenize([rows[i] for i in valid + test], cfg['model'], cfg['max_length'])
    inputs = dict(zip(valid + test, tokens, strict=True))

    def score(model, ids, margin=False):
        return predict(model, tokenizer, inputs, ids, cfg['eval_batch_size'], device, cfg['bf16'], logit_margin=margin)

    a8 = read(origin / 'distill/A8/final.json')
    archived = [r for r in read_csv(SOURCE / 'test_metrics.csv')
                if (r['dataset'], r['arm'], r['stage']) == (dataset, 'A8', 'selected')]
    if (len(archived) != 1 or int(archived[0]['step']) != a8['selected']['step']
            or float(archived[0]['threshold']) != a8['selected']['threshold']
            or (int(archived[0]['n']), int(archived[0]['positives'])) != (len(test), int(truth['test'].sum()))):
        raise ValueError(f'A8 held-out archive differs for {dataset}')
    a8_test = {key: float(archived[0][key]) for key in ('threshold', *METRICS)}
    model = load_model(cfg['model'], device)
    z = {key: score(model, ids, margin=True) for key, ids in (('valid', valid), ('test', test))}
    del model
    probabilities = {key: expit(vals) for key, vals in z.items()}
    np.testing.assert_allclose(probabilities['valid'], np.load(Path(cfg['model']) / 'validation.npy'), atol=1e-7, rtol=1e-6)
    with np.load(cfg['teacher_cache']) as cache:
        np.testing.assert_array_equal(cache['valid_ids'], valid)
        q_valid = dict(TA=cache['v_ta'], TB=cache['v_tb'])
    q_test = {}
    for name, checkpoint in zip(TEACHERS, cfg['encoder_checkpoints'], strict=True):
        model = load_model(checkpoint, device)
        q_test[name] = score(model, test)
        del model
    for values in (q_valid, q_test):
        values['mean'] = (values['TA'] + values['TB']) / 2
    counts = {key: dict(n=len(y), positives=int(y.sum())) for key, y in truth.items()}
    before = dict(valid=a8['selected'], test=a8_test)
    for key in ('valid', 'test'):
        selected.append(dict(arm='C0', split=key, stage='before', step=a8['selected']['step'],
                             **counts[key], **{k: before[key][k] for k in ('threshold', *METRICS)}, source=cfg['model']))
    rankings = []
    for arm in CORRECTION_ARMS:
        rule = rules.get(arm)
        if rule is not None:
            calibrated = {key: calibrated_probability(z[key], q, rule['boundaries'], rule['offsets'])
                          for key, q in (('valid', q_valid), ('test', q_test))}
            threshold = metrics(truth['valid'], calibrated['valid'])['threshold']
            for key, q in (('valid', q_valid), ('test', q_test)):
                after = calibrated[key]
                selected.append(dict(arm=arm, split=key, stage='corrected', step=a8['selected']['step'], **counts[key],
                                     **metrics(truth[key], after, threshold), source=str(out / 'rules.json')))
                rankings.append(ranking_change(arm, key, 'corrected', probabilities[key], after, after))
                audit.extend(bias_diagnostics(key, arm, 'corrected', rule, q, truth[key], probabilities[key], after))
        else:
            calibrated = probabilities
            selected.extend(dict(row, arm=arm, stage='corrected') for row in selected[:2])
        result = results[arm]
        for stage, records in (('selected', selected), ('last', last)):
            snapshot = result[stage]
            checkpoint = out / arm / f"update_{snapshot['step']}"
            threshold = read(checkpoint / 'decision.json')['threshold']
            if threshold != snapshot['threshold']:
                raise ValueError(f'Archived threshold differs for {checkpoint}')
            if stage == 'selected' or snapshot['step'] != result['selected']['step']:
                model = load_model(checkpoint, device)
                score_test = score(model, test)
                del model
            data = dict(arm=arm, stage=stage, step=snapshot['step'], source=str(checkpoint))
            records.append(dict(data, split='valid', **counts['valid'], **snapshot))
            records.append(dict(data, split='test', **counts['test'], **metrics(truth['test'], score_test, threshold)))
            if stage == 'selected':
                score_valid = np.load(checkpoint / 'validation.npy')
                for key, p, q in (('valid', score_valid, q_valid), ('test', score_test, q_test)):
                    rankings.append(ranking_change(arm, key, stage, probabilities[key], p, calibrated[key]))
                    if rule is not None:
                        audit.extend(bias_diagnostics(key, arm, stage, rule, q, truth[key], probabilities[key], p))
        print(dataset, arm, 'test PR-AUC', selected[-1]['pr_auc'], flush=True)
    write_json(path, dict(dataset=dataset, metrics=selected + last, ranking=rankings, bias=audit))


def summarize():
    rows, phases, bias, ranking, fits = [], [], [], [], []
    for dataset in DATASETS:
        out = ROOT / dataset
        cfg = read(out / 'config.json')
        eval_record = read(out / 'evaluation.json')
        if eval_record['dataset'] != dataset or len(eval_record['metrics']) != 44:
            raise ValueError(f'Incomplete evaluation matrix for {dataset}')
        rows.extend(dict(dataset=dataset, **row) for row in eval_record['metrics'])
        bias.extend(dict(dataset=dataset, **row) for row in eval_record['bias'])
        ranking.extend(dict(dataset=dataset, **row) for row in eval_record['ranking'])
        exposure = None
        for arm in CORRECTION_ARMS:
            result = read(out / arm / 'final.json')
            usage = result['usage']
            this = (usage['steps'], usage['unlabeled_draws'], usage['unlabeled_distinct'], usage['label_ignored_draws'],
                    usage['unpadded_tokens'], [row['padded_tokens'] for row in usage['quarter_means']])
            if exposure is None:
                exposure = this
            if (this != exposure or this[:4] != (cfg['steps'], cfg['steps']*32, cfg['train_pool'], cfg['steps']*32)
                    or read(out / arm / 'config.json') != dict(cfg, correction=arm)
                    or not result['reload_exact'] or result['selected'] != max(result['validation'], key=lambda p: p['pr_auc'])
                    or [m['training_percent'] for m in result['validation']] != [25, 50, 75, 100]
                    or any(not np.isfinite(m[k]) for m in result['validation'] for k in METRICS)):
                raise ValueError(f'Mismatched exposure or selection for {dataset}/{arm}')
            phases.extend(dict(dataset=dataset, arm=arm, selected=m == result['selected'], **m)
                          for m in result['validation'])
        for arm, rule in read(out / 'rules.json').items():
            for i, (name, risk) in enumerate(rule['risks'].items()):
                scope = 'OOF' if arm == 'C5' else 'U'
                fit = rule['fit'][name] if arm == 'C5' else rule['fit']
                j = 0 if arm == 'C5' else i
                for g, (n, support, teacher_mean, error, raw, target) in enumerate(
                        zip(*(risk[k] for k in ('count', 'support', 'teacher_mean', 'error', 'raw_target', 'target')), strict=True)):
                    fits.append(dict(dataset=dataset, arm=arm, teacher=name, scope=scope, group=g+1, n=n,
                                     oof_support=support, teacher_mean=teacher_mean, oof_error=error, raw_target=raw,
                                     target=target, offset=rule['offsets'][i][g], weight=fit['weights'][j][g],
                                     before=fit['p_before'][j][g], after=fit['p_after'][j][g],
                                     objective_before=fit['objective_before'], objective_after=fit['objective_after'], kl=fit['kl']))
    indexed = {(r['dataset'], r['arm'], r['split'], r['stage']): r for r in rows}
    if (len(indexed) != len(rows) or any(not np.isfinite(r[k]) for r in rows for k in METRICS)
            or any(r['threshold'] != indexed[r['dataset'], r['arm'], 'valid', r['stage']]['threshold']
                   for r in rows if r['split'] == 'test')):
        raise ValueError('Duplicate or invalid split metrics or mismatched validation/test thresholds')
    write_csv(ROOT / 'metrics.csv', CSV_FIELDS, ((r.get(k) for k in CSV_FIELDS) for r in rows), lineterminator='\n')
    for name, values in (('validation_stages', phases), ('bias_transfer', bias), ('ranking', ranking), ('group_risk', fits)):
        write_csv(ROOT / f'{name}.csv', tuple(values[0]), (r.values() for r in values), lineterminator='\n')
    comparisons = [r for r in rows if r['split'] == 'test' and r['stage'] in ('before', 'selected')]
    for row in read_csv(SOURCE / 'test_metrics.csv'):
        if row['arm'] in ('A7', 'A8', 'B4', 'B10') and row['stage'] == 'selected':
            comparisons.append(dict(row, split='test'))
    for row in read_csv(SOURCE / 'historical_test.csv'):
        if row['percent'] == '10' and row['method'] in ('MLM → PNU', 'Supervised', 'Standard SSL', 'PILOT', 'SSVD'):
            name = row['method'] if row['protocol'] != 'historical short CodeBERT' else 'SSVD (short)'
            comparisons.append(dict(row, arm=name, split='test', stage=row['status']))
    write_csv(ROOT / 'test_comparison.csv', CSV_FIELDS, ((r.get(k) for k in CSV_FIELDS) for r in comparisons), lineterminator='\n')
    print(f'Verified {len(phases)} training-phase rows and {len(rows)} validation/test rows', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='*', metavar='dataset')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--summary', action='store_true')
    args = parser.parse_args()
    if not set(args.datasets) <= set(DATASETS):
        parser.error(f"datasets must come from {', '.join(DATASETS)}")
    if args.summary:
        summarize()
    else:
        for dataset in args.datasets or DATASETS:
            evaluate(dataset, torch.device(args.device))
