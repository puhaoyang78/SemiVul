"""Gate covariance-corrected PNU on a frozen CLS discrimination experiment."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from scripts.analyze_pnu import evaluate_saved
from scripts.run_baseline_benchmarks import load_model, protocol
from scripts.run_icvul import write_csv, write_json
from scripts.run_mlm_pnu import EPOCHS, ROOT as MLM
from scripts.run_pnu import DATASETS, SEED, risk_checkpoint, score_checkpoint
from scripts.run_pnu_rank import matched_data, matched_inputs
from scripts.run_pnu_representation import read
from scripts.run_relative_pnu import ROOT as RELATIVE, WEIGHT
from src.evaluation import CLASSIFICATION_METRICS, evaluate_valid_test
from src.model import embed, tokenize
from src.pnu import relative_pair_scores, sample_schedule

ROOT = Path('results/covariance_pnu')
COVARIANCES = ('labeled', 'unlabeled')
SHRINKAGE = .1
POOL_BLOCK = 8192
REQUIRED_WINS = 2
MIN_DELTA = .005
CALIBRATION_BATCHES = 64


def reg_cov(blocks):
    count = 0
    for x in blocks:
        if count == 0:
            total = np.zeros(x.shape[1], dtype=np.float64)
            gram = np.zeros((x.shape[1], x.shape[1]), dtype=np.float64)
        total += x.sum(0)
        gram += x.T @ x
        count += len(x)
    if count < 2:
        raise ValueError('Covariance requires at least two functions')
    empirical = (gram - np.outer(total, total)/count)/(count-1)
    scale = np.trace(empirical)/len(total)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid covariance scale')
    cov = (1-SHRINKAGE)*empirical + SHRINKAGE*scale*np.eye(len(total))
    np.linalg.cholesky(cov)
    return cov, count


def cls(encoder, tokenizer, inputs, ids, cfg, device):
    vectors = embed(encoder, tokenizer, inputs, ids, cfg['eval_batch_size'], device, cfg['bf16'])
    return F.normalize(torch.from_numpy(vectors).float(), dim=-1).numpy().astype(np.float64)


def csv_metrics(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def frozen(dataset, device):
    suffix, rows, splits, labeled, pool, cfg = matched_data(dataset, 5, device)
    staged = MLM/suffix/'staged'
    start = staged/'mlm'
    reuse = read(staged/'pnu_original_steps/config.json')
    if (reuse['classification'] != cfg or reuse['mlm_epochs'] != EPOCHS or reuse['start'] != str(start)
            or not (start/'model.safetensors').is_file()):
        raise ValueError(f'No matched five-epoch MLM for {dataset}')
    out = ROOT/suffix
    out.mkdir(parents=True, exist_ok=True)
    protocol(out, dict(classification=cfg, start=str(start), shrinkage=SHRINKAGE,
                       target='trace(S)/width times I', shape='normalized CLS',
                       gate=dict(required_wins=REQUIRED_WINS, min_mean_delta=MIN_DELTA)))
    if (out/'frozen.json').is_file():
        if any(not (out/f'{name}_cov.npy').is_file() for name in COVARIANCES):
            raise ValueError(f'Missing saved covariance in {out}')
        return read(out/'frozen.json')

    valid, test = splits['valid'], splits['test']
    labeled_ids = sorted(labeled)
    if ((set(pool) & labeled.keys()) or (set(pool) | labeled.keys()) != set(splits['train'])
            or (set(pool) | labeled.keys()) & (set(valid) | set(test))):
        raise ValueError('Distributions must partition the training split only')
    positions = sorted(set(splits['train']) | set(valid) | set(test))
    start_time = perf_counter()
    tokenizer, tokens = tokenize([rows[i] for i in positions], cfg['model'], cfg['max_length'])
    inputs = dict(zip(positions, tokens, strict=True))
    timing = dict(tokenize_seconds=perf_counter()-start_time)
    encoder = load_model(start, device).roberta

    start_time = perf_counter()
    labeled_vectors = cls(encoder, tokenizer, inputs, labeled_ids, cfg, device)
    timing['labeled_cls_seconds'] = perf_counter()-start_time
    positive = np.asarray([labeled[i] for i in labeled_ids], dtype=bool)
    direction = labeled_vectors[positive].mean(0) - labeled_vectors[~positive].mean(0)
    start_time = perf_counter()
    covariance_l, labeled_n = reg_cov([labeled_vectors])
    timing['labeled_cov_seconds'] = perf_counter()-start_time

    timing['unlabeled_cls_seconds'] = 0.
    def blocks():
        ordered = sorted(pool, key=lambda i:len(inputs[i]))
        for offset in range(0, len(ordered), POOL_BLOCK):
            start_time = perf_counter()
            x = cls(encoder, tokenizer, inputs, ordered[offset:offset+POOL_BLOCK], cfg, device)
            timing['unlabeled_cls_seconds'] += perf_counter()-start_time
            print(dataset, 'covariance embeddings', min(offset+POOL_BLOCK, len(pool)), '/', len(pool), flush=True)
            yield x

    start_time = perf_counter()
    covariance_u, unlabeled_n = reg_cov(blocks())
    timing['unlabeled_cov_seconds'] = perf_counter()-start_time-timing['unlabeled_cls_seconds']
    if (labeled_n, unlabeled_n) != (len(labeled), len(pool)):
        raise ValueError('Covariance fitted on the wrong number of functions')
    matrices = dict(labeled=covariance_l, unlabeled=covariance_u)
    directions = {'identity': direction}
    for name, cov in matrices.items():
        start_time = perf_counter()
        directions[name] = np.linalg.solve(cov, direction)
        timing[f'{name}_solve_seconds'] = perf_counter()-start_time
        np.save(out/f'{name}_cov.npy', cov)

    start_time = perf_counter()
    eval_vectors = cls(encoder, tokenizer, inputs, valid+test, cfg, device)
    timing['evaluation_cls_seconds'] = perf_counter()-start_time
    del encoder
    result, summary = {}, []
    for name, w in directions.items():
        scores = eval_vectors @ w
        if not np.isfinite(scores).all():
            raise FloatingPointError('Nonfinite frozen scores')
        result[name] = evaluate_valid_test(rows, valid, test, scores)
        write_csv(out/f'{name}_scores.csv', ('split','source_row','label','score'),
                  ((split, rows[i].source_row, rows[i].label, s)
                   for split, ids, values in (('valid', valid, scores[:len(valid)]), ('test', test, scores[len(valid):]))
                   for i, s in zip(ids, values, strict=True)))
        for split in ('valid','test'):
            summary.append(dict(dataset=dataset, covariance=name, split=split, threshold=result[name]['threshold'],
                                **{k:result[name][split][k] for k in CLASSIFICATION_METRICS}))
        print(dataset, name, result[name]['valid']['pr_auc'], result[name]['test']['pr_auc'], flush=True)
    csv_metrics(out/'frozen_metrics.csv', summary)
    result = dict(labeled=labeled_n, unlabeled=unlabeled_n, timings=timing, metrics=result)
    write_json(out/'frozen.json', result)
    return result


def gate(results):
    if set(results) != set(DATASETS):
        raise ValueError('The gate requires all three datasets')
    valid = {d:{arm:m['valid']['pr_auc'] for arm,m in row['metrics'].items()} for d,row in results.items()}
    wins = [d for d,v in valid.items() if v['unlabeled'] > max(v['identity'], v['labeled'])]
    gains = {d:v['unlabeled']-v['identity'] for d,v in valid.items()}
    mean = sum(gains.values())/len(gains)
    return dict(validation_pr_auc=valid, wins=wins, deltas_vs_identity=gains, mean_delta=mean,
                required_wins=REQUIRED_WINS, min_mean_delta=MIN_DELTA,
                start_end_to_end=len(wins) >= REQUIRED_WINS and mean >= MIN_DELTA)


def calibrate(out, start, tokenizer, inputs, labeled, pool, cfg, matrices, device):
    marker = out/'calibration.json'
    if marker.is_file():
        return read(marker)

    tick = perf_counter()
    pos, neg, unlabeled = (cfg[f'{name}_batch'] for name in ('positive', 'negative', 'unlabeled'))
    steps = cfg['steps']
    seed = cfg['seed']
    chosen = np.linspace(0, steps-1, min(steps, CALIBRATION_BATCHES), dtype=int)
    positive_ids = sorted(i for i, y in labeled.items() if y == 1)
    negative_ids = sorted(i for i, y in labeled.items() if y == 0)
    schedule = np.concatenate([sample_schedule(positive_ids, pos, steps, seed)[chosen],
                               sample_schedule(negative_ids, neg, steps, seed+1)[chosen],
                               sample_schedule(pool, unlabeled, steps, seed+2)[chosen]], axis=1)
    positions = np.unique(schedule).tolist()
    encoder = load_model(start, device).roberta
    vectors = cls(encoder, tokenizer, inputs, positions, cfg, device)
    del encoder
    vectors = torch.from_numpy(vectors[np.searchsorted(positions, schedule)]).float()
    ids = torch.from_numpy(schedule)
    scores, valid = relative_pair_scores(vectors, ids, pos, neg)
    target = pair_rms(scores, valid)
    results = {}
    for name, matrix in matrices.items():
        scores, _ = relative_pair_scores(vectors, ids, pos, neg, matrix.float())
        before = pair_rms(scores, valid)
        scalar = target/before
        scores, _ = relative_pair_scores(vectors, ids, pos, neg, (scalar*matrix).float())
        after = pair_rms(scores, valid)
        if not np.isclose(after, target, rtol=1e-5, atol=1e-8):
            raise ValueError(f'Scaled pair RMS did not match the cosine RMS for {name}')
        results[name] = dict(scale=scalar, raw_rms=before, calibrated_rms=after)
    result = dict(steps=(chosen+1).tolist(), sample_count=len(positions),
                  pair_count=int(valid.sum()), cosine_rms=target, covariances=results,
                  seconds=perf_counter()-tick)
    write_json(marker, result)
    print(cfg['dataset'], 'calibration', result, flush=True)
    return result


def pair_rms(scores, valid):
    rms = scores[valid].double().square().mean().sqrt().item()
    if not np.isfinite(rms) or rms <= 0:
        raise ValueError('Calibration requires finite nonzero scores on valid triples')
    return rms


def end_to_end(dataset, device, *, calibrate_score=False):
    if not read(ROOT/'gate.json')['start_end_to_end']:
        raise ValueError('The validation gate did not authorize end-to-end training')
    suffix, rows, splits, labeled, pool, cfg = matched_data(dataset, 5, device)
    frozen_out = ROOT/suffix
    out = frozen_out/'rms_calibrated' if calibrate_score else frozen_out
    frozen_cfg = read(frozen_out/'config.json')
    start = Path(frozen_cfg['start'])
    old = RELATIVE/suffix
    old_cfg = read(old/'config.json')
    if (frozen_cfg['classification'] != cfg or old_cfg['classification'] != cfg or old_cfg['start'] != str(start)
            or old_cfg['relative_weight'] != WEIGHT or cfg['pnu_mode'] != 'nnnu'):
        raise ValueError(f'Unmatched original relative PNU for {dataset}')
    reference = read(old/'relative_pnu_usage.json')
    summary = []
    split_ids = {s:{rows[i].source_row for i in splits[s]} for s in ('valid','test')}
    truth = {rows[i].source_row:rows[i].label for s in split_ids for i in splits[s]}
    tokenizer, inputs = matched_inputs(rows, splits, labeled, pool, cfg)
    matrices, inverse_timings = {}, {}
    for name in COVARIANCES:
        tick = perf_counter()
        cov = np.load(frozen_out/f'{name}_cov.npy')
        matrices[name] = torch.from_numpy(np.linalg.solve(cov, np.eye(len(cov))))
        inverse_timings[name] = perf_counter()-tick
    if calibrate_score:
        out.mkdir(exist_ok=True)
        protocol(out, dict(classification=cfg, start=str(start), covariance_source=str(frozen_out),
                           relative_weight=WEIGHT, score_calibration='fixed valid-pair RMS ratio at MLM initialization',
                           calibration_batches=CALIBRATION_BATCHES))
        calibration = calibrate(out, start, tokenizer, inputs, labeled, pool, cfg, matrices, device)
    else:
        calibration = None
    for name in ('identity', *COVARIANCES):
        inverse_seconds = inverse_timings.get(name, 0.)
        scalar = 1.
        if name == 'identity':
            folder, arm, usage = old, 'relative_pnu', reference
        else:
            folder, arm = out, f'{name}_pnu'
            if calibration:
                scalar = calibration['covariances'][name]['scale']
            inverse = scalar * matrices[name]
            model = risk_checkpoint(out/arm, start, tokenizer, inputs, labeled, pool, cfg['pnu_mode'],
                                    dict(cfg, relative='pnu', relative_weight=WEIGHT),
                                    device, ranking='none', relative_precision=inverse)
            usage = read(out/f'{arm}_usage.json')
            if any(usage[k] != reference[k] for k in ('updates','prior','sample_draws','unique_samples','tokens')):
                raise ValueError(f'Unmatched PNU exposure in {dataset}/{arm}')
            score_checkpoint(model, out/arm, arm, tokenizer, inputs, rows, splits, cfg, device, out)
            del model
        metrics = evaluate_saved(folder/f'{arm}.json', folder/f'{arm}_predictions.csv', truth, split_ids)
        for split in ('valid','test'):
            row = dict(dataset=dataset, covariance=name, split=split, steps=cfg['steps'],
                       optimization_seconds=usage['optimization_seconds'], inverse_seconds=inverse_seconds,
                       **{k:metrics[split][k] for k in CLASSIFICATION_METRICS})
            if calibration:
                row['score_scale'] = scalar
            summary.append(row)
    csv_metrics(out/'pnu_metrics.csv', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--calibrate-score', action='store_true',
                        help='Reuse the completed frozen study and calibrate the end-to-end scores.')
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.calibrate_score:
        decision = read(ROOT/'gate.json')
    else:
        decision = gate({name:frozen(name, device) for name in DATASETS})
        write_json(ROOT/'gate.json', decision)
    print(decision, flush=True)
    if decision['start_end_to_end']:
        for name in DATASETS:
            end_to_end(name, device, calibrate_score=args.calibrate_score)
