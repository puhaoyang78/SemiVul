"""Compare supervised, cross-fitted and shared-anchor CodeBERT readouts."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.run_baseline_benchmarks import protocol
from scripts.run_icvul import read_csv, write_csv, write_json
from scripts.run_label_reuse_probe import METRICS, ROOT as PREVIOUS, load_features
from scripts.run_pnu import DATASETS, ROOT as PN_ARCHIVE, original_data, risk_checkpoint
from scripts.run_pnu_representation import read
from src.evaluation import evaluate, validation_threshold
from src.model import predict, tokenize
from src.pnu import sample_schedule, train_risk

ROOT = Path('results/crossfit_probe')
ANCHORS = 512


def supervised_archive(dataset, rows, valid, labels, cfg):
    directory = PN_ARCHIVE / dataset / 'seed42' / 'label10'
    recorded = {int(r['source_row']): int(r['label']) for r in read_csv(directory / 'labeled.csv')}
    archived_cfg = read(directory / 'config.json')
    usage = read(directory / 'teacher_pn_usage.json')
    if (recorded != {rows[i].source_row: y for i, y in labels.items()}
            or any(archived_cfg[k] != v for k, v in cfg.items()) or usage['updates'] != cfg['steps']
            or usage['sample_draws'] != dict(positive=16 * cfg['steps'], negative=16 * cfg['steps'], unlabeled=0)
            or not (directory / 'teacher_pn' / 'model.safetensors').is_file()):
        raise ValueError(f'Incompatible 10% PN archive for {dataset}')
    predictions = [r for r in read_csv(directory / 'teacher_pn_predictions.csv') if r['split'] == 'valid']
    expected = [(rows[i].source_row, rows[i].label) for i in valid]
    if [(int(r['source_row']), int(r['label'])) for r in predictions] != expected:
        raise ValueError(f'Incompatible validation rows in {directory}')
    return np.asarray([float(r['probability']) for r in predictions]), usage


def anchor_features(features, ids, anchors, device):
    reference = torch.stack([features[i] for i in anchors]).to(device=device, dtype=torch.float32)
    center = reference.mean(dim=0)
    reference = F.normalize(reference - center, dim=1)
    values = torch.stack([features[i] for i in ids]).to(device=device, dtype=torch.float32)
    values = F.normalize(values - center, dim=1) @ reference.T
    # Keep the original 768-wide classifier and the same seed initialization in both shared arms.
    width = next(iter(features.values())).numel()
    values = F.pad(values, (0, width - len(anchors))).cpu()
    return dict(zip(ids, values, strict=True))


def fit_head(name, tokenizer, inputs, labels, features, panels, cfg, device):
    model, _, _, usage = train_risk(cfg['model'], tokenizer, inputs, labels, [], 'pn', cfg, device, name,
                                     cls_features=features)
    scores = [predict(model, tokenizer, inputs, ids, cfg['eval_batch_size'], device, cfg['bf16'], cls_features=cls)
              for ids, cls in panels]
    return scores, usage


def run(dataset, device):
    rows, splits, nested = original_data(dataset)
    a, ten = nested[5], nested[10]
    b = {i: y for i, y in ten.items() if i not in a}
    valid = splits['valid']
    labels = [rows[i].label for i in valid]
    out = ROOT / dataset
    out.mkdir(parents=True, exist_ok=True)
    previous = PREVIOUS / dataset
    archived = read(previous / 'config.json')
    cfg = archived['classification']
    counts = {cohort: {str(y): sum(label == y for label in visible.values()) for y in (0, 1)}
              for cohort, visible in [('A', a), ('B', b)]}
    if (not a.items() < ten.items() or not ten.keys() <= set(splits['train']) or counts != archived['cohort_counts']
            or cfg['batch_size'] != 16 or cfg['seed'] != 42 or cfg['max_length'] != 512
            or (cfg['bf16'] and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()))):
        raise ValueError(f'Mismatched label-reuse protocol for {dataset}')
    pooled = dict(cfg, batch_size=32)
    pool = sorted(set(splits['train']) - ten.keys())
    anchors = np.random.default_rng(cfg['seed']).choice(pool, ANCHORS, replace=False).tolist()
    e0, ea = (Path(archived['encoders'][key]) for key in ('E0', 'EA'))
    eb = out / 'eb'
    protocol(out, dict(fold_training=cfg, pooled_training=pooled, cohorts=counts, valid_count=len(valid),
                       valid_positives=sum(labels), anchor_source_rows=[rows[i].source_row for i in anchors],
                       anchor_sampling='uniform without replacement, same ordered anchors in EA and EB',
                       encoders={'E0': str(e0), 'EA': str(ea), 'EB': str(eb)},
                       supervised_archive=str(PN_ARCHIVE / dataset / 'seed42' / 'label10' / 'teacher_pn'),
                       threshold='validation max MCC', primary_metric='validation pr_auc'))
    positions = sorted(ten.keys() | set(valid) | set(anchors))
    tokenizer, tokens = tokenize([rows[i] for i in positions], cfg['model'], cfg['max_length'])
    inputs = dict(zip(positions, tokens, strict=True))

    score, supervised_usage = supervised_archive(dataset, rows, valid, ten, pooled)
    risk_checkpoint(eb, e0, tokenizer, inputs, b, [], 'pn', cfg, device)
    scores, usage = {('supervised_10', 'overall'): score}, {'supervised_10': supervised_usage,
                                                         'eb_encoder': read(out / 'eb_usage.json')}
    panel = sorted(ten.keys() | set(valid))
    # Original E0 cache also contains the archived ranking arm's U draws. Select only needed rows.
    original_panel = sorted(a.keys() | set(valid) | set(splits['test']))
    previous_u = sorted(set(splits['train']) - a.keys())
    previous_draws = sample_schedule(previous_u, 16, cfg['steps'], cfg['seed'] + 2).ravel()
    e0_panel = sorted(set(original_panel) | set(previous_draws))
    archives = {
        'E0': (Path(archived['cls_archives']['E0']), e0_panel),
        'EA': (Path(archived['cls_archives']['EA']), original_panel),
    }
    e0_sources = [archives['E0'], (previous / 'E0_missing_cls.npz', sorted(set(panel) - set(e0_panel)))]
    features, reused_e0 = load_features(e0_sources, panel, out / 'e0_cls.npz', e0, tokenizer, inputs, cfg, device)
    (scores['frozen_10', 'overall'],), usage['frozen_10'] = fit_head(
        'frozen_10', tokenizer, inputs, ten, features, [(valid, features)], pooled, device)
    del features
    ea_sources = [archives['EA'], (previous / 'EA_missing_cls.npz', sorted(b))]
    va, reused_ea = load_features(ea_sources, positions, out / 'ea_cls.npz', ea, tokenizer, inputs, cfg, device)
    vb, _ = load_features([], positions, out / 'eb_cls.npz', eb, tokenizer, inputs, cfg, device)

    for arm, fold_a, fold_b in [('matched_ensemble', a, b), ('cross_ensemble', b, a)]:
        for fold, visible, features in [('EA', fold_a, va), ('EB', fold_b, vb)]:
            name = f'{arm}_{fold}'
            (scores[arm, fold],), usage[name] = fit_head(name, tokenizer, inputs, visible, features,
                                                         [(valid, features)], cfg, device)

    for arm in ('pooled_cls', 'anchored'):
        fa, fb = (va, vb) if arm == 'pooled_cls' else (
            anchor_features(va, sorted(b.keys() | set(valid)), anchors, device),
            anchor_features(vb, sorted(a.keys() | set(valid)), anchors, device),
        )
        joined = {i: fa[i] if i in b else fb[i] for i in ten}
        (scores[arm, 'EA'], scores[arm, 'EB']), usage[arm] = fit_head(
            arm, tokenizer, inputs, ten, joined, [(valid, fa), (valid, fb)], pooled, device)

    for arm in ('matched_ensemble', 'cross_ensemble', 'pooled_cls', 'anchored'):
        scores[arm, 'overall'] = (scores[arm, 'EA'] + scores[arm, 'EB']) / 2
    for name, used in usage.items():
        per_class = 8 if name.endswith(('_EA', '_EB')) or name == 'eb_encoder' else 16
        expected = dict(positive=per_class * cfg['steps'], negative=per_class * cfg['steps'], unlabeled=0)
        if used['updates'] != cfg['steps'] or used['sample_draws'] != expected:
            raise ValueError(f'Unexpected label exposure in {name}')
    write_json(out / 'usage.json', dict(training=usage, cls_reused={'E0': reused_e0, 'EA': reused_ea},
                                       cls_total={'E0': len(panel), 'EA': len(positions), 'EB': len(positions)}))
    prediction_values = tuple(scores.values())
    write_csv(out / 'validation_predictions.csv', ('source_row', 'label', *(f'{m}_{b}' for m, b in scores)),
              ((rows[i].source_row, label, *p) for i, label, *p in zip(valid, labels, *prediction_values, strict=True)),
              lineterminator='\n')
    results = []
    for (arm, branch), p in scores.items():
        if not np.isfinite(p).all():
            raise ValueError(f'Invalid scores for {arm}/{branch}')
        threshold = validation_threshold(labels, p)
        metric = evaluate(labels, p, threshold)
        results.append(dict(dataset=dataset, method=arm, branch=branch, threshold=threshold,
                            **{k: metric[k] for k in METRICS}))
        if branch == 'overall':
            print(dataset, arm, {k: metric[k] for k in METRICS}, flush=True)
    write_csv(out / 'metrics.csv', tuple(results[0]), (r.values() for r in results), lineterminator='\n')
    return results


def summarize(results):
    pairs = [('cross_ensemble', 'matched_ensemble'), ('pooled_cls', 'cross_ensemble'), ('anchored', 'pooled_cls')]
    pairs += [(arm, base) for arm in ('cross_ensemble', 'pooled_cls', 'anchored')
              for base in ('supervised_10', 'frozen_10')]
    differences = []
    for rows in results:
        overall = {r['method']: r for r in rows if r['branch'] == 'overall'}
        for arm, base in pairs:
            differences.append(dict(dataset=rows[0]['dataset'], method=arm, reference=base,
                                    **{k: overall[arm][k] - overall[base][k] for k in METRICS}))
    write_csv(ROOT / 'contrasts.csv', tuple(differences[0]), (r.values() for r in differences), lineterminator='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    summarize([run(dataset, torch.device(args.device)) for dataset in DATASETS])
