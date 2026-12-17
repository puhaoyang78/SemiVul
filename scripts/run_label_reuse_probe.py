"""Compare frozen PN readouts trained on reused or disjoint visible labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.run_baseline_benchmarks import protocol
from scripts.run_icvul import read_csv, write_csv, write_json
from scripts.run_pnu import DATASETS, ROOT as PN_ARCHIVE, original_data
from scripts.run_pnu_rank import OUTPUT as RANK_ARCHIVE
from scripts.run_pnu_representation import ROOT as REPRESENTATION, cached_cls, read
from src.evaluation import evaluate, validation_threshold
from src.model import predict, tokenize
from src.pnu import sample_schedule, train_risk

ROOT = Path('results/label_reuse_probe')
METRICS = ('pr_auc', 'roc_auc', 'mcc')


def load_features(archives, positions, out, encoder, tokenizer, inputs, cfg, device):
    features = {}
    for archive, expected in archives:
        if not archive.is_file():
            continue
        with np.load(archive) as data:
            cached = data['positions']
            if not np.array_equal(cached, expected):
                raise ValueError(f'Archived positions differ in {archive}')
            indices = np.searchsorted(cached, positions)
            indices = {i: j for i, j in zip(positions, indices, strict=True)
                       if i not in features and j < len(cached) and cached[j] == i}
            vectors = data['vectors'][list(indices.values())]
            if vectors.shape != (len(indices), 768) or not np.isfinite(vectors).all():
                raise ValueError(f'Invalid CLS vectors in {archive}')
            features.update(zip(indices, torch.from_numpy(vectors), strict=True))
    reused = len(features)
    missing = sorted(set(positions) - features.keys())
    if missing:
        features.update(cached_cls(out, encoder, tokenizer, inputs, missing, cfg, device))
    return features, reused


def run(dataset, device):
    rows, splits, nested = original_data(dataset)
    a, ten = nested[5], nested[10]
    if not a.items() < ten.items() or not ten.keys() <= set(splits['train']):
        raise ValueError(f'Invalid nested label sets for {dataset}')
    cohorts = {'A': a, 'B': {i: y for i, y in ten.items() if i not in a}}
    counts = {name: {str(y): sum(label == y for label in labels.values()) for y in (0, 1)}
              for name, labels in cohorts.items()}
    suffix = Path(dataset) / 'seed42' / 'label5'
    rank = RANK_ARCHIVE / suffix
    history = REPRESENTATION / suffix
    trained_probe = history / 'trained_encoder_probe'
    cfg = read(rank / 'config.json')
    ea = rank / 'pn'
    recorded_a = {int(r['source_row']): int(r['label']) for r in read_csv(PN_ARCHIVE / suffix / 'labeled.csv')}
    if (recorded_a != {rows[i].source_row: y for i, y in a.items()} or cfg['visible_labels'] != counts['A']
            or cfg['objectives']['pn'] != ['pn', 'none'] or read(rank / 'pn_usage.json')['updates'] != cfg['steps']
            or cfg['seed'] != 42 or cfg['max_length'] != 512 or not (ea / 'model.safetensors').is_file()
            or read(history / 'config.json')['start']['codebert'] != cfg['model']
            or read(trained_probe / 'config.json')['encoders']['codebert_pn'] != str(ea)):
        raise ValueError(f'Mismatched CodeBERT/PN provenance for {dataset}')
    if cfg['bf16'] and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
        raise ValueError('The archived feature precision requires a BF16-capable GPU')
    probe_cfg = {k: cfg[k] for k in ('seed', 'steps', 'warmup_steps', 'learning_rate', 'weight_decay', 'bf16',
                                    'max_length', 'eval_batch_size', 'model', 'torch', 'transformers')}
    probe_cfg['batch_size'] = 16
    valid = splits['valid']
    positions = sorted(ten.keys() | set(valid))
    tokenizer, tokens = tokenize([rows[i] for i in positions], cfg['model'], cfg['max_length'])
    inputs = dict(zip(positions, tokens, strict=True))
    valid_y = [rows[i].label for i in valid]
    a_inputs = {tuple(inputs[i]) for i in a}
    overlap = {key: sum(tuple(inputs[i]) in a_inputs for i in ids) for key, ids in [('B', cohorts['B']), ('valid', valid)]}

    # The earlier caches include extra positions. Only A, B and validation vectors are selected.
    eval_panel = a.keys() | set(valid) | set(splits['test'])
    pool = sorted(set(splits['train']) - a.keys())
    sampled = sample_schedule(pool, cfg['unlabeled_batch'], cfg['steps'], cfg['seed'] + 2)
    sources = {
        'E0': (Path(cfg['model']), history / 'codebert_cls.npz', sorted(eval_panel | set(sampled.ravel()))),
        'EA': (ea, trained_probe / 'codebert_pn_cls.npz', sorted(eval_panel)),
    }
    out = ROOT / dataset
    out.mkdir(parents=True, exist_ok=True)
    protocol(out, dict(classification=probe_cfg, cohort_counts=counts, valid_count=len(valid), valid_positives=sum(valid_y),
                       cohort_source=str(PN_ARCHIVE / dataset / 'seed42'), input_matches_A=overlap,
                       encoders={k: str(v[0]) for k, v in sources.items()},
                       cls_archives={k: str(v[1]) for k, v in sources.items()},
                       sampler={'positive_batch': 8, 'negative_batch': 8, 'unlabeled_batch': 0},
                       threshold='validation max MCC', decision_metric='validation pr_auc'))
    results, exposure = [], {}
    for name, (encoder, archive, expected) in sources.items():
        features, reused = load_features([(archive, expected)], positions, out / f'{name}_missing_cls.npz',
                                         encoder, tokenizer, inputs, probe_cfg, device)
        for cohort, labels in cohorts.items():
            arm = f'{name}_{cohort}'
            model, _, _, usage = train_risk(cfg['model'], tokenizer, inputs, labels, [], 'pn', probe_cfg, device,
                                             arm, cls_features=features)
            draws = dict(positive=cfg['steps'] * 8, negative=cfg['steps'] * 8, unlabeled=0)
            matched = {k: usage[k] for k in ('updates', 'prior', 'sample_draws', 'unique_samples', 'tokens')}
            if usage['updates'] != cfg['steps'] or usage['sample_draws'] != draws:
                raise ValueError(f'Unexpected label exposure in {arm}')
            if exposure.setdefault(cohort, matched) != matched:
                raise ValueError(f'Mismatched paired label exposure in {arm}')
            train = sorted(labels)
            train_y = [labels[i] for i in train]
            train_p, valid_p = (predict(model, tokenizer, inputs, ids, cfg['eval_batch_size'], device, cfg['bf16'],
                                        cls_features=features) for ids in (train, valid))
            threshold = validation_threshold(valid_y, valid_p)
            values = {split: evaluate(y, p, threshold)
                      for split, y, p in [('train', train_y, train_p), ('valid', valid_y, valid_p)]}
            result = dict(dataset=dataset, arm=arm, threshold=threshold, updates=usage['updates'],
                          mean_pn_loss=usage['mean_risks']['pn'], optimization_seconds=usage['optimization_seconds'],
                          reused_cls=reused, extracted_cls=len(positions) - reused)
            result.update({f'{s}_{k}': m[k] for s, m in values.items() for k in METRICS})
            result.update({f'gap_{k}': values['train'][k] - values['valid'][k] for k in METRICS})
            results.append(result)
            print(dataset, arm, f"valid PR-AUC={values['valid']['pr_auc']:.6f}", flush=True)
            del model
    write_csv(out / 'metrics.csv', tuple(results[0]), (r.values() for r in results), lineterminator='\n')
    return results


def summarize(results):
    comparisons = []
    for runs in results:
        arms = {r['arm']: r for r in runs}
        for metric in METRICS:
            key = f'valid_{metric}'
            base = arms['E0_B'][key] - arms['E0_A'][key]
            adapted = arms['EA_B'][key] - arms['EA_A'][key]
            comparisons.append(dict(dataset=runs[0]['dataset'], metric=metric, e0_b_minus_a=base,
                                    ea_b_minus_a=adapted, net=adapted - base))
    write_csv(ROOT / 'contrasts.csv', tuple(comparisons[0]), (r.values() for r in comparisons), lineterminator='\n')
    primary = [r for r in comparisons if r['metric'] == 'pr_auc']
    passed = [r['dataset'] for r in primary if r['ea_b_minus_a'] > 0 and r['net'] > 0]
    mean = float(np.mean([r['net'] for r in primary]))
    write_json(ROOT / 'decision.json', dict(metric='validation pr_auc', qualifying_datasets=passed,
                                            mean_net=mean, supported=len(passed) >= 2 and mean > 0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    summarize([run(dataset, torch.device(args.device)) for dataset in DATASETS])
