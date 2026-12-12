"""Matched CodeBERT classification and AUC risks without pseudo-labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.run_baseline_benchmarks import protocol
from scripts.run_icvul import read_csv
from scripts.run_pnu import BATCH, DATASETS, ROOT, SEED, original_data, risk_checkpoint, score_checkpoint
from src.model import tokenize
from src.pnu import sample_schedule


OUTPUT = Path('results/pnu_rank')
ARMS = {
    'pn': ('pn', 'none'),
    'pn_rank': ('pn', 'supervised'),
    'pn_u_rank': ('pn', 'semisupervised'),
    'pnu': ('pnu', 'none'),
    'pnu_rank': ('pnu', 'supervised'),
    'pnu_dual': ('pnu', 'semisupervised'),
}
RANK_WEIGHT = .5


def matched_data(dataset, ratio, device):
    suffix = Path(dataset) / f'seed{SEED}' / f'label{ratio}'
    archive = ROOT / suffix
    rows, splits, labeled = original_data(dataset)
    initial = labeled[ratio]
    pool = sorted(set(splits['train']) - initial.keys())
    cfg = json.loads((archive / 'config.json').read_text())
    selected = json.loads((archive / 'selected_pnu.json').read_text())['mode']
    recorded = {int(row['source_row']): int(row['label']) for row in read_csv(archive / 'labeled.csv')}
    if (cfg['seed'] != SEED or cfg['max_length'] != 512 or cfg['batch_size'] != BATCH
            or cfg['unlabeled_pool'] != len(pool) or selected not in ('nnpu', 'nnnu')
            or recorded != {rows[i].source_row: y for i, y in initial.items()}):
        raise ValueError(f'Incompatible archived PNU protocol in {archive}')
    if cfg['bf16'] != (device.type == 'cuda' and torch.cuda.is_bf16_supported()):
        raise ValueError('Matching the archived training precision requires a BF16-capable GPU')
    # At 10%, match the existing cold start plus one controlled continuation round.
    steps = cfg['steps'] + (cfg['followup_steps'] if ratio == 10 else 0)
    config = {key: cfg[key] for key in ('dataset', 'percent', 'seed', 'prior', 'visible_labels', 'unlabeled_pool',
                                       'model', 'max_length', 'bf16', 'batch_size', 'eval_batch_size',
                                       'learning_rate', 'weight_decay', 'torch', 'transformers')}
    config.update(steps=steps, warmup_steps=round(.1 * steps), pnu_mode=selected,
                  positive_batch=8, negative_batch=8, unlabeled_batch=16)
    return suffix, rows, splits, initial, pool, config


def matched_inputs(rows, splits, initial, pool, config):
    needed = set(splits['valid']) | set(splits['test']) | initial.keys()
    needed.update(np.unique(sample_schedule(pool, config['unlabeled_batch'], config['steps'], config['seed'] + 2)).tolist())
    positions = sorted(needed)
    print(config['dataset'], config['percent'], config['pnu_mode'], config['steps'],
          'updates, tokenizing', len(positions), 'functions', flush=True)
    tokenizer, tokens = tokenize([rows[i] for i in positions], config['model'], config['max_length'])
    inputs = [None] * len(rows)
    for i, ids in zip(positions, tokens, strict=True):
        inputs[i] = ids
    return tokenizer, inputs


def run(dataset, ratio, arms, device):
    suffix, rows, splits, initial, pool, config = matched_data(dataset, ratio, device)
    out = OUTPUT / suffix
    selected = config['pnu_mode']
    config.update(rank_weight=RANK_WEIGHT, supervised_rank_fraction=.5,
                  objectives={name: list(spec) for name, spec in ARMS.items()})
    out.mkdir(parents=True, exist_ok=True)
    protocol(out, config)
    pending = [name for name in arms if not all(
        path.exists() for path in (out / name, out / f'{name}_risks.csv', out / f'{name}_usage.json',
                                   out / f'{name}.json', out / f'{name}_predictions.csv'))]
    if not pending:
        return
    tokenizer, inputs = matched_inputs(rows, splits, initial, pool, config)
    for name in pending:
        classification, ranking = ARMS[name]
        mode = 'pn' if classification == 'pn' else selected
        checkpoint = out / name
        print(dataset, ratio, name, flush=True)
        model = risk_checkpoint(checkpoint, config['model'], tokenizer, inputs, initial, pool, mode, config,
                                device, ranking=ranking)
        score_checkpoint(model, checkpoint, name, tokenizer, inputs, rows, splits, config, device, out)
        del model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', choices=DATASETS, nargs='+')
    parser.add_argument('--ratio', type=int, choices=(5, 10), default=5)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=tuple(ARMS))
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    for dataset in args.datasets:
        run(dataset, args.ratio, dict.fromkeys(args.arms), torch.device(args.device))
