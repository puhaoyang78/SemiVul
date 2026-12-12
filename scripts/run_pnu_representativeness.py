"""Matched project sampling, all-train MLM and PN/nnNU experiments."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from scripts.run_baseline_benchmarks import protocol
from scripts.run_icvul import write_csv
from scripts.run_pnu import DATASETS, SEED, risk_checkpoint, score_checkpoint
from scripts.run_pnu_rank import matched_data, matched_inputs
from scripts.run_pnu_tapt import MLM, pretrain

ROOT = Path('results/pnu_representativeness')
SETTINGS = ('random', 'biased', 'balanced')
SHARE = .90


def select(rows, train, initial):
    sizes = Counter(rows[i].project for i in train)
    largest = min(sizes, key=lambda k: (-sizes[k], k))
    result = {'random': initial, 'biased': {}, 'balanced': {}}
    for y in (0, 1):
        rng = np.random.default_rng(SEED + y)
        count = sum(v == y for v in initial.values())
        groups = defaultdict(list)
        for i in rng.permutation(sorted(i for i in train if rows[i].label == y)).tolist():
            groups[rows[i].project].append(i)
        focus = round(count * SHARE)
        others = [i for k, ids in groups.items() if k != largest for i in ids]
        if len(groups[largest]) < focus or len(others) < count - focus:
            raise ValueError('Infeasible biased quota')
        biased = groups[largest][:focus] + rng.choice(others, count - focus, replace=False).tolist()
        result['biased'].update(dict.fromkeys(biased, y))
        # Project-uniform rounds without replacement, with random ties in the last round.
        balanced = []
        depth = 0
        while len(balanced) < count:
            layer = [ids[depth] for ids in groups.values() if len(ids) > depth]
            rng.shuffle(layer)
            balanced.extend(layer[:count - len(balanced)])
            depth += 1
        result['balanced'].update(dict.fromkeys(balanced, y))
    for labeled in result.values():
        if (Counter(labeled.values()) != Counter(initial.values()) or not labeled.keys() <= set(train)
                or any(rows[i].label != y for i, y in labeled.items())):
            raise ValueError('Inconsistent label counts or membership')
    return largest, result


def run(dataset, device, settings, mlm):
    suffix, rows, splits, initial, _, cfg = matched_data(dataset, 5, device)
    train = sorted(splits['train'])
    if cfg['pnu_mode'] != 'nnnu' or set(train).intersection(splits['valid'] + splits['test']):
        raise ValueError('Invalid branch or split')
    out = ROOT / suffix
    out.mkdir(parents=True, exist_ok=True)
    largest, samples = select(rows, train, initial)
    protocol(out, dict(classification=cfg, mlm=MLM, mlm_source='all_train', largest_project=largest,
                       biased_fraction=SHARE, balanced='uniform rounds per class without replacement'))
    if mlm:
        for name, labeled in samples.items():
            folder = out / name
            folder.mkdir(exist_ok=True)
            write_csv(folder / 'labeled.csv', ('source_row', 'label'),
                      ((rows[i].source_row, y) for i, y in sorted(labeled.items())))
            print(dataset, name, len(labeled), 'projects', len({rows[i].project for i in labeled}), flush=True)
        if not (out / 'mlm').is_dir():
            pretrain(out, rows, train, cfg, device)
    for name in settings:
        folder = out / name
        labeled = samples[name]
        pool = sorted(set(train) - labeled.keys())
        tokenizer, inputs = matched_inputs(rows, splits, labeled, pool, cfg)
        for arm, mode in [('pn', 'pn'), ('pnu', cfg['pnu_mode'])]:
            print(dataset, name, arm, flush=True)
            checkpoint = folder / arm
            model = risk_checkpoint(checkpoint, out / 'mlm', tokenizer, inputs, labeled, pool, mode,
                                    cfg, device, ranking='none')
            score_checkpoint(model, checkpoint, arm, tokenizer, inputs, rows, splits, cfg, device, folder)
            del model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=DATASETS)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--settings', nargs='+', choices=SETTINGS, default=SETTINGS)
    parser.add_argument('--reuse-mlm', action='store_true')
    args = parser.parse_args()
    for dataset in args.datasets:
        run(dataset, torch.device(args.device), args.settings, not args.reuse_mlm)
