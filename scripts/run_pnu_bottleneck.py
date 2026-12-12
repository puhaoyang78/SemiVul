"""Replay Random PNU and isolate the privileged positive-risk substitution."""
import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.analyze_factorial import read_json
from scripts.run_baseline_benchmarks import protocol, save
from scripts.run_icvul import read_csv, write_csv, write_json
from scripts.run_pnu import DATASETS, score_checkpoint
from scripts.run_pnu_rank import matched_data, matched_inputs
from scripts.run_pnu_representativeness import ROOT as BASE
from src.pnu import train_risk

ROOT = Path('results/pnu_bottleneck')
STAGES = ('mlm', 'early', 'middle', 'pnu')


def run(dataset, arms, device):
    suffix, rows, splits, labeled, pool, cfg = matched_data(dataset, 5, device)
    source, out = BASE / suffix, ROOT / suffix
    original = source / 'random'
    old = read_json(source / 'config.json')
    if (cfg != old['classification'] or old['mlm_source'] != 'all_train' or cfg['pnu_mode'] != 'nnnu'
            or {int(r['source_row']): int(r['label']) for r in read_csv(original / 'labeled.csv')}
            != {rows[i].source_row: y for i, y in labeled.items()}):
        raise ValueError('Expected all-train MLM and the original Random 5% protocol')
    if set(pool) != set(splits['train']) - labeled.keys() or set(pool).intersection(splits['valid'] + splits['test']):
        raise ValueError('Training split mismatch')
    out.mkdir(parents=True, exist_ok=True)
    steps = cfg['steps']
    stages = dict(zip(STAGES, [0, round(.1*steps), round(.5*steps), steps], strict=True))
    protocol(out, dict(base=str(source), classification=cfg, stages=stages))
    tokenizer, inputs = matched_inputs(rows, splits, labeled, pool, cfg)
    for arm in arms:
        checkpoint = out / arm
        if (out / f'{arm}.json').exists() and (out / f'{arm}_predictions.csv').exists():
            continue
        replay = arm == 'replay'
        privileged = None if replay else (arm, {i: rows[i].label for i in pool})
        snapshots = {stages[k]: out / k for k in ('early', 'middle')} if replay else None
        margins = []
        model, header, trace, usage = train_risk(source / 'mlm', tokenizer, inputs, labeled, pool,
            'nnnu', cfg, device, arm, ranking='none', privileged=privileged, checkpoints=snapshots, margins=margins)
        reference = read_json(original / 'pnu_usage.json')
        for k in ('updates', 'prior', 'sample_draws', 'unique_samples', 'tokens'):
            if usage[k] != reference[k]:
                raise ValueError(f'Mismatched training budget: {k}')
        previous = np.loadtxt(original / 'pnu_risks.csv', delimiter=',', skiprows=1)[:, 1:]
        np.testing.assert_allclose(trace[0, 1:6], previous[0, 1:6], atol=1e-6)
        if replay:
            error = np.abs(trace - previous)
            usage.update(max_trace_difference=float(error.max()),
                         matched_steps=int((error.max(1) < 1e-6).sum()))
        else:
            usage['privileged_objective'] = arm
            usage['counterfactual_nu_clip_rate'] = usage.pop('nu_clipped_fraction')
            usage.pop('pu_clipped_fraction')
        write_csv(out / f'{arm}_risks.csv', ('update', *header), ((i, *r) for i, r in enumerate(trace, 1)))
        write_json(out / f'{arm}_usage.json', usage)
        np.save(out / f'{arm}_margins.npy', torch.stack(margins).cpu().numpy())
        save(model, checkpoint)
        score_checkpoint(model, checkpoint, arm, tokenizer, inputs, rows, splits, cfg, device, out)
        del model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=DATASETS)
    parser.add_argument('--arms', nargs='+', choices=('oracle', 'replay', 'u_bce'), default=('oracle', 'replay'))
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    for dataset in args.datasets:
        run(dataset, args.arms, torch.device(args.device))
