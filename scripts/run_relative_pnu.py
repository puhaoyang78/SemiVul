"""Compare relative PN and PNU representation losses with short-budget MLM+PNU."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from scripts.analyze_pnu import evaluate_saved
from scripts.run_baseline_benchmarks import protocol
from scripts.run_icvul import read_csv
from scripts.run_mlm_pnu import EPOCHS, ROOT as MLM
from scripts.run_pnu import DATASETS, risk_checkpoint, score_checkpoint
from scripts.run_pnu_rank import matched_data, matched_inputs
from scripts.run_pnu_representation import ROOT as REPRESENTATION, fit_probes, read
from src.evaluation import CLASSIFICATION_METRICS

ROOT = Path('results/relative_pnu')
ARMS = ('relative_pn', 'relative_pnu')
WEIGHT = .5


def run(dataset, device):
    suffix, rows, splits, labeled, pool, cfg = matched_data(dataset, 5, device)
    staged = MLM/suffix/'staged'
    baseline = staged/'pnu_original_steps'
    start = staged/'mlm'
    baseline_cfg = read(baseline/'config.json')
    if (baseline_cfg['classification'] != cfg or baseline_cfg['start'] != str(start)
            or baseline_cfg['mlm_epochs'] != EPOCHS or cfg['pnu_mode'] != 'nnnu'):
        raise ValueError(f'Incompatible previous MLM+PNU protocol for {dataset}')
    base_usage = read(baseline/'pnu_usage.json')
    out = ROOT/suffix
    out.mkdir(parents=True, exist_ok=True)
    protocol(out, dict(classification=cfg, start=str(start), baseline=str(baseline), relative_weight=WEIGHT,
                       arms=list(ARMS), averaging='valid pairs per anchor, then anchors per population'))
    references = {s: {rows[i].source_row for i in splits[s]} for s in ('valid', 'test')}
    truth = {rows[i].source_row:rows[i].label for split in references for i in splits[split]}
    summary = []

    def record(arm, adaptation, folder, name, seconds):
        metric = evaluate_saved(folder/f'{name}.json', folder/f'{name}_predictions.csv', truth, references)
        for split in ('valid', 'test'):
            summary.append(dict(dataset=dataset, arm=arm, adaptation=adaptation, split=split,
                                steps=cfg['steps'], training_seconds=seconds, threshold=metric['threshold'],
                                **{k:metric[split][k] for k in CLASSIFICATION_METRICS}))

    record('baseline', 'full', baseline, 'pnu', base_usage['optimization_seconds'])
    tokenizer, inputs = matched_inputs(rows, splits, labeled, pool, cfg)
    for arm in ARMS:
        model = risk_checkpoint(out/arm, start, tokenizer, inputs, labeled, pool, cfg['pnu_mode'],
                                dict(cfg, relative=arm.removeprefix('relative_'), relative_weight=WEIGHT),
                                device, ranking='none')
        usage = read(out/f'{arm}_usage.json')
        trace = read_csv(out/f'{arm}_risks.csv')
        if (any(usage[k] != base_usage[k] for k in ('updates', 'prior', 'sample_draws', 'unique_samples', 'tokens'))
                or len(trace) != cfg['steps']):
            raise ValueError(f'Unmatched optimization exposure for {dataset}/{arm}')
        for row in trace:
            base, aux, loss = (float(row[k]) for k in ('base_loss', 'repr_loss', 'loss'))
            expected = float(row['repr_pn'])
            if arm == 'relative_pnu':
                expected = .5 * (expected + float(row['repr_nnnu']))
            if not np.isclose(aux, expected) or not np.isclose(loss, base + WEIGHT * aux):
                raise ValueError(f'Inconsistent recorded loss for {dataset}/{arm}')
        score_checkpoint(model, out/arm, arm, tokenizer, inputs, rows, splits, cfg, device, out)
        del model
        record(arm, 'full', out, arm, usage['optimization_seconds'])

    old_probe = REPRESENTATION/suffix/'trained_encoder_probe'
    probe_cfg = dict(cfg, batch_size=cfg['positive_batch']+cfg['negative_batch'], unlabeled_batch=0, unlabeled_pool=0)
    saved = read(old_probe/'config.json')
    if (saved['classification'] != probe_cfg or saved['head_initialization'] != cfg['model']
            or saved['encoders']['mlm5_pnu'] != str(baseline/'pnu')):
        raise ValueError(f'Incompatible frozen baseline for {dataset}')
    probe_ref = read(old_probe/'mlm5_pnu_usage.json')
    record('baseline', 'frozen_probe', old_probe, 'mlm5_pnu', probe_ref['optimization_seconds'])
    probe = out/'probe'
    fit_probes(dataset, probe, rows, splits, labeled, cfg, {arm:out/arm for arm in ARMS}, device)
    for arm in ARMS:
        usage = read(probe/f'{arm}_usage.json')
        if any(usage[k] != probe_ref[k] for k in ('updates', 'prior', 'sample_draws', 'unique_samples', 'tokens')):
            raise ValueError(f'Unmatched labeled-only exposure for {dataset}/{arm}')
        record(arm, 'frozen_probe', probe, arm, usage['optimization_seconds'])

    with (out/'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=DATASETS)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    for dataset in args.datasets:
        run(dataset, torch.device(args.device))
