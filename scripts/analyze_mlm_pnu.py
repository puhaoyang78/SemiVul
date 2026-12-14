"""Verify the paired exposure and recompute the validation and final test results."""
import argparse
import json
from math import ceil

import numpy as np

from scripts.analyze_pnu import evaluate_saved
from scripts.run_icvul import read_csv, write_csv
from scripts.run_mlm_pnu import BATCH, DATASETS, EPOCHS, ROOT, SEED
from scripts.run_pnu import ROOT as PNU
from src.evaluation import CLASSIFICATION_METRICS, evaluate, validation_threshold


def summarize(dataset):
    source = PNU/dataset/f'seed{SEED}'
    refs = read_csv(source/'reference_labels.csv')
    ids = {s: {int(r['source_row']) for r in refs if r['split'] == s} for s in ('train', 'valid', 'test')}
    labels = {int(r['source_row']): int(r['label']) for r in refs if r['split'] != 'train'}
    n = len(ids['train'])
    steps = ceil(n/BATCH)
    out = ROOT/dataset/f'seed{SEED}'/'label5'
    cfg = json.loads((out/'config.json').read_text())
    if cfg['steps'] != steps*EPOCHS or cfg['pnu_mode'] != 'nnnu' or sum(cfg['sizes'].values()) != n:
        raise ValueError(f'Incorrect protocol for {dataset}')
    epochs, finals = [], []
    for arm, phases in [('staged', ('mlm', 'pnu')), ('joint', ('joint',))]:
        folder = out/arm
        report = evaluate_saved(folder/'final.json', folder/'final_predictions.csv', labels, ids)
        for head in ('mlm', 'pnu'):
            if not (folder/head/'model.safetensors').is_file():
                raise FileNotFoundError(folder/head)
        elapsed = 0
        for phase in phases:
            trace = json.loads((folder/f'{phase}_epochs.json').read_text())
            if len(trace) != EPOCHS:
                raise ValueError(f'Incomplete {folder}/{phase}')
            for epoch, r in enumerate(trace, 1):
                if (r['epoch'] != epoch or r['updates'] != steps or r['valid_targets'] <= 0
                        or not 0 <= r['valid_recovery'] <= 1 or not np.isfinite(r['valid_ce'])):
                    raise ValueError(f'Invalid epoch statistics in {folder}')
                elapsed += r['train_seconds']
                item = dict(dataset=dataset, arm=arm, phase=phase, epoch=epoch, updates=steps,
                            **{k:r.get(k) for k in ('train_seconds', 'evaluation_seconds', 'mlm_draws', 'mlm_distinct',
                                                    'mlm_coverage', 'eligible', 'targets', 'train_ce', 'train_pnu',
                                                    'valid_targets', 'valid_ce', 'valid_recovery', 'threshold')})
                if phase != 'pnu' and (r['mlm_draws'] != n or r['mlm_distinct'] != n):
                    raise ValueError(f'Incomplete MLM coverage in {folder}')
                for key, batch in [('positive', 8), ('negative', 8), ('unlabeled', 16)]:
                    stats = r.get('exposure', {}).get(key, {})
                    if phase != 'mlm':
                        expected = min(steps*epoch*batch, cfg['sizes'][key])
                        if stats['draws'] != steps*batch or stats['cumulative_distinct'] != expected:
                            raise ValueError(f'Invalid {key} draws in {folder}')
                    for field in ('draws', 'distinct', 'cumulative_distinct', 'coverage'):
                        item[key+'_'+field] = stats.get(field)
                if phase != 'mlm':
                    metrics = report['valid']
                    if epoch < EPOCHS:
                        records = read_csv(folder/f'valid_{epoch}.csv')
                        keys = [int(t['source_row']) for t in records]
                        if set(keys) != ids['valid'] or len(keys) != len(ids['valid']):
                            raise ValueError(f'Validation membership mismatch in {folder}')
                        prob = np.array([float(t['probability']) for t in records])
                        y = [labels[i] for i in keys]
                        if not np.isclose(validation_threshold(y, prob), r['threshold']):
                            raise ValueError('Validation threshold mismatch')
                        metrics = evaluate(y, prob, r['threshold'])
                    if any(not np.isclose(r['valid'][k], metrics[k]) for k in CLASSIFICATION_METRICS):
                        raise ValueError(f'Validation scores differ in {folder}')
                item.update({k:r.get('valid', {}).get(k) for k in CLASSIFICATION_METRICS})
                epochs.append(item)
        for split in ('valid', 'test'):
            finals.append(dict(dataset=dataset, arm=arm, split=split, threshold=report['threshold'],
                               updates=len(phases)*cfg['steps'], train_seconds=elapsed,
                               **{k:report[split][k] for k in CLASSIFICATION_METRICS}))
    for a, b, j in zip(epochs[:EPOCHS], epochs[EPOCHS:2*EPOCHS], epochs[2*EPOCHS:], strict=True):
        if (any(a[k] != j[k] for k in ('mlm_draws', 'eligible', 'targets', 'valid_targets'))
                or any(b[k] != j[k] for k in b if k.startswith(('positive_', 'negative_', 'unlabeled_')))
                or b['valid_targets'] != j['valid_targets']):
            raise ValueError(f'Unequal exposures for {dataset}')
    print(dataset, 'verified', flush=True)
    return epochs, finals


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=DATASETS)
    for name in parser.parse_args().datasets:
        for filename, records in zip(('epochs', 'metrics'), summarize(name), strict=True):
            write_csv(ROOT/name/f'{filename}.csv', records[0].keys(), (r.values() for r in records))
