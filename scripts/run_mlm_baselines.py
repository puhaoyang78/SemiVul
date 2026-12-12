"""All-training-code MLM followed by 10% matched PN/PNU or full supervised BCE."""
import argparse
from collections import Counter

import torch

from scripts.analyze_factorial import read_json
from scripts.run_baseline_benchmarks import OUTPUT, protocol
from scripts.run_icvul import write_csv
from scripts.run_pnu import DATASETS, ROOT, SEED, bce_checkpoint, risk_checkpoint, score_checkpoint
from scripts.run_pnu_rank import matched_data
from scripts.run_pnu_representativeness import ROOT as BASE
from src.model import tokenize


def run(dataset, device):
    suffix, rows, splits, labeled, pool, cfg = matched_data(dataset, 10, device)
    base = BASE/dataset/f'seed{SEED}'/'label5'
    if read_json(base/'config.json')['mlm_source'] != 'all_train':
        raise ValueError('Expected the all-training-code MLM checkpoint')
    start = base/'mlm'
    # Keep the cold-start budget. The rank experiment included an extra continuation round.
    original = read_json(ROOT/suffix/'config.json')
    cfg.update(steps=original['steps'], warmup_steps=original['warmup_steps'], start=str(start))
    full = read_json(OUTPUT/suffix.parent/'full_config.json')
    for k in ('dataset', 'model', 'max_length', 'seed', 'bf16', 'learning_rate', 'weight_decay', 'torch', 'transformers'):
        if full[k] != cfg[k]:
            raise ValueError(f'Incompatible full reference: {k}')
    all_labels = {i: rows[i].label for i in splits['train']}
    full.update(percent=100, visible_labels={str(k): v for k, v in Counter(all_labels.values()).items()},
                start=str(start))
    out = BASE/suffix
    full_out = BASE/suffix.parent/'label100'
    for directory, config in [(out, cfg), (full_out, full)]:
        directory.mkdir(parents=True, exist_ok=True)
        protocol(directory, config)
    write_csv(out/'labeled.csv', ('source_row', 'label'), ((rows[i].source_row, y) for i, y in sorted(labeled.items())))
    print(dataset, 'tokenizing', len(rows), flush=True)
    tokenizer, inputs = tokenize(rows, cfg['model'], 512)
    for name, mode in [('pn', 'pn'), ('pnu', cfg['pnu_mode'])]:
        model = risk_checkpoint(out/name, start, tokenizer, inputs, labeled, pool, mode, cfg, device, ranking='none')
        score_checkpoint(model, out/name, name, tokenizer, inputs, rows, splits, cfg, device, out)
        del model
    bce_checkpoint(full_out/'full', start, tokenizer, inputs, all_labels, full, device)
    score_checkpoint(None, full_out/'full', 'full', tokenizer, inputs, rows, splits, full, device, full_out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=DATASETS)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    for dataset in args.datasets:
        run(dataset, torch.device(args.device))
