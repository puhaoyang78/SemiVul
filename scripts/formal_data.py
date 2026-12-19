"""Shared frozen split, nested budgets and validation-only reporting for the formal baselines."""
from fcntl import LOCK_EX, flock
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoTokenizer

from scripts.run_factorial import SEEDS, dataset_rows
from scripts.run_baseline_benchmarks import load_initial
from scripts.run_icvul import CODEBERT, read_csv, write_csv, write_json
from src.evaluation import evaluate_valid_test

ROOT = Path('results/formal')
ARCHIVE = Path('results/baseline_reproduction/unified')
DATASETS = ('reveal', 'devign', 'diversevul')
RATES = (5, 10, 30)


def labeled(path):
    items = read_csv(path/'labeled.csv')
    result = {int(r['source_row']): int(r['label']) for r in items}
    if len(result) != len(items):
        raise ValueError(f'Duplicate labeled row in {path}')
    return result


def read_data(dataset, seed):
    rows, parts = dataset_rows(dataset)
    root = ARCHIVE/dataset
    expected = [(rows[i].source_row, s) for s, ids in parts.items() for i in ids]
    if expected != [(int(r['source_row']), r['split']) for r in read_csv(root/'splits.csv')]:
        raise ValueError('Mismatched input splits')
    position = {rows[i].source_row:i for i in parts['train']}
    budgets = {}
    previous = {}
    for rate in RATES:
        folder = root/f'seed{seed}'/f'label{rate}'
        expected_labels, _ = load_initial(dataset, seed, rows, parts['train'], rate)
        if rate == 5 and not (folder/'labeled.csv').is_file():
            current = expected_labels
        else:
            current = {position[i]:y for i,y in labeled(folder).items()}
            if current != expected_labels:
                raise ValueError(f'Archived split disagrees with seed {seed} in {folder}')
        if not previous.items() < current.items() or any(rows[i].label != y for i,y in current.items()):
            raise ValueError('Mismatched nested labels')
        budgets[rate] = previous = current
    return rows, parts, budgets


def run_budgets(args, arm, runner, *modules):
    tokens = None
    for seed in args.seed:
        rows, parts, budgets = read_data(args.dataset, seed)
        for rate in args.percent:
            out = ROOT/args.dataset/f'seed{seed}'/f'label{rate}'/arm
            out.mkdir(parents=True, exist_ok=True)
            with (out/'run.lock').open('a') as lock:
                flock(lock, LOCK_EX)
                if (out/'usage.json').is_file():
                    continue
                if tokens is None:
                    tokens = tokenize_fixed(rows, normalize=arm=='pilot')
                torch.cuda.reset_peak_memory_stats()
                runner(*modules, args.dataset, rate, rows, parts, budgets[rate], tokens, seed)


def tokenize_fixed(rows, normalize):
    tokenizer = AutoTokenizer.from_pretrained(CODEBERT, local_files_only=True)
    result = torch.empty((len(rows), 512), dtype=torch.long)
    for start in range(0, len(rows), 256):
        text = [r.code for r in rows[start:start+256]]
        if normalize:
            text = [' '.join(code.split()) for code in text]
        block = tokenizer(text, max_length=512, padding='max_length', truncation=True, return_tensors='pt')
        result[start:start+len(text)] = block.input_ids
    return result


def finish(out, rows, parts, valid, test, checkpoint, usage):
    expected = parts['valid'] + parts['test']
    scores = np.concatenate([valid, test]).astype(float)
    if len(scores) != len(expected) or not np.isfinite(scores).all():
        raise ValueError('Incomplete predictions')
    result = evaluate_valid_test(rows, parts['valid'], parts['test'], scores)
    write_csv(out/'final_predictions.csv', ('split','source_row','label','probability'),
              ((s, rows[i].source_row, rows[i].label, float(p))
               for s, prob in [('valid',valid), ('test',test)]
               for i,p in zip(parts[s], prob, strict=True)))
    write_json(out/'final.json', result)
    write_json(out/'usage.json', dict(usage, checkpoint=str(checkpoint), peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print(out, result['test'], flush=True)


def timed(history, name, begin, **record):
    history.append(dict(stage=name, seconds=perf_counter()-begin, **record))
    print(history[-1], flush=True)
