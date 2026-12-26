"""Shared frozen split, nested budgets and validation-only reporting for the formal baselines."""
from fcntl import LOCK_EX, flock
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoTokenizer

from src.data import CODEBERT, DATASETS, RATES, SEEDS, dataset_rows, labels_for
from src.io_utils import write_csv, write_json
from src.evaluation import evaluate_valid_test

ROOT = Path('results/formal')
ARCHIVE = Path('results/baseline_reproduction/unified')


def read_data(dataset, seed):
    rows, parts = dataset_rows(dataset)
    position = {rows[i].source_row: i for i in parts['train']}
    budgets = {}
    previous = {}
    for rate in RATES:
        current = {position[i]: y for i, y in labels_for(dataset, seed, rate).items()}
        if not previous.items() < current.items() or any(rows[i].label != y for i, y in current.items()):
            raise ValueError('Mismatched nested labels')
        budgets[rate] = previous = current
    return rows, parts, budgets


def run_budgets(args, arm, runner, *modules):
    torch.cuda.set_device(0)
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
    write_json(out/'usage.json', {'peak_mib': torch.cuda.max_memory_allocated()/2**20, **usage, 'checkpoint': str(checkpoint)})
    print(out, result['test'], flush=True)


def timed(history, name, begin, **record):
    history.append(dict(stage=name, seconds=perf_counter()-begin, **record))
    print(history[-1], flush=True)
