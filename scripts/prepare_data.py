"""Materialize one visible label budget and validation data, or the separate test split."""
import argparse
import json
from dataclasses import asdict

from src.data import DATASETS, PREPARED, RATES, SEEDS, labels_for, raw_functions, read_functions, split_ids


def prepare(dataset, seed, rate, test=False):
    parts = split_ids(dataset)
    root = PREPARED/dataset
    if test:
        files = {root/'test.jsonl': parts['test']}
    else:
        labels = labels_for(dataset, seed, rate)
        if not labels.keys() <= set(parts['train']):
            raise ValueError('The visible budget includes held-out samples')
        files = {root/f'seed{seed}/label{rate}.jsonl': sorted(labels), root/'valid.jsonl': parts['valid']}
    wanted = {i for path, ids in files.items() if not path.exists() for i in ids}
    source = {r.source_row: r for r in raw_functions(dataset, wanted)} if wanted else {}
    if source.keys() != wanted:
        raise ValueError(f'Missing source rows for {dataset}')
    for path, ids in files.items():
        if not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            tmp = path.with_suffix('.tmp')
            with tmp.open('w', encoding='utf-8') as f:
                for i in ids:
                    f.write(json.dumps(asdict(source[i]), ensure_ascii=False)+'\n')
            tmp.replace(path)
        rows = read_functions(path)
        if [r.source_row for r in rows] != ids:
            raise ValueError(f'Incorrect source membership in {path}')
        if path.name.startswith('label') and {r.source_row: r.label for r in rows} != labels:
            raise ValueError(f'Fixed training labels differ in {path}')
        print(path, len(rows), 'functions,', sum(r.label for r in rows), 'positive')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--percent', type=int, choices=RATES)
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    if not args.test and (args.seed is None or args.percent is None):
        parser.error('Provide --seed and --percent for training data')
    prepare(args.dataset, args.seed, args.percent, args.test)
