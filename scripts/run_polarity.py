import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

import torch

from scripts.run_factorial import SEEDS, load_data
from scripts.run_icvul import read_csv, write_csv, write_json
from scripts.run_motivation import score
from src.data import DEVIGN
from src.evaluation import label_metrics
from src.model import tokenize, train


DATASETS = ('reveal', 'devign')
POOLS = ('natural', 'p1')
ARMS = ('positive_only', 'negative_only', 'both', 'random_negative')
PRIOR = Path('results/prior_runs')
OUTPUT = Path('results/polarity_runs')


def budget_for_seed(seed):
    limits = []
    for dataset in DATASETS:
        for pool in POOLS:
            path = PRIOR / f'{dataset}_seed{seed}' / f'{pool}_selection.json'
            counts = json.loads(path.read_text())
            limit = min(counts['selected_positive'], counts['selected_negative'])
            if limit >= 2:
                limits.append(limit)
    return 2 * (min(limits, default=0) // 2)


def select_arms(pool, confidence, budget, seed):
    rank = sorted(pool, key=lambda i: (-pool[i], i))
    positive = [i for i in rank if pool[i] >= confidence]
    negative = [i for i in reversed(rank) if 1 - pool[i] >= confidence]
    counts = {'positive_available': len(positive), 'negative_available': len(negative)}
    if budget < 2 or min(len(positive), len(negative)) < budget:
        return counts, {}
    half = budget // 2
    randomly_negative = Random(seed).sample(sorted(pool), budget)
    return counts, {
        'positive_only': dict.fromkeys(positive[:budget], 1),
        'negative_only': dict.fromkeys(negative[:budget], 0),
        'both': dict.fromkeys(positive[:half], 1) | dict.fromkeys(negative[:half], 0),
        'random_negative': dict.fromkeys(randomly_negative, 0),
    }


def run(dataset, seeds, device, output):
    rows, splits, _ = load_data(dataset, DEVIGN)
    root = Path('results') / f'factorial_{dataset}'
    saved_split = [(int(r['source_row']), r['split']) for r in read_csv(root / 'splits.csv')]
    if saved_split != [(rows[i].source_row, part) for part, ids in splits.items() for i in ids]:
        raise ValueError(f'{dataset} data does not match the saved BCE split')
    source_rows = {row.source_row: i for i, row in enumerate(rows)}
    tokenizer = inputs = None
    for seed in seeds:
        prior = PRIOR / f'{dataset}_seed{seed}'
        config = json.loads((prior / 'config.json').read_text())
        config['bf16'] = device.type == 'cuda' and torch.cuda.is_bf16_supported()
        real = {source_rows[int(r['source_row'])]: int(r['label']) for r in read_csv(root / f'seed{seed}' / 'labeled.csv')}
        eligible = set(splits['train']) - real.keys()
        budget = budget_for_seed(seed)
        for pool in POOLS:
            pool_path = prior / f'{pool}_pool.csv'
            scores = {source_rows[int(r['source_row'])]: float(r['score']) for r in read_csv(pool_path)}
            if len(scores) != 5000 or not scores.keys() <= eligible:
                raise ValueError(f'{pool_path} must contain 5,000 distinct unlabeled training rows')
            counts, arms = select_arms(scores, config['confidence'], budget, seed)
            out = output / f'{dataset}_seed{seed}' / pool
            out.mkdir(parents=True, exist_ok=True)
            provenance = {**config, 'budget': budget, 'real_samples': len(real),
                          'pool_file': str(pool_path), 'per_sample_bce_weight': 1}
            config_path = out / 'config.json'
            if config_path.exists() and json.loads(config_path.read_text()) != provenance:
                raise ValueError(f'{out} does not match the requested run configuration')
            write_json(config_path, provenance)
            write_json(out / 'selection.json', {**counts, 'budget': budget, 'status': 'selected' if arms else 'skipped',
                       'reason': None if arms else 'insufficient high-confidence samples for an even matched budget'})
            print(dataset, seed, pool, counts, 'matched', budget if arms else 'skipped', flush=True)
            for name, pseudo in arms.items():
                chosen = [(rows[i].source_row, scores[i], label) for i, label in pseudo.items()]
                pseudo_path = out / f'{name}_pseudo.csv'
                if (out / f'{name}.json').exists() and (out / f'{name}_predictions.csv').exists():
                    archived = [(int(r['source_row']), float(r['score']), int(r['label'])) for r in read_csv(pseudo_path)]
                    if archived != chosen:
                        raise ValueError(f'{pseudo_path} does not match the saved predictions')
                    continue
                gold = [rows[i].label for i in pseudo]
                diagnostics = label_metrics(gold, list(pseudo.values()))
                write_json(out / f'{name}_pseudo.json', {'samples': len(pseudo), 'positive': sum(pseudo.values()),
                           'gold_positive': sum(gold), 'projects': dict(Counter(rows[i].project for i in pseudo)),
                           **diagnostics})
                write_csv(pseudo_path, ('source_row', 'score', 'label'), chosen)
                if tokenizer is None:
                    tokenizer, inputs = tokenize(rows, config['model'], config['max_length'])
                model = train(config['checkpoint'], tokenizer, inputs, real, config, device,
                              f'{dataset}/{seed}/{pool}/{name}', pseudo_labels=pseudo)
                score(model, tokenizer, inputs, rows, splits, config, device, out, name)
                del model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Matched contribution of positive and negative pseudo labels')
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--seed', nargs='+', type=int, choices=SEEDS, default=[42])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.dataset, args.seed, torch.device(args.device), args.output)
