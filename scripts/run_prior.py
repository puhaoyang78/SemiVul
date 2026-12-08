import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification

from scripts.run_factorial import SEEDS, load_data
from scripts.run_icvul import read_csv, write_csv, write_json
from scripts.run_motivation import score
from src.data import DEVIGN
from src.evaluation import evaluate_splits, label_metrics
from src.model import predict, tokenize, train


CONFIDENCE = .70
PRIOR_CASES = ('p0_1', 'p1', 'p5', 'p10', 'natural')


def allocate(total, weights, lower, upper):
    target = {key: total * weights[key] / sum(weights.values()) for key in weights}
    if not sum(lower.values()) <= total <= sum(upper.values()):
        raise ValueError(f'Cannot place {total} samples within project quotas')
    values = {k: min(upper[k], max(lower[k], int(target[k]))) for k in target}
    while sum(values.values()) < total:
        k = max((k for k in target if values[k] < upper[k]), key=lambda k: target[k] - values[k])
        values[k] += 1
    while sum(values.values()) > total:
        k = max((k for k in target if values[k] > lower[k]), key=lambda k: values[k] - target[k])
        values[k] -= 1
    return values


def construct_pools(rows, eligible, seed):
    projects = defaultdict(lambda: ([], []))
    for i in sorted(eligible):
        projects[rows[i].project][rows[i].label].append(i)
    rng = Random(seed)
    for neg, pos in projects.values():
        rng.shuffle(neg)
        rng.shuffle(pos)
    weights = {k: len(neg) + len(pos) for k, (neg, pos) in projects.items()}
    positive_proportions = {k: len(pos) for k, (_, pos) in projects.items()}
    natural = sum(positive_proportions.values()) / sum(weights.values())
    requests = dict(zip(PRIOR_CASES, ((5000, r) for r in (.001, .01, .05, .10, natural)), strict=True))
    requests.update({'n1000': (1000, .01), 'n2500': (2500, .01)})
    result = {}
    for name, (n, prevalence) in requests.items():
        totals = allocate(n, weights, dict.fromkeys(weights, 0), weights)
        positive = allocate(round(n * prevalence), positive_proportions,
                            {k: max(0, totals[k] - len(neg)) for k, (neg, _) in projects.items()},
                            {k: min(totals[k], len(pos)) for k, (_, pos) in projects.items()})
        result[name] = sorted(i for k, (neg, pos) in projects.items()
                              for i in neg[:totals[k] - positive[k]] + pos[:positive[k]])
    return result, natural


def score_saved(path):
    rows = read_csv(path)
    parts = [[r for r in rows if r['split'] == split] for split in ('valid', 'test')]
    arrays = [([int(r['label']) for r in part], np.asarray([float(r['probability']) for r in part])) for part in parts]
    return evaluate_splits(*arrays[0], *arrays[1])


def run(dataset, seeds, device, output):
    rows, splits, _ = load_data(dataset, DEVIGN)
    root = Path('results') / f'factorial_{dataset}'
    source_rows = {row.source_row: i for i, row in enumerate(rows)}
    saved_split = [(int(row['source_row']), row['split']) for row in read_csv(root / 'splits.csv')]
    if saved_split != [(rows[i].source_row, part) for part, ids in splits.items() for i in ids]:
        raise ValueError(f'{dataset} data does not match the saved BCE split')
    first_config = json.loads((root / f'seed{seeds[0]}' / 'config.json').read_text())
    tokenizer, inputs = tokenize(rows, first_config['model'], first_config['max_length'])
    for seed in seeds:
        old = root / f'seed{seed}'
        out = output / f'{dataset}_seed{seed}'
        out.mkdir(parents=True, exist_ok=True)
        config = json.loads((old / 'config.json').read_text())
        config['bf16'] = device.type == 'cuda' and torch.cuda.is_bf16_supported()
        real = {source_rows[int(r['source_row'])]: int(r['label']) for r in read_csv(old / 'labeled.csv')}
        pools, natural = construct_pools(rows, set(splits['train']) - real.keys(), seed)
        checkpoint = old / 'teacher_BCE'
        write_json(out / 'config.json', {**config, 'confidence': CONFIDENCE, 'natural_positive_rate': natural,
                                         'checkpoint': str(checkpoint), 'supervised_from': str(old / 'A_predictions.csv')})
        write_json(out / 'supervised.json', score_saved(old / 'A_predictions.csv'))
        union = sorted(set().union(*pools.values()))
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device)
        probabilities = dict(zip(union, predict(model, tokenizer, inputs, union, config['eval_batch_size'], device,
                                                config['bf16']), strict=True))
        del model
        for name, ids in pools.items():
            accepted = {i: int(probabilities[i] >= .5) for i in ids if max(probabilities[i], 1 - probabilities[i]) >= CONFIDENCE}
            gold = [rows[i].label for i in accepted]
            counts = Counter(accepted.values())
            positives = sum(rows[i].label for i in ids)
            diagnostics = label_metrics(gold, list(accepted.values())) if accepted else None
            write_json(out / f'{name}_selection.json', {'pool': len(ids), 'pool_positives': positives,
                'pool_projects': dict(Counter(rows[i].project for i in ids)), 'selected': len(accepted),
                'selected_positive': counts[1], 'selected_negative': counts[0],
                'coverage': len(accepted) / len(ids), 'selected_metrics': diagnostics,
                'pool_positive_recall': sum(rows[i].label for i, label in accepted.items() if label) / positives})
            write_csv(out / f'{name}_pool.csv', ('source_row', 'score', 'selected_pseudo_label'),
                      ((rows[i].source_row, probabilities[i], accepted.get(i, '')) for i in ids))
            print(dataset, seed, name, len(ids), positives, dict(counts), flush=True)
            if name == 'p0_1' or (out / f'{name}.json').is_file():
                continue
            model = train(checkpoint, tokenizer, inputs, real | accepted, config, device, f'{dataset}/{seed}/{name}')
            score(model, tokenizer, inputs, rows, splits, config, device, out, name)
            del model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Controlled unlabeled class prior and pool size')
    parser.add_argument('dataset', choices=('reveal', 'devign'))
    parser.add_argument('--seed', nargs='+', type=int, choices=SEEDS, default=[42])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, default=Path('results/prior_runs'))
    args = parser.parse_args()
    run(args.dataset, args.seed, torch.device(args.device), args.output)
