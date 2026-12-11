import argparse
import json
from collections import Counter, defaultdict
from itertools import chain, combinations, islice, zip_longest
from pathlib import Path
from random import Random

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification

from scripts.audit_events import DATASETS, OUTPUT as AUDIT, SEED
from scripts.run_icvul import CODEBERT, write_csv, write_json
from scripts.run_motivation import confidence_data, score
from scripts.run_prior import allocate
from src.data import split_icvul
from src.events import event_keys, load_event_data
from src.model import tokenize, train


OUTPUT = Path('results/event_runs')
LABELED_PER_CLASS = 300
PSEUDO_PER_CLASS = 150
POOL_SIZE = 10000


def group_split(rows, clean):
    parent = {i: i for i in clean}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i in clean:
        row = rows[i]
        for key in [('commit', r) for r in event_keys(row, 'commit')] + [('cve', r) for r in row.cves]:
            other = seen.setdefault(key, i)
            parent[find(i)] = find(other)
    groups = defaultdict(list)
    for i in clean:
        groups[find(i)].append(i)
    members = list(groups.values())
    sizes = np.array([len(group) for group in members])
    positive = np.array([sum(rows[i].label for i in group) for group in members])
    rng = np.random.default_rng(SEED)
    k = round(.1 * len(members))
    best = None
    for _ in range(128):
        order = rng.permutation(len(members))
        valid, test = order[:k], order[k:2*k]
        distance = sum(abs(sizes[ids].sum() / sizes.sum() - .1) + abs(positive[ids].sum() / positive.sum() - .1)
                       for ids in (valid, test))
        if best is None or distance < best[0]:
            best = distance, order
    order = best[1]
    return {split: sorted(i for j in group_ids for i in members[j])
            for split, group_ids in zip(('train', 'valid', 'test'), (order[2*k:], order[:k], order[k:2*k:]), strict=True)}


def event_splits(rows, dataset):
    codes = [' '.join(row.code.split()) for row in rows]
    frequency = Counter(codes)
    clean = [i for i, code in enumerate(codes) if frequency[code] == 1]
    if dataset == 'icvul':
        retained = set(clean)
        splits = {part: [i for i in ids if i in retained] for part, ids in split_icvul(rows, SEED).items()}
    else:
        splits = group_split(rows, clean)
    features = {part: {'cve': {cve for i in ids for cve in rows[i].cves},
                       'commit': {r for i in ids for r in event_keys(rows[i], 'commit')},
                       'code': {codes[i] for i in ids}} for part, ids in splits.items()}
    overlaps = {f'{a}_{b}': {key: len(features[a][key] & features[b][key]) for key in features[a]}
                for a, b in combinations(splits, 2)}
    if any(n for pair in overlaps.values() for n in pair.values()):
        raise ValueError(f'Event training split is not isolated: {overlaps}')
    return splits, {'removed_normalized_duplicate_rows': len(rows) - len(clean), 'overlaps': overlaps,
                    'counts': {part: dict(Counter(rows[i].label for i in ids)) for part, ids in splits.items()}}


def label_sets(rows, train_ids, field):
    rng = Random(SEED)
    shuffled = list(train_ids)
    rng.shuffle(shuffled)
    negatives = [i for i in shuffled if rows[i].label == 0][:LABELED_PER_CLASS]
    by_project = defaultdict(lambda: defaultdict(list))
    for i in shuffled:
        row = rows[i]
        keys = event_keys(row, field)
        if row.label and keys:
            by_project[row.project][keys[0]].append(i)
    available = {p: sum(map(len, groups.values())) for p, groups in by_project.items()}
    quotas = allocate(LABELED_PER_CLASS, available, dict.fromkeys(available, 0), available)
    concentrated, dispersed = [], []
    for project, groups in by_project.items():
        n = quotas[project]
        order = list(groups.values())
        concentrated.extend(islice(chain.from_iterable(sorted(order, key=len, reverse=True)), n))
        dispersed.extend(islice((i for step in zip_longest(*order) for i in step if i is not None), n))
    return {name: dict.fromkeys(negatives, 0) | dict.fromkeys(positives, 1)
            for name, positives in (('concentrated', concentrated), ('dispersed', dispersed))}


def run(dataset, device, prepare_only):
    audit = json.loads((AUDIT / f'{dataset}_audit.json').read_text())
    fields = ('cve', 'commit') if dataset == 'icvul' else ('commit', 'cve')
    field = next((f for f in fields if audit[f]['training_gate']), None)
    if field is None:
        print(dataset, 'did not meet the event redundancy criterion', flush=True)
        return
    rows, _ = load_event_data(dataset)
    splits, split_audit = event_splits(rows, dataset)
    arms = label_sets(rows, splits['train'], field)
    all_labeled = set().union(*arms.values())
    pool = sorted(Random(SEED).sample(sorted(set(splits['train']) - all_labeled), POOL_SIZE))
    out = OUTPUT / dataset
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'split_summary.json', split_audit)
    write_csv(out / 'splits.csv', ('source_row', 'split'),
              ((rows[i].source_row, part) for part, ids in splits.items() for i in ids))
    write_csv(out / 'unlabeled.csv', ('source_row',), ((rows[i].source_row,) for i in pool))
    coverage = {}
    for name, labels in arms.items():
        positives = [i for i, y in labels.items() if y]
        coverage[name] = {**{key: len({event for i in positives for event in event_keys(rows[i], key)})
                             for key in ('cve', 'commit')},
                          'positive_samples': len(positives), 'negative_samples': len(labels) - len(positives),
                          'positive_projects': dict(Counter(rows[i].project for i in positives))}
        write_csv(out / f'{name}_labeled.csv', ('source_row', 'label'),
                  ((rows[i].source_row, y) for i, y in labels.items()))
    if coverage['dispersed'][field] <= coverage['concentrated'][field]:
        raise ValueError(f'{dataset} {field} positive coverage did not separate: {coverage}')
    write_json(out / 'label_summary.json', {'field': field, 'arms': coverage})
    print(dataset, field, {k: {x: v[x] for x in ('cve', 'commit')} for k, v in coverage.items()}, flush=True)
    if prepare_only:
        return
    config = {'seed': SEED, 'max_length': 512, 'batch_size': 16, 'eval_batch_size': 64, 'steps': 359,
              'warmup_steps': 36, 'learning_rate': 2e-5, 'weight_decay': .01, 'binary_bce': True,
              'bf16': device.type == 'cuda' and torch.cuda.is_bf16_supported(),
              'model': str(CODEBERT), 'device': str(device), 'pseudo_per_class': PSEUDO_PER_CLASS}
    write_json(out / 'config.json', config)
    needed = sorted(all_labeled | set(pool) | set(splits['valid']) | set(splits['test']))
    tokenizer, tokenized = tokenize([rows[i] for i in needed], CODEBERT, config['max_length'])
    inputs = dict(zip(needed, tokenized, strict=True))
    for name, labels in arms.items():
        completed = out / f'{name}_student.json'
        if completed.exists() and (out / f'{name}_student_predictions.csv').exists():
            continue
        checkpoint = out / f'{name}_teacher'
        if checkpoint.exists():
            model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device)
        else:
            model = train(CODEBERT, tokenizer, inputs, labels, config, device, f'{dataset}/{name}/teacher')
            temporary = checkpoint.with_name(f'.{checkpoint.name}.tmp')
            model.save_pretrained(temporary)
            temporary.replace(checkpoint)
        teacher = score(model, tokenizer, inputs, rows, splits, config, device, out, f'{name}_teacher')
        pseudolabels = confidence_data(model, tokenizer, inputs, rows, pool, teacher['threshold'],
                                       {0: PSEUDO_PER_CLASS, 1: PSEUDO_PER_CLASS}, config, device, out, f'{name}_teacher')
        del model
        arm = f'{name}_supervised'
        if not (out / f'{arm}.json').is_file():
            model = train(checkpoint, tokenizer, inputs, labels, config, device, f'{dataset}/{arm}')
            score(model, tokenizer, inputs, rows, splits, config, device, out, arm)
            del model
        if pseudolabels is not None:
            model = train(checkpoint, tokenizer, inputs, labels | pseudolabels, config, device, f'{dataset}/{name}/student')
            score(model, tokenizer, inputs, rows, splits, config, device, out, f'{name}_student')
            del model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Matched training with concentrated or dispersed vulnerability events')
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    run(args.dataset, torch.device(args.device), args.prepare_only)
