import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

import numpy as np

from scripts.run_icvul import write_csv, write_json
from src.events import event_keys, load_event_data


DATASETS = ('icvul', 'diversevul')
OUTPUT = Path('results/event_summary')
FIELDS = ('cve', 'commit')
PROPORTIONS = (1, 5, 10, 30, 100)
SEED = 42
TOKENS = re.compile(r'[A-Za-z_]\w*|\d+|\S')


def distribution(values):
    if not values:
        return None
    return {name: float(value) for name, value in zip(('median', 'p90', 'p99', 'max'),
            np.percentile(values, (50, 90, 99, 100)), strict=True)}


def event_groups(rows, field):
    keys = [event_keys(row, field) for row in rows]
    groups = defaultdict(list)
    for i, ids in enumerate(keys):
        for key in ids:
            groups[key].append(i)
    return keys, groups


def samples(rows):
    by_label = {y: [i for i, row in enumerate(rows) if row.label == y] for y in (0, 1)}
    for y, ids in by_label.items():
        Random(SEED + y).shuffle(ids)
    return {percent: {y: ids[:round(len(ids) * percent / 100)] for y, ids in by_label.items()}
            for percent in PROPORTIONS}


def coverage(keys, sample, event_universe):
    seen = set()
    known = repeats = 0
    for i in sample:
        if not keys[i]:
            continue
        known += 1
        new = set(keys[i]) - seen
        repeats += not new
        seen.update(keys[i])
    return {'sampled': len(sample), 'with_event_id': known, 'events_covered': len(seen),
            'event_universe': len(event_universe), 'coverage': len(seen) / len(event_universe) if event_universe else None,
            'adds_no_new_event': repeats, 'repeat_fraction_among_known': repeats / known if known else None}


def similarities(rows, keys, positive_groups):
    candidates = [ids for ids in positive_groups.values() if len(ids) >= 2]
    rng = Random(SEED)
    by_source = defaultdict(list)
    for i, row in enumerate(rows):
        if row.label and keys[i]:
            by_source[row.project, len(row.code).bit_length()].append(i)
    cache = {}

    def grams(i):
        if i not in cache:
            tokens = TOKENS.findall(rows[i].code)
            cache[i] = set(zip(tokens, tokens[1:], tokens[2:])) if len(tokens) >= 3 else {tuple(tokens)}
        return cache[i]

    def jaccard(a, b):
        return len(grams(a) & grams(b)) / len(grams(a) | grams(b))

    within, paired_within, between = [], [], []
    for group in rng.sample(candidates, min(2000, len(candidates))):
        a, b = rng.sample(group, 2)
        value = jaccard(a, b)
        within.append(value)
        peers = by_source[rows[a].project, len(rows[a].code).bit_length()]
        # Bound the number of trials for projects whose positive rows come from just one event.
        for _ in range(24):
            c = rng.choice(peers)
            if not set(keys[a]) & set(keys[c]):
                paired_within.append(value)
                between.append(jaccard(a, c))
                break
    return {name: {'pairs': len(values), 'jaccard': distribution(values),
                   'fraction_at_least_point8': sum(v >= .8 for v in values) / len(values) if values else None}
            for name, values in (('within_event', within), ('within_with_control', paired_within),
                                 ('between_same_project_length_bin', between))}


def run(dataset, output):
    rows, source = load_event_data(dataset)
    selected = samples(rows)
    report, curves, sizes = {'metadata': source, 'functions': len(rows)}, [], []
    print(dataset, 'loaded', len(rows), flush=True)
    for field in FIELDS:
        keys, groups = event_groups(rows, field)
        positives = {key: [i for i in ids if rows[i].label] for key, ids in groups.items()}
        positives = {key: ids for key, ids in positives.items() if ids}
        known = Counter(rows[i].label for i, ids in enumerate(keys) if ids)
        missing = Counter(rows[i].label for i, ids in enumerate(keys) if not ids)
        multi_event_positive = {i for ids in positives.values() if len(ids) > 1 for i in ids}
        for percent, by_class in selected.items():
            for label, selection, universe in (('all', by_class[0] + by_class[1], groups),
                                               ('positive', by_class[1], positives)):
                curves.append({'field': field, 'class': label, 'sample_percent': percent,
                               **coverage(keys, selection, universe)})
        repeat = next(r['repeat_fraction_among_known'] for r in curves
                      if r['field'] == field and r['class'] == 'positive' and r['sample_percent'] == 10)
        multi = len(multi_event_positive) / known[1] if known[1] else 0
        report[field] = {'functions_with_id': dict(known), 'functions_without_id': dict(missing),
                         'functions_with_multiple_ids': sum(len(ids) > 1 for ids in keys),
                         'events': len(groups), 'events_with_positive': len(positives),
                         'functions_per_event': distribution([len(ids) for ids in groups.values()]),
                         'positive_functions_per_positive_event': distribution([len(ids) for ids in positives.values()]),
                         'positive_rows_in_multi_positive_events': len(multi_event_positive),
                         'fraction_known_positives_in_multi_positive_events': multi,
                         'repeated_known_positive_fraction_at_10_percent': repeat,
                         'similarity': similarities(rows, keys, positives),
                         'training_gate': multi >= .20 and repeat is not None and repeat >= .10}
        sizes.extend((field, key, len(ids), len(positives.get(key, ()))) for key, ids in sorted(groups.items()))
        print(dataset, field, 'positive events', len(positives), 'repeated fraction', repeat,
              'training gate', report[field]['training_gate'], flush=True)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f'{dataset}_audit.json', report)
    columns = tuple(curves[0])
    write_csv(output / f'{dataset}_coverage.csv', columns, ([r[k] for k in columns] for r in curves))
    write_csv(output / f'{dataset}_sizes.csv', ('field', 'event_id', 'functions', 'positives'), sizes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Profile vulnerability event coverage before training')
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.dataset, args.output)
