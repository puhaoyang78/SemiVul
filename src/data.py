import csv
import io
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from random import Random
from zipfile import ZipFile

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, train_test_split


DATA_ROOT = Path('/home/PublicData/PHY-data/vul_detect/data')
ICVUL = DATA_ROOT / 'icvul' / 'ICVul-Dataset.zip'
REVEAL = DATA_ROOT / 'reveal'
DEVIGN = DATA_ROOT / 'devign' / 'croft_consistent_unique.json'


@dataclass(frozen=True)
class Function:
    source_row: int
    code: str
    label: int
    project: str
    commit: str
    cwes: tuple[str, ...]
    cves: tuple[str, ...]
    source_group: str = ''


def load_icvul(path):
    csv.field_size_limit(10_000_000)
    with ZipFile(path) as archive:
        with archive.open('ICVul-Dataset/cve_fc_vcc_mapping.csv') as member:
            commits = defaultdict(list)
            for row in csv.DictReader(io.TextIOWrapper(member, encoding='utf-8-sig', newline='')):
                commits[row['fc_hash']].append(row)

        with archive.open('ICVul-Dataset/function_info.csv') as member:
            rows = []
            raw_labels = Counter()
            duplicates = 0
            seen = {}
            for source_row, row in enumerate(csv.DictReader(io.TextIOWrapper(member, encoding='utf-8-sig', newline='')), 1):
                label = {'False': 0, 'True': 1}[row['before_change']]
                raw_labels[label] += 1
                code = row['code'].strip()
                if not code:
                    raise ValueError(f'Empty function at source row {source_row}')
                if code in seen:
                    if seen[code] != label:
                        raise ValueError(f'Identical code with conflicting labels at source row {source_row}')
                    duplicates += 1
                    continue
                seen[code] = label
                commit = row['hash']
                mapping = commits[commit]
                projects = {item['repo_url'] for item in mapping}
                if len(projects) != 1:
                    raise ValueError(f'Expected one repository for fix commit {commit}')
                cwes = {item['cwe_id'] for item in mapping if re.fullmatch(r'CWE-[1-9]\d*', item['cwe_id'])}
                cves = {item['cve_id'] for item in mapping}
                rows.append(Function(source_row, code, label, projects.pop(), commit,
                                     tuple(sorted(cwes)) if label else (), tuple(sorted(cves))))
    return rows, {'raw_labels': dict(raw_labels), 'fix_cve_mapping_rows': sum(map(len, commits.values())),
                  'exact_duplicates_removed': duplicates, 'retained_labels': dict(Counter(row.label for row in rows))}


def split_icvul(rows, seed):
    groups = [row.project for row in rows]
    indices = np.arange(len(rows))
    candidates = GroupShuffleSplit(n_splits=256, test_size=0.2, random_state=seed)
    halves = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    target = np.asarray([0.8, 0.1, 0.1]) * len(rows)
    best = None
    for train, holdout in candidates.split(indices, groups=groups):
        valid, test = next(halves.split(holdout, groups=[groups[i] for i in holdout]))
        parts = train, holdout[valid], holdout[test]
        distance = float(np.abs([len(part) for part in parts] - target).sum())
        if best is None or distance < best[0]:
            best = distance, parts
    splits = dict(zip(('train', 'valid', 'test'), [part.tolist() for part in best[1]], strict=True))
    for name, subset in splits.items():
        if {rows[i].label for i in subset} != {0, 1}:
            raise ValueError(f'{name} must contain both classes')
    return splits


def initial_labels(rows, train_indices, fraction, seed):
    chosen = {}
    for label in (0, 1):
        eligible = [i for i in train_indices if rows[i].label == label]
        count = round(fraction * len(eligible))
        if count == 0:
            raise ValueError(f'Initial fraction yields zero examples of class {label}')
        chosen.update(dict.fromkeys(Random(seed + label).sample(eligible, count), label))
    return chosen


def nested_labels(rows, train_indices, proportions, seed):
    smallest = initial_labels(rows, train_indices, min(proportions) / 100, seed)
    by_label = {}
    for label in (0, 1):
        existing = [i for i, y in smallest.items() if y == label]
        remaining = [i for i in train_indices if rows[i].label == label and i not in smallest]
        Random(seed + label).shuffle(remaining)
        by_label[label] = existing + remaining
    return {
        percent: {i: label for label, ids in by_label.items() for i in ids[:round(percent * len(ids) / 100)]}
        for percent in proportions
    }


def load_reveal(path):
    rows = []
    for label, name in enumerate(('non-vulnerables.json', 'vulnerables.json')):
        with (path / name).open(encoding='utf-8') as stream:
            for record in json.load(stream):
                rows.append(Function(len(rows) + 1, record['code'].strip(), label, record['project'], '', (), (),
                                     str(record['hash'])))
    return rows


def split_reveal(rows, seed):
    # Official run_verum.sh uses an 80/20 random split and the representation
    # learner draws 10% of the 80% pool for validation, using the same RNG.
    rng = np.random.RandomState(seed)
    pool, test = train_test_split(np.arange(len(rows)), test_size=0.2, random_state=rng)
    validation = rng.uniform(size=len(pool)) <= 0.1
    return {'train': pool[~validation].tolist(), 'valid': pool[validation].tolist(), 'test': test.tolist()}


def load_devign(path):
    with path.open(encoding='utf-8') as stream:
        raw = json.load(stream)
    rows = [Function(int(row['uid']) + 1, row['func'].strip(), int(row['target']), row['project'], row['commit_id'], (), ())
            for row in raw]
    if any(not row.code or not row.commit or not row.project or row.label not in (0, 1) for row in rows):
        raise ValueError(f'Devign rows require code, binary label, project and verified commit: {path}')
    # Remove the whole normalized duplicate set, including inconsistent labels.
    code = [' '.join(row.code.split()) for row in rows]
    counts = Counter(code)
    return [row for row, key in zip(rows, code, strict=True) if counts[key] == 1], len(rows)


def split_devign(rows, seed):
    all_ids = np.arange(len(rows))
    partitions = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    folds = [fold for _, fold in partitions.split(all_ids, [r.label for r in rows], [r.commit for r in rows])]
    return {'train': np.sort(np.concatenate(folds[2:])).tolist(), 'valid': folds[0].tolist(), 'test': folds[1].tolist()}


def describe(rows, indices):
    subset = [rows[i] for i in indices]
    positive = [row for row in subset if row.label == 1]
    return {'samples': len(subset), 'labels': dict(Counter(row.label for row in subset)),
            'projects': len({row.project for row in subset}), 'cves': len({cve for row in subset for cve in row.cves}),
            'cwe_known_positives': sum(bool(row.cwes) for row in positive),
            'cwe_unknown_positives': sum(not row.cwes for row in positive),
            'cwe_types': len({cwe for row in positive for cwe in row.cwes})}
