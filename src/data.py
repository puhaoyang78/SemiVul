"""Map published source IDs to raw functions. Training consumes separate JSONL files."""
import json
import os
from dataclasses import dataclass
from pathlib import Path

from src.io_utils import read_csv

DATA_ROOT = Path(os.environ.get('CROSSVUL_DATA', '/home/PublicData/PHY-data/vul_detect/data'))
CODEBERT = Path(os.environ.get('CODEBERT', '/home/PublicData/PHY-data/resource/codebert-base'))
DEVIGN = DATA_ROOT/'devign/croft_consistent_unique.json'
DATASETS = ('reveal', 'devign', 'diversevul')
SEEDS = (42, 1234, 123456)
RATES = (5, 10, 30)
SPLITS = Path('splits')
PREPARED = Path('data')


@dataclass(frozen=True)
class Function:
    source_row: int
    code: str
    label: int
    project: str = ''
    commit: str = ''


def read_functions(path):
    with path.open(encoding='utf-8') as stream:
        rows = [Function(**json.loads(line)) for line in stream]
    if (not rows or len({r.source_row for r in rows}) != len(rows)
            or {r.label for r in rows} != {0, 1} or any(not r.code.strip() for r in rows)):
        raise ValueError(f'Invalid labeled functions in {path}')
    return rows


def split_ids(dataset):
    parts = {part: [] for part in ('train', 'valid', 'test')}
    for row in read_csv(SPLITS/dataset/'splits.csv'):
        parts[row['split']].append(int(row['source_row']))
    if len(set().union(*parts.values())) != sum(map(len, parts.values())):
        raise ValueError('Duplicate source ID or overlapping partitions')
    return parts


def labels_for(dataset, seed, rate):
    path = SPLITS/dataset/f'seed{seed}'/f'label{rate}.csv'
    rows = read_csv(path)
    labels = {int(r['source_row']): int(r['label']) for r in rows}
    if len(labels) != len(rows) or set(labels.values()) != {0, 1}:
        raise ValueError(f'Invalid paper budget in {path}')
    return labels


def raw_functions(dataset, wanted):
    if dataset == 'reveal':
        i = 0
        for label, name in enumerate(('non-vulnerables.json', 'vulnerables.json')):
            with (DATA_ROOT/'reveal'/name).open(encoding='utf-8') as f:
                for item in json.load(f):
                    i += 1
                    if i in wanted:
                        yield Function(i, item['code'].strip(), label, item['project'])
    elif dataset == 'devign':
        with DEVIGN.open(encoding='utf-8') as f:
            for item in json.load(f):
                i = int(item['uid'])+1
                if i in wanted:
                    yield Function(i, item['func'].strip(), int(item['target']), item['project'], item['commit_id'])
    elif dataset == 'diversevul':
        with (DATA_ROOT/'diversevul/diversevul_20230702.json').open(encoding='utf-8') as f:
            for i, line in enumerate(f, 1):
                if i in wanted:
                    item = json.loads(line)
                    yield Function(i, item['func'].strip(), int(item['target']), item['project'], item['commit_id'])
    else:
        raise ValueError(dataset)


def dataset_rows(dataset):
    parts = split_ids(dataset)
    wanted = set().union(*parts.values())
    rows = list(raw_functions(dataset, wanted))
    index = {row.source_row: i for i, row in enumerate(rows)}
    if len(rows) != len(wanted) or index.keys() != wanted or list(index) != sorted(wanted):
        raise ValueError(f'Raw source IDs or order do not match the published split for {dataset}')
    return rows, {s: [index[i] for i in ids] for s, ids in parts.items()}
