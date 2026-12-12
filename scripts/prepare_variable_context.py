"""Prepare variable use sites independently of vulnerability labels."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from transformers import AutoTokenizer

from scripts.run_icvul import CODEBERT, write_json
from scripts.run_pnu import DATASETS, SEED, original_data
from src.variable_context import aligned_sites, bindings


OUTPUT = Path('results/pnu_context')


def prepare(dataset):
    out = OUTPUT / dataset / f'seed{SEED}' / 'label5'
    out.mkdir(parents=True, exist_ok=True)
    rows, splits, labeled = original_data(dataset)
    groups = {'l': sorted(labeled[5]), 'u': sorted(set(splits['train']) - labeled[5].keys()),
              'valid': sorted(splits['valid']), 'test': splits['test']}
    normalized = [' '.join(r.code.split()) for r in rows]
    membership = Counter(k for ids in groups.values() for k in {normalized[i] for i in ids})
    tokenizer = AutoTokenizer.from_pretrained(CODEBERT, local_files_only=True)
    special = set(tokenizer.all_special_ids)
    for group in ('l', 'u', 'valid'):
        path = out / f'{group}_sites.jsonl'
        if path.exists():
            continue
        begin = perf_counter()
        ids = groups[group]
        counts = Counter()
        tmp = path.with_suffix('.tmp')
        with tmp.open('w') as stream:
            for start in range(0, len(ids), 256):
                part = ids[start:start + 256]
                batch = tokenizer([rows[i].code for i in part], return_offsets_mapping=True,
                                  truncation=True, max_length=513)
                for i, tokens, offsets in zip(part, batch.input_ids, batch.offset_mapping, strict=True):
                    if membership[normalized[i]] > 1:
                        counts['overlap'] += 1
                        continue
                    if len(tokens) > 512:
                        counts['too_long'] += 1
                        continue
                    if special.intersection(tokens[1:-1]):
                        counts['special'] += 1
                        continue
                    reason, candidates = bindings(rows[i].code)
                    if not candidates:
                        counts[reason] += 1
                        continue
                    sites = aligned_sites(rows[i].code, offsets, candidates)
                    if not sites:
                        counts['unaligned'] += 1
                        continue
                    counts['eligible'] += 1
                    stream.write(json.dumps([rows[i].source_row, sites], separators=(',', ':')) + '\n')
        if sum(counts.values()) != len(ids) or not counts['eligible']:
            raise ValueError(f'Invalid filtering counts for {dataset}/{group}')
        report = dict(total=len(ids), counts=dict(counts), fraction=counts['eligible']/len(ids),
                      seconds=perf_counter() - begin)
        write_json(out / f'{group}_filter.json', report)
        tmp.replace(path)
        print(dataset, group, report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', choices=DATASETS, nargs='+')
    for name in parser.parse_args().datasets:
        prepare(name)
