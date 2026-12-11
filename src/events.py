import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from src.data import DATA_ROOT, Function, ICVUL, load_icvul


DIVERSEVUL = DATA_ROOT / 'diversevul/diversevul_20230702.json'
BIGVUL = DATA_ROOT / 'bigvul/MSR_data_cleaned.csv'
DIVERSE_METADATA = DIVERSEVUL.with_name('diversevul_20230702_metadata.json')
DIVERSE_SPLIT = Path('results/event_runs/diversevul')
CVE_PATTERN = re.compile(r'\bCVE-\d{4}-\d{4,}\b', re.IGNORECASE)
CWE_PATTERN = re.compile(r'\bCWE-[1-9]\d*\b', re.IGNORECASE)
COMMIT_PATTERN = re.compile(r'[0-9a-f]{7,64}')


def attached_cves(values):
    return tuple(sorted({cve for value in values for cve in CVE_PATTERN.findall(str(value).upper())}))


def event_keys(row, field):
    if field == 'cve':
        return row.cves
    return (row.commit,) if row.commit else ()


def load_bigvul(path=BIGVUL):
    csv.field_size_limit(128 * 1024 * 1024)
    rows = []
    raw_labels = Counter()
    empty = Counter()
    languages = Counter()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for number, record in enumerate(csv.DictReader(stream), 1):
            label = int(record['vul'])
            if label not in (0, 1):
                raise ValueError(f'Invalid BigVul label at record {number}')
            raw_labels[label] += 1
            code = (record['func_before'] or '').strip()
            if not code:
                empty[label] += 1
                continue
            commit = (record['commit_id'] or '').strip().lower()
            cwes = tuple(sorted(set(CWE_PATTERN.findall((record['CWE ID'] or '').upper()))))
            rows.append(Function(number, code, label, (record['project'] or '').strip(),
                                 commit if COMMIT_PATTERN.fullmatch(commit) else '', cwes,
                                 attached_cves((record['CVE ID'],))))
            languages[(record['lang'] or '').strip()] += 1
    return rows, {'raw_labels': dict(raw_labels), 'empty_function_labels': dict(empty),
                  'languages': dict(languages), 'cve_source': 'CSV CVE ID', 'cwe_source': 'CSV CWE ID'}


def load_event_data(dataset):
    if dataset == 'bigvul':
        return load_bigvul()
    if dataset == 'icvul':
        rows, counts = load_icvul(ICVUL)
        rows = [Function(r.source_row, r.code, r.label, r.project, r.commit, (), attached_cves(r.cves)) for r in rows]
        return rows, {**counts, 'cve_source': 'fix commit to CVE mapping table'}
    meta = defaultdict(set)
    metadata_cwes = defaultdict(set)
    audit = Counter()
    with DIVERSE_METADATA.open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                audit['blank_metadata_lines'] += 1
                continue
            r = json.loads(line)
            key = (r['project'].strip(), (r['commit_id'] or '').strip().lower())
            if COMMIT_PATTERN.fullmatch(key[1]):
                meta[key].update(attached_cves((r.get('CVE'),)))
                metadata_cwes[key].update(CWE_PATTERN.findall(str(r.get('CWE')).upper()))
            audit['metadata_rows'] += 1
    rows = []
    raw_labels = Counter()
    empty_labels = Counter()
    with DIVERSEVUL.open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                audit['blank_function_lines'] += 1
                continue
            r = json.loads(line)
            commit = (r['commit_id'] or '').strip().lower()
            if not COMMIT_PATTERN.fullmatch(commit):
                commit = ''
            key = (r['project'].strip(), commit)
            cves = tuple(sorted(meta.get(key, ())))
            if r['target'] not in (0, 1):
                raise ValueError(f'Invalid DiverseVul label at row {number}')
            raw_labels[r['target']] += 1
            if not (r['func'] or '').strip():
                empty_labels[r['target']] += 1
                continue
            audit['functions_linked_to_metadata'] += key in meta
            audit['positives_linked_to_metadata'] += key in meta and r['target'] == 1
            cwes = set(CWE_PATTERN.findall(str(r.get('cwe')).upper())).union(metadata_cwes.get(key, ()))
            rows.append(Function(number, r['func'].strip(), r['target'], key[0], commit, tuple(sorted(cwes)), cves))
    return rows, {**audit, 'raw_labels': dict(raw_labels), 'empty_function_labels': dict(empty_labels),
                  'metadata_commit_keys': len(meta),
                  'metadata_keys_with_cve': sum(bool(cves) for cves in meta.values()),
                  'cve_source': 'metadata JSONL joined on the recorded (project, commit_id)'}


def diverse_split():
    rows, _ = load_event_data('diversevul')
    by_source = {row.source_row: i for i, row in enumerate(rows)}
    splits = {'train': [], 'valid': [], 'test': []}
    with (DIVERSE_SPLIT / 'splits.csv').open(newline='', encoding='utf-8') as stream:
        for record in csv.DictReader(stream):
            splits[record['split']].append(by_source[int(record['source_row'])])
    expected = json.loads((DIVERSE_SPLIT / 'split_summary.json').read_text())
    members = [i for ids in splits.values() for i in ids]
    counts = {part: dict(Counter(str(rows[i].label) for i in ids)) for part, ids in splits.items()}
    if counts != expected['counts'] or len(set(members)) != len(members):
        raise ValueError('DiverseVul data does not match the saved isolated event split')
    return rows, splits
