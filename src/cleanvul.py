import csv
import re
from collections import Counter
from dataclasses import dataclass
from math import log1p
from pathlib import Path
from random import Random

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from src.data import DATA_ROOT, Function


CLEANVUL = DATA_ROOT / 'cleanvul'
CVE = re.compile(r'\bCVE-\d{4}-\d{4,}\b', re.IGNORECASE)
COMMIT = re.compile(r'(.+?)/(?:commit|commits)/([\da-f]{7,40})(?:[/?#].*)?$', re.IGNORECASE)


@dataclass(frozen=True)
class Pair:
    source_id: int
    score: int
    project: str
    commit: str
    cves: tuple[str, ...]
    before: str
    after: str


def normalized(code):
    return ' '.join(code.split())


def load_pairs(path=CLEANVUL):
    pairs = []
    audit = {}
    csv.field_size_limit(10_000_000)
    for score in range(1, 5):
        counts = Counter()
        with (Path(path) / f'vulnerability_score_{score}.csv').open(newline='', encoding='utf-8-sig') as stream:
            for i, row in enumerate(csv.DictReader(stream), 1):
                counts['all'] += 1
                if int(row['vulnerability_score']) != score:
                    raise ValueError(f'Unexpected score in tier {score}, row {i}')
                if row['extension'].strip().lower().lstrip('.') not in ('c', 'cpp'):
                    continue
                counts['c_cpp'] += 1
                before, after = row['func_before'].strip(), row['func_after'].strip()
                if not before or not after or normalized(before) == normalized(after):
                    counts['empty_or_identical'] += 1
                    continue
                match = COMMIT.fullmatch(row['commit_url'].strip())
                if not match:
                    raise ValueError(f'Unable to identify commit in score {score}, row {i}')
                project, commit = match.groups()
                structured = set(CVE.findall(row['cve_id'].upper()))
                cves = structured | set(CVE.findall(row['commit_msg'].upper()))
                counts['structured_cve'] += bool(structured)
                counts['known_cve_including_message'] += bool(cves)
                pairs.append(Pair(score * 100_000 + i, score, project.lower(), commit.lower(), tuple(sorted(cves)),
                                  before, after))
                counts['retained'] += 1
        audit[score] = dict(counts)
    return pairs, audit


def pair_keys(pair):
    return [('commit', pair.commit), *(('cve', cve) for cve in pair.cves),
            ('code', normalized(pair.before)), ('code', normalized(pair.after))]


def grouped_split(pairs):
    # Whole before/after rows are indivisible. Shared commits, CVEs or code
    # merge their connected components across all four score tiers.
    parent = list(range(len(pairs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, pair in enumerate(pairs):
        for key in pair_keys(pair):
            prior = seen.setdefault(key, i)
            parent[find(i)] = find(prior)
    groups = np.asarray([find(i) for i in range(len(pairs))])
    high = np.asarray([i for i, pair in enumerate(pairs) if pair.score == 4])
    holdouts = GroupShuffleSplit(n_splits=256, test_size=.2, random_state=42)
    halves = GroupShuffleSplit(n_splits=1, test_size=.5, random_state=42)
    best = None
    for _, holdout in holdouts.split(high, groups=groups[high]):
        valid, test = next(halves.split(holdout, groups=groups[high[holdout]]))
        distance = abs(len(valid) - .1 * len(high)) + abs(len(test) - .1 * len(high))
        if best is None or distance < best[0]:
            best = distance, set(groups[high[holdout[valid]]]), set(groups[high[holdout[test]]])
    split = {'train': [], 'valid': [], 'test': []}
    for i, group in enumerate(groups):
        part = 'valid' if group in best[1] else 'test' if group in best[2] else 'train'
        split[part].append(i)
    return split


def matching_additions(pairs, train, seed):
    rng = Random(seed)
    by_score = {score: [i for i in train if pairs[i].score == score] for score in range(1, 5)}
    initial = rng.sample(by_score[4], round(.1 * len(by_score[4])))
    high = sorted(set(by_score[4]) - set(initial))
    low = by_score[1] + by_score[2]
    tier3 = by_score[3].copy()
    rng.shuffle(tier3)
    anchors = tier3[:min(len(tier3), len(high), len(low))]
    if not anchors:
        raise ValueError('No equal-size augmentation sets are feasible')
    sizes = [log1p((len(pair.before.split()) + len(pair.after.split())) / 2) for pair in pairs]

    def match(candidates):
        unique = {i: None for i in candidates}
        chosen = {}
        for anchor in anchors:
            project = pairs[anchor].project
            same = [i for i in unique if pairs[i].project == project]
            if same:
                chosen[anchor] = min(same, key=lambda i: abs(sizes[i] - sizes[anchor]))
                unique.pop(chosen[anchor])
        for anchor in anchors:
            if anchor not in chosen:
                chosen[anchor] = min(unique, key=lambda i: abs(sizes[i] - sizes[anchor]))
                unique.pop(chosen[anchor])
        return [chosen[i] for i in anchors]

    return initial, {'score3': anchors, 'score12': match(low), 'more_clean': match(high)}


def to_functions(pairs):
    return [Function(2 * pair.source_id + side, code, 1 - side, pair.project, pair.commit, (), pair.cves)
            for pair in pairs for side, code in enumerate((pair.before, pair.after))]
