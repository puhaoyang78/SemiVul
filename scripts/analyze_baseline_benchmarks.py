"""Post-training audit of prediction transitions and pseudo-label exposure."""

import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import matthews_corrcoef

from scripts.run_baseline_benchmarks import DATASETS, OUTPUT, completed
from scripts.run_factorial import dataset_rows
from scripts.run_icvul import read_csv, write_csv, write_json
from src.evaluation import evaluate


SSL = ('standard', 'pilot', 'ssvd')
MODELS = ('supervised', *SSL)
TEACHERS = {'standard': 'teacher', 'pilot': 'pilot_teacher', 'ssvd': 'ssvd_teacher'}
METRICS = ('mcc', 'f1', 'precision', 'recall', 'roc_auc', 'pr_auc')
SUMMARY = OUTPUT.parent / 'analysis'


def audit_code(splits):
    labels_by_code = defaultdict(set)
    for records in splits.values():
        for label, _, code in records:
            labels_by_code[code].add(label)
    seen_in_train = {code for _, _, code in splits['train']}
    training_groups = {group for _, group, _ in splits['train'] if group}
    return {
        'conflicting_texts': sum(len(labels) == 2 for labels in labels_by_code.values()),
        'splits': {
            part: {'label_count': dict(Counter(y for y, _, _ in records)),
                   'label_count_conflicting_text': dict(Counter(y for y, _, s in records if len(labels_by_code[s]) == 2)),
                   'same_text_in_train': dict(Counter(y for y, _, s in records if s in seen_in_train)),
                   'same_group_in_train': dict(Counter(y for y, g, _ in records if g in training_groups))}
            for part, records in splits.items()
        },
    }


def audit_release():
    source = Path('baselines/PILOT/dataset/Reveal.zip')
    native = OUTPUT.parent / 'official_pilot_reveal'
    with ZipFile(source) as archive:
        splits = {
            part: [(int(y), group, ' '.join(code.split())) for y, group, code in
                   (line.split('<CODESPLIT>', 2) for line in archive.read(file).decode('ISO-8859-1').splitlines())]
            for part, file in (('train', 'train.txt'), ('valid', 'valid.txt'), ('test', 'test.txt'))
        }
    audit = audit_code(splits)
    train = splits['train']
    previous = {y: set() for y in (0, 1)}
    rounds = []
    labels = native / 'labels'
    for paths in [(labels / 'indexes_rn.txt', labels / 'indexes_la.txt'),
                  *((path, labels / path.name.replace('indexes_rn', 'indexes_la'))
                    for path in sorted(labels.glob('indexes_rn_[0-9]*.txt')))]:
        if not all(path.is_file() for path in paths):
            continue
        additions = {}
        for y, path in enumerate(paths):
            assigned = {int(i) for i in path.read_text().splitlines()}
            additions[y] = dict(Counter(train[i][0] for i in assigned - previous[y]))
            previous[y] = assigned
        rounds.append(additions)
    audit['assignment_additions_by_reference_class'] = rounds
    for stage, pos, neg in (('distance', None, 'indexes_rn.txt'), ('final', 'indexes_la_last.txt', 'indexes_rn_last.txt')):
        if not (native / 'labels' / neg).is_file():
            continue
        reference = {int(i) for i in (native / 'labels' / 'indexes_la.txt').read_text().splitlines()}
        negatives = {int(i) for i in (native / 'labels' / neg).read_text().splitlines()}
        positives = ({int(i) for i in (native / 'labels' / pos).read_text().splitlines()} - reference
                     if pos else set())
        negatives_with_negative_label = {train[i][2] for i in negatives if train[i][0] == 0}
        audit[stage] = {'true_positive_labels': len(reference),
                        'pseudo_negative_reference_counts': dict(Counter(train[i][0] for i in negatives)),
                        'pseudo_positive_reference_counts': dict(Counter(train[i][0] for i in positives)),
                        'wrong_negatives_with_correct_negative_twin': sum(train[i][0] == 1 and
                            train[i][2] in negatives_with_negative_label for i in negatives),
                        'pseudo_label_overlap': len(positives & negatives)}
    test_predictions = native / 'final/test_predictions.csv'
    if test_predictions.is_file():
        test = splits['test']
        scores = read_csv(test_predictions)
        if len(test) != len(scores) or any((group, y) != (r['source_row'], int(r['label']))
                                           for (y, group, _), r in zip(test, scores, strict=True)):
            raise ValueError('Official PILOT test predictions do not match the release order')
        y = np.asarray([label for label, _, _ in test])
        p = np.asarray([float(r['probability']) for r in scores])
        seen = {c for _, _, c in train}
        novel = np.asarray([c not in seen for _, _, c in test])
        audit['native_test_at_0.5'] = evaluate(y, p, 0.5)
        audit['native_test_without_train_text_copy_at_0.5'] = {
            'samples': int(novel.sum()), 'positive': int(y[novel].sum()), **evaluate(y[novel], p[novel], 0.5)
        }
    return audit


def read_predictions(path, name):
    if not completed(path, name):
        return None
    metrics = json.loads((path / f'{name}.json').read_text())
    test = {int(r['source_row']): (int(r['label']), float(r['probability']))
            for r in read_csv(path / f'{name}_predictions.csv') if r['split'] == 'test'}
    return metrics, test


def pseudo_rounds(path, name, truth, eligible):
    times_wrong, wrong_draws, times_selected = Counter(), Counter(), Counter()
    body, seen, ever_correct = [], set(), set()
    for file in sorted(path.glob(f'{name}_round*.csv')):
        round_no = int(file.stem.rsplit('round', 1)[1])
        records = read_csv(file)
        pseudo, labels, current = [], [], {}
        counts = Counter()
        for r in records:
            source = int(r['source_row'])
            if source not in eligible:
                raise ValueError(f'{file} contains sample {source} outside the hidden pool')
            seen.add(source)
            y = int(r['prediction'])
            n = int(r['times_selected'])
            if n:
                counts[y] += n
                times_selected[source] += 1
                current[source] = y
                if y != truth[source]:
                    times_wrong[source] += 1
                    wrong_draws[source] += n
                else:
                    ever_correct.add(source)
                pseudo.extend([y] * n)
                labels.extend([truth[source]] * n)
        pred, ref = np.asarray(pseudo), np.asarray(labels)
        correct = pred == ref
        latest_error = {source for source, y in current.items() if y != truth[source]}
        body.append((round_no, len(records), len(pred), len(current), counts[1], counts[0],
                     float(correct.mean()) if len(pred) else None,
                     1 - len(latest_error) / len(current) if current else None,
                     float(correct[pred == 1].mean()) if counts[1] else None,
                     float(correct[pred == 0].mean()) if counts[0] else None,
                     float(correct[pred == 1].sum() / (ref == 1).sum()) if np.any(ref == 1) else None,
                     matthews_corrcoef(ref, pred) if len(pred) else None,
                     sum(truth[i] for i in current), len(times_selected), len(latest_error)))
    return body, seen, times_selected, ever_correct, times_wrong, wrong_draws


def main():
    SUMMARY.mkdir(parents=True, exist_ok=True)
    source_audit = {'pilot_release_reveal': audit_release()}
    metrics_rows, transition_rows, overlap_rows, round_rows, pool_rows = [], [], [], [], []
    common_rows, metadata_rows, repeat_rows, rank_overlap_rows, rank_examples = [], [], [], [], []
    flip_rows, uncovered_rows, novel_test_rows = [], [], []
    for dataset in DATASETS:
        root = OUTPUT / dataset
        if not (root / 'input_lengths.csv').is_file():
            continue
        rows, splits = dataset_rows(dataset)
        text = {i: ' '.join(rows[i].code.split()) for ids in splits.values() for i in ids}
        source_audit[dataset] = audit_code({name: [(rows[i].label, rows[i].source_group or rows[i].commit, text[i])
                                                 for i in ids] for name, ids in splits.items()})
        normal = {text[i] for i in text if rows[i].label == 0}
        ambiguous = normal & {text[i] for i in text if rows[i].label == 1}
        train_texts = {text[i] for i in splits['train']}
        ambiguous_test = {rows[i].source_row for i in splits['test'] if text[i] in ambiguous}
        train_copies = {rows[i].source_row for i in splits['test'] if text[i] in train_texts}
        del normal, ambiguous, train_texts, text
        by_source = {r.source_row: r for r in rows}
        truth = {i: r.label for i, r in by_source.items()}
        lengths = {int(r['source_row']): int(r['input_tokens']) for r in read_csv(root / 'input_lengths.csv')}
        train_sources = {rows[i].source_row for i in splits['train']}
        test_sources = {rows[i].source_row for i in splits['test']}
        for seed_path in sorted(root.glob('seed*')):
            seed = int(seed_path.name.removeprefix('seed'))
            full = read_predictions(seed_path, 'full')
            for path in sorted(seed_path.glob('label*')):
                if not (path / 'labeled.csv').is_file():
                    continue
                percent = int(path.name.removeprefix('label'))
                key = dataset, seed, percent
                labels = {int(r['source_row']): int(r['label']) for r in read_csv(path / 'labeled.csv')}
                errors = {}
                by_method_scores = {}
                supervised = read_predictions(path, 'supervised')
                for name in (*MODELS, 'full'):
                    result = full if name == 'full' else read_predictions(path, name)
                    if result is None:
                        continue
                    metrics, test = result
                    if set(test) != test_sources or any(y != truth[i] for i, (y, _) in test.items()):
                        raise ValueError(f'{path}/{name} test IDs or labels differ from the current split')
                    visible = train_sources if name == 'full' else (
                        {i for i, y in labels.items() if y} if name == 'pilot' else labels)
                    npos = sum(truth[i] for i in visible)
                    metrics_rows.append((*key, name, npos, len(visible) - npos,
                                         *(metrics['test'][m] for m in METRICS), metrics['threshold'],
                                         *((metrics['test'][m] - supervised[0]['test'][m] if supervised else None)
                                           for m in ('mcc', 'pr_auc'))))
                    if train_copies:
                        novel_y, novel_p = zip(*(pair for i, pair in test.items() if i not in train_copies), strict=True)
                        novel = evaluate(novel_y, np.asarray(novel_p), metrics['threshold'])
                        novel_test_rows.append((*key, name, len(novel_y), sum(novel_y), metrics['threshold'],
                                                *(novel[m] for m in METRICS)))
                    errors[name] = {i for i, (y, p) in test.items() if (p >= metrics['threshold']) != y}
                    if name in SSL:
                        by_method_scores[name] = {i: p for i, (_, p) in test.items()}
                    teacher = read_predictions(path, TEACHERS.get(name, 'teacher')) if name != 'full' else None
                    for parent, parent_result in (('teacher', teacher), ('supervised', supervised)):
                        if parent_result is None or name == 'supervised' and parent == 'supervised':
                            continue
                        base, base_test = parent_result
                        old = {i for i, (y, p) in base_test.items() if (p >= base['threshold']) != y}
                        wrong = errors[name]
                        new_errors = wrong - old
                        fixed_errors = old - wrong
                        for label in (0, 1):
                            transition_rows.append((*key, name, parent, label,
                                                    sum(truth[i] == label for i in test_sources),
                                                    sum(truth[i] == label for i in new_errors),
                                                    sum(truth[i] == label for i in fixed_errors),
                                                    sum(truth[i] == label for i in old & wrong)))
                        if name in SSL:
                            for changed, transition in ((new_errors, 'correct_to_wrong'), (fixed_errors, 'wrong_to_correct')):
                                flip_rows.extend((*key, name, parent, i, truth[i], transition, base_test[i][1], test[i][1])
                                                 for i in sorted(changed))
                for left, right in combinations(SSL, 2):
                    if left in errors and right in errors:
                        shared = errors[left] & errors[right]
                        union = errors[left] | errors[right]
                        overlap_rows.append((*key, left, right, len(shared), len(union), sum(truth[i] for i in shared)))
                if all(n in errors for n in SSL):
                    shared = set.intersection(*(errors[n] for n in SSL))
                    for label in (0, 1):
                        ids = [i for i in test_sources if truth[i] == label]
                        quota = len(ids) // 4
                        direction = 1 if label else -1
                        tails = [set(sorted(ids, key=lambda i: (direction * by_method_scores[n][i], i))[:quota])
                                 for n in SSL]
                        common_tail = set.intersection(*tails)
                        rank_overlap_rows.append((*key, label, len(ids), quota, len(common_tail),
                                                  *(len(left & right) for left, right in combinations(tails, 2))))
                        for i in sorted(common_tail):
                            row = by_source[i]
                            rank_examples.append((*key, i, label, row.project, row.commit, '|'.join(row.cwes),
                                                  lengths[i], *(by_method_scores[n][i] for n in SSL)))
                    for group, ids in (('common_error', shared), ('test', test_sources)):
                        for label in (0, 1):
                            subset = [by_source[i] for i in ids if truth[i] == label]
                            for field, values in (
                                ('project', (r.project for r in subset)), ('commit', (r.commit for r in subset)),
                                ('cwe', (r.cwes for r in subset)), ('at_token_budget', (lengths[r.source_row] == 512 for r in subset)),
                                ('conflicting_text_label', (r.source_row in ambiguous_test for r in subset)),
                                ('text_in_train', (r.source_row in train_copies for r in subset)),
                            ):
                                n = sum(bool(x) for x in values)
                                metadata_rows.append((*key, group, label, field, len(subset), n))
                            projects = Counter(r.project or '(missing)' for r in subset)
                            for project, n in projects.items():
                                metadata_rows.append((*key, group, label, f'project={project}', len(subset), n))
                            for cwe, n in Counter(cwe for r in subset for cwe in r.cwes).items():
                                metadata_rows.append((*key, group, label, f'cwe={cwe}', len(subset), n))
                    for i in sorted(shared):
                        r = by_source[i]
                        common_rows.append((*key, i, r.label, r.project, r.commit, '|'.join(r.cwes),
                                            len(r.code), r.code.count('\n') + 1, lengths[i],
                                            i in ambiguous_test, i in train_copies,
                                            i in errors.get('supervised', ())))
                coverage = {}
                for name in SSL:
                    observed = {i for i, y in labels.items() if name != 'pilot' or y}
                    eligible = train_sources - observed
                    body, seen, selected, correct, wrong, draws = pseudo_rounds(path, name, truth, eligible)
                    coverage[name] = seen, selected, correct
                    round_rows.extend((*key, name, *stage) for stage in body)
                    if body:
                        for label in (0, 1):
                            sub = {i for i in eligible if truth[i] == label}
                            pool_rows.append((*key, name, label, len(sub), len(sub & seen), len(sub & selected.keys()),
                                              len(sub & correct), sum(wrong[i] > 0 for i in sub), sum(wrong[i] > 1 for i in sub),
                                              sum(draws[i] > 1 for i in sub)))
                        for i in wrong:
                            if wrong[i] > 1 or draws[i] > 1:
                                repeat_rows.append((*key, name, i, truth[i], selected[i], wrong[i], draws[i]))
                if all(name in errors for name in SSL):
                    effective = set.union(*(coverage[name][2] for name in SSL))
                    for i in sorted(train_sources - labels.keys() - effective):
                        if truth[i] == 1:
                            r = by_source[i]
                            states = ('wrong_only' if i in selected else 'unselected' if i in seen else 'unscored'
                                      for seen, selected, _ in (coverage[name] for name in SSL))
                            uncovered_rows.append((*key, i, r.project, r.commit, '|'.join(r.cwes), *states))
    prefix = ('dataset', 'seed', 'label_pct')
    tables = {
        'metrics': (('method', 'visible_positive', 'visible_negative', *METRICS, 'validation_threshold',
                     'delta_mcc_vs_supervised', 'delta_pr_auc_vs_supervised'), metrics_rows),
        'test_without_train_text_copies': (('method', 'samples', 'reference_positives', 'validation_threshold',
                                            *METRICS), novel_test_rows),
        'transitions': (('method', 'reference', 'label', 'n_test', 'correct_to_wrong', 'wrong_to_correct',
                         'wrong_both'), transition_rows),
        'prediction_flips': (('method', 'reference', 'source_row', 'label', 'transition',
                              'reference_probability', 'final_probability'), flip_rows),
        'error_overlap': (('method_left', 'method_right', 'common_errors', 'union_errors', 'common_false_negatives'),
                          overlap_rows),
        'common_errors': (('source_row', 'label', 'project', 'commit', 'cwe', 'chars', 'lines', 'input_tokens',
                           'conflicting_text_label', 'text_in_train', 'supervised_also_wrong'), common_rows),
        'error_metadata': (('subset', 'label', 'field', 'total', 'count'), metadata_rows),
        'pseudo_rounds': (('method', 'round', 'scored', 'selected_draws', 'unique', 'pseudo_positive',
                           'pseudo_negative', 'accuracy', 'unique_accuracy', 'positive_accuracy', 'negative_accuracy',
                           'recall_within_selected_draws', 'mcc', 'reference_positives_unique',
                           'unique_selected_so_far', 'unique_errors'), round_rows),
        'pool_coverage': (('method', 'label', 'unlabeled', 'ever_scored', 'ever_selected', 'ever_correctly_labeled', 'ever_wrong',
                           'repeated_wrong_across_rounds', 'repeated_wrong_draws'), pool_rows),
        'shared_uncovered_positives': (('source_row', 'project', 'commit', 'cwe', *SSL), uncovered_rows),
        'repeated_errors': (('method', 'source_row', 'label', 'selected_rounds', 'wrong_rounds', 'wrong_draws'),
                            repeat_rows),
        'rank_error_overlap': (('label', 'class_size', 'tail_size_per_method', 'common_tail',
                               'standard_pilot', 'standard_ssvd', 'pilot_ssvd'), rank_overlap_rows),
        'rank_common_examples': (('source_row', 'label', 'project', 'commit', 'cwe', 'input_tokens',
                                  'standard_probability', 'pilot_probability', 'ssvd_probability'), rank_examples),
    }
    for name, (columns, body) in tables.items():
        write_csv(SUMMARY / f'{name}.csv', (*prefix, *columns), body)
        print(name, len(body), flush=True)
    write_json(SUMMARY / 'source_audit.json', source_audit)

    paired = ('delta_mcc_vs_supervised', 'delta_pr_auc_vs_supervised')
    columns = (*METRICS, *paired)
    by_method = defaultdict(list)
    for row in metrics_rows:
        dataset, _, percent, method, _, _, *vals = row
        by_method[dataset, percent, method].append((*vals[:len(METRICS)], *vals[-len(paired):]))

    def statistics(values):
        observed = [value for value in values if value is not None]
        return (np.mean(observed) if observed else None,
                np.std(observed, ddof=1) if len(observed) > 1 else None)

    write_csv(SUMMARY / 'across_seeds.csv', ('dataset', 'label_pct', 'method', 'seeds',
              *(f'{metric}_{stat}' for metric in columns for stat in ('mean', 'sd'))),
              ((*key, len(vectors), *(value for scores in zip(*vectors, strict=True) for value in statistics(scores)))
               for key, vectors in sorted(by_method.items())))


if __name__ == '__main__':
    main()
