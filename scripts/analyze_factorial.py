import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from scripts.run_factorial import SEEDS, TEACHERS
from scripts.run_icvul import read_csv, write_csv, write_json
from src.data import REVEAL, load_reveal, split_reveal
from src.evaluation import evaluate
from src.neighbors import nearest_statistics


METRICS = ('mcc', 'f1', 'roc_auc', 'pr_auc')
ARMS = ('A', 'B', 'C', 'D')
EFFECTS = {'C-A': (-1, 0, 1, 0), 'B-A': (-1, 1, 0, 0),
           'D-C': (0, 0, -1, 1), 'interaction': (1, -1, -1, 1)}


def read_json(path):
    return json.loads(path.read_text())


def save_table(out, name, rows):
    columns = list(rows[0])
    write_csv(out / f'{name}.csv', columns, ([row[key] for key in columns] for row in rows))


def summarize(records, keys):
    by_group = defaultdict(list)
    for item in records:
        by_group[tuple(item[k] for k in keys)].append(item)
    numeric = [k for k in records[0] if k not in (*keys, 'seed')]
    return [{**dict(zip(keys, group, strict=True)), 'n': len(items),
             **{f'{k}_mean': mean(row[k] for row in items) for k in numeric},
             **{f'{k}_sd': stdev(row[k] for row in items) if len(items) > 1 else None for k in numeric}}
            for group, items in sorted(by_group.items())]


def representation(vectors, rows):
    top = {r['query_class']: r for r in nearest_statistics(vectors, rows, ks=(10,), scopes=('all',))}
    result = {key: top['all'][key] for key in ('queries', 'project_agreement', 'project_random')}
    result['project_lift'] = result['project_agreement'] - result['project_random']
    for label in ('negative', 'positive'):
        r = top[label]
        result[f'{label}_queries'] = r['queries']
        result[f'{label}_agreement'] = r['label_agreement']
        result[f'{label}_project_matched_random'] = r['label_random_project_matched']
    result['balanced_label_agreement'] = mean(result[f'{k}_agreement'] for k in ('negative', 'positive'))
    result['balanced_project_matched_random'] = mean(result[f'{k}_project_matched_random'] for k in ('negative', 'positive'))
    result['balanced_label_lift'] = result['balanced_label_agreement'] - result['balanced_project_matched_random']
    return result


def reveal_unique_test():
    rows = load_reveal(REVEAL)
    splits = split_reveal(rows, 42)
    text = [' '.join(row.code.split()) for row in rows]
    development = {text[i] for i in splits['train'] + splits['valid']}
    test_count = Counter(text[i] for i in splits['test'])
    return {rows[i].source_row for i in splits['test'] if text[i] not in development and test_count[text[i]] == 1}


def run(out, cases):
    out.mkdir(parents=True, exist_ok=True)
    performance, effects, pseudo, embeddings, rep_effects = [], [], [], [], []
    unique_test = reveal_unique_test()
    for experiment in cases:
        dataset = read_json(experiment / 'run.json')['dataset']
        rows = read_csv(experiment / 'representation_rows.csv')
        for seed in SEEDS:
            seed_dir = experiment / f'seed{seed}'
            key = {'dataset': dataset, 'seed': seed}
            metrics, local_reps = {}, {}
            for arm in (*TEACHERS, *ARMS):
                trained = read_json(seed_dir / f'{arm}.json')
                metrics[arm] = {split: trained[split] for split in ('valid', 'test')}
                if dataset == 'reveal':
                    prediction = [r for r in read_csv(seed_dir / f'{arm}_predictions.csv')
                                  if r['split'] == 'test' and int(r['source_row']) in unique_test]
                    metrics[arm]['test_unique'] = evaluate([int(r['label']) for r in prediction],
                                                           np.array([float(r['probability']) for r in prediction]),
                                                           trained['threshold'])
                for split, values in metrics[arm].items():
                    performance.append({**key, 'model': arm, 'split': split,
                                        **{m: values[m] for m in METRICS}})
                local_reps[arm] = representation(np.load(seed_dir / f'{arm}_cls.npy'), rows)
                embeddings.append({**key, 'model': arm, **local_reps[arm]})
            for name, weights in EFFECTS.items():
                for split in metrics['A']:
                    effects.append({**key, 'split': split, 'comparison': name,
                                    **{m: sum(w * metrics[arm][split][m] for w, arm in zip(weights, ARMS, strict=True))
                                       for m in METRICS}})
            rep_effects.append({**key, 'teacher_label_lift_delta': local_reps['teacher_SupCon']['balanced_label_lift']
                                - local_reps['teacher_BCE']['balanced_label_lift'],
                                'teacher_project_agreement_delta': local_reps['teacher_SupCon']['project_agreement']
                                - local_reps['teacher_BCE']['project_agreement']})
            for teacher in TEACHERS:
                data = read_json(seed_dir / f'{teacher}_pseudo.json')
                if data['status'] != 'complete':
                    raise ValueError(f'{dataset} seed {seed} {teacher} did not meet its pseudo-label quota')
                pseudo.append({**key, 'teacher': teacher,
                               **{m: data['selected_metrics'][m] for m in ('accuracy', 'precision', 'recall', 'mcc')},
                               'selected_positive_recall_over_pool': data['pool_positive_recall'],
                               'pool_roc_auc': data['pool_metrics']['roc_auc']})
    for name, records, keys in [('performance', performance, ('dataset', 'model', 'split')),
                                ('effects', effects, ('dataset', 'split', 'comparison')),
                                ('pseudo_labels', pseudo, ('dataset', 'teacher')),
                                ('representation', embeddings, ('dataset', 'model')),
                                ('teacher_representation_effects', rep_effects, ('dataset',))]:
        save_table(out, f'{name}_seed', records)
        save_table(out, name, summarize(records, keys))
    decision = {}
    for dataset in sorted({x['dataset'] for x in effects}):
        heldout = [x for x in effects if x['dataset'] == dataset and x['comparison'] == 'interaction' and x['split'] == 'test']
        label = [x['teacher_label_lift_delta'] for x in rep_effects if x['dataset'] == dataset]
        positive = {metric: sum(x[metric] > 0 for x in heldout) for metric in METRICS}
        decision[dataset] = {'positive_teacher_label_lift_seeds': sum(x > 0 for x in label),
                             'positive_interaction_seeds': positive,
                             'meets_gate': all(x > 0 for x in label) and all(positive[k] == len(SEEDS)
                                                                           for k in ('mcc', 'pr_auc'))}
    write_json(out / 'decision.json', decision)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Aggregate paired factorial outcomes and representation diagnostics')
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.runs)
