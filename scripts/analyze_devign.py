"""Post-selection Devign diagnostics. No model is trained or selected here."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.summarize import BASE, METHODS, ROOT
from src.data import SEEDS, dataset_rows
from src.evaluation import budgeted_ranking, fpr_threshold, measures, validation_threshold
from src.io_utils import read_csv, table


def probabilities(row, paths, rows, parts):
    method = row['method']
    if method in METHODS.values():
        key = next(k for k, v in METHODS.items() if v == method)
        folder = ROOT/f"crossvul/devign/seed{row['seed']}/label{row['percent']}"/key
        records = {s: read_csv(folder/f'{s}.csv') for s in ('valid','test')}
    else:
        source = 'SSVD' if method == 'SSVD teacher only' else method
        values = read_csv(Path(paths[row['seed'], row['percent'], source]))
        records = {s: [r for r in values if r['split']==s] for s in ('valid','test')}
    for split, values in records.items():
        by_id = {int(r['source_row']): r for r in values}
        indices = parts[split]
        if len(by_id) != len(indices) or len(values) != len(indices):
            raise ValueError(f'Prediction membership error in {method}')
        aligned = [by_id[rows[i].source_row] for i in indices]
        if [int(r['label']) for r in aligned] != [rows[i].label for i in indices]:
            raise ValueError(f'Prediction label mismatch in {method}')
        yield np.array([float(r['probability']) for r in aligned])


def describe(group, subset, mask, test):
    selected = [r for flag, r in zip(mask, test, strict=True) if flag]
    return dict(**group, subset=subset, n=len(selected), positives=sum(r.label for r in selected),
                median_characters=np.median([len(r.code) for r in selected]) if selected else None,
                median_lines=np.median([len(r.code.splitlines()) for r in selected]) if selected else None,
                projects=json.dumps(Counter(r.project for r in selected), sort_keys=True),
                commits=len({r.commit for r in selected}))


def averages(records, groups, fields):
    bins = defaultdict(list)
    for row in records:
        bins[tuple(row[k] for k in groups)].append(row)
    result = []
    for key, values in bins.items():
        seeds = [v['seed'] for v in values]
        if len(set(seeds)) != len(values):
            raise ValueError(f'Duplicate Devign seed in {key}')
        row = dict(zip(groups, key))
        row.update(n_seeds=len(seeds), seeds=','.join(seeds))
        for field in fields:
            x = [v[field] for v in values]
            row[field] = np.mean(x)
            row[field+'_sd'] = np.std(x, ddof=1) if len(x)>1 else None
        result.append(row)
    return result


def main():
    rows, parts = dataset_rows('devign')
    valid = np.array([rows[i].label for i in parts['valid']])
    test = [rows[i] for i in parts['test']]
    truth = np.array([r.label for r in test])
    paths = {(r['seed'],r['percent'],r['method']): r['predictions']
             for r in read_csv(ROOT/'formal/seed_runs.csv') if r['dataset']=='devign'}
    thresholds, distributions, budgets, features = [], [], [], []
    consensus, by_seed = defaultdict(dict), defaultdict(dict)
    for row in read_csv(ROOT/'per_seed.csv'):
        if row['dataset'] != 'devign':
            continue
        group = {k: row[k] for k in ('method','percent','seed')}
        v, p = probabilities(row, paths, rows, parts)
        mcc = validation_threshold(valid, v)
        if mcc != float(row['threshold']):
            raise ValueError(f'Validation threshold mismatch in {group}')
        by_seed[row['method'], row['percent']][int(row['seed'])] = p
        for rule, threshold in [('MCC',mcc), ('F1',validation_threshold(valid, v, maximize_f1=True)), ('0.5',.5)]:
            metrics = measures(truth, p, threshold)
            if rule == 'MCC':
                for k in ('tn', 'fp', 'fn', 'tp', 'f1', 'mcc', 'pr_auc'):
                    if not np.isclose(metrics[k], float(row[k]), rtol=0, atol=1e-12):
                        raise ValueError(f'Primary test {k} mismatch in {group}')
            recall = metrics['recall']
            fpr = metrics['fp']/(metrics['fp']+metrics['tn'])
            # Same class-conditional rates at counterfactual prevalences.
            adjusted = {f'f1_at_{n}pct': 2*n*recall/(n*(1+recall)+(100-n)*fpr) for n in (5,10,50)}
            thresholds.append(dict(**group, decision=rule, **metrics, **adjusted))
        for y in (0, 1):
            a = p[truth==y]
            distributions.append(dict(**group, label=y, n=len(a), mean=a.mean(), sd=a.std(ddof=1),
                                      **{f'p{q}': np.percentile(a,q) for q in (1,10,25,50,75,90,99)},
                                      below_01=(a<.1).mean(), above_09=(a>=.9).mean()))
        rank = budgeted_ranking(truth, p)
        cutoff = fpr_threshold(valid, v, 100)
        budgets.append(dict(**group, **rank, **{f'hits_{k}': rank[f'top_{k}_recall']*truth.sum() for k in (50,100,200)},
                            validation_fpr_threshold=cutoff, realized_fpr=(p[truth==0]>=cutoff).mean(),
                            realized_recall=(p[truth==1]>=cutoff).mean()))
        for label, mask in [('high_tp',(p>=.9)&(truth==1)), ('high_fp',(p>=.9)&(truth==0))]:
            features.append(describe(group, label, mask, test))
        if row['method'] in (*BASE,'CrossVul'):
            consensus[row['percent'],row['seed']][row['method']] = p>=.9
    for (rate, seed), flags in consensus.items():
        if len(flags)<2:
            continue
        common = np.logical_and.reduce(list(flags.values()))
        group = dict(method=' & '.join(sorted(flags)), percent=rate, seed=seed)
        for key, mask in [('common_high_tp',common&(truth==1)), ('other_positive',~common&(truth==1)),
                          ('common_high_fp', common&(truth==0))]:
            features.append(describe(group, key, mask, test))
    repeated = []
    for (method, rate), scores in by_seed.items():
        if set(scores) != set(SEEDS):
            continue
        group = dict(method=method, percent=rate)
        # Count ties at the boundary inclusively for set membership only.
        high = np.logical_and.reduce([p>=.9 for p in scores.values()])
        top = np.logical_and.reduce([p>=np.partition(p, -100)[-100] for p in scores.values()])
        for name, mask in [('high', high), ('top100', top)]:
            for label, subset in [('tp',mask&(truth==1)), ('fp',mask&(truth==0)),
                                  ('other_positive',~mask&(truth==1))]:
                repeated.append(describe(group, name+'_'+label, subset, test))
    folder = ROOT/'devign'
    folder.mkdir(exist_ok=True)
    threshold_means = averages(thresholds, ('method','percent','decision'),
                               ('predicted_positive_rate','mcc','f1','precision','recall','f1_at_5pct',
                                'f1_at_10pct','f1_at_50pct','tn','fp','fn','tp'))
    budget_means = averages(budgets, ('method','percent'),
                            ('hits_50','hits_100','hits_200','roc_recall_100bp','realized_fpr','realized_recall'))
    for key, records in [('thresholds',thresholds), ('probabilities',distributions),
                         ('budgets',budgets), ('high_confidence',features), ('across_seeds',repeated),
                         ('threshold_means',threshold_means), ('budget_means',budget_means)]:
        table(folder/f'{key}.csv', records)


if __name__ == '__main__':
    main()
