"""Reconstruct actual U exposures, fixed-checkpoint diagnostics and paired prediction changes."""
import argparse
from collections import Counter

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from scripts.analyze_factorial import read_json
from scripts.analyze_pnu_tapt import evaluate_paths
from scripts.probe_pnu_gradients import training_batches
from scripts.run_icvul import read_csv, write_csv, write_json
from scripts.run_pnu import DATASETS, SEED, original_data
from scripts.run_pnu_bottleneck import BASE, ROOT, STAGES
from src.evaluation import budgeted_ranking, evaluate


def exposure(out, truth, schedule, pi, stages, arm):
    z = np.load(out/f'{arm}_margins.npy').astype(float)
    p, n, u = np.split(z, (8, 16), axis=1)
    y = truth[schedule[2]]
    pos = (np.logaddexp(0., -u)*y).mean(1)
    neg = (np.logaddexp(0., -u)*(1-y)).mean(1)
    subtract = (1-pi)*np.logaddexp(0., -n).mean(1)
    base_n = (1-pi)*np.logaddexp(0., n).mean(1)
    pn = pi*np.logaddexp(0., -p).mean(1) + base_n
    correction = pos + neg - subtract
    trace = np.genfromtxt(out/f'{arm}_risks.csv', delimiter=',', names=True)
    np.testing.assert_allclose(trace['nu_correction'], correction, atol=3e-6)
    active = trace['nu_correction'] > 0
    second = {'replay': base_n + np.maximum(0, correction), 'oracle': base_n + pos,
              'u_bce': pos + (np.logaddexp(0., u)*(1-y)).mean(1)}[arm]
    np.testing.assert_allclose(trace['loss'], .5*(pn + second), atol=3e-6)
    if arm != 'replay':
        return
    base = BASE/out.relative_to(ROOT)/'random'
    original = np.genfromtxt(base/'pnu_risks.csv', delimiter=',', names=True)
    archived = original['nu_correction'] > 0
    # A zero hinge kills both U and the subtraction. These are absolute logit derivatives.
    magnitude = .5 * expit(-u) * active[:, None] / u.shape[1]
    per_step = dict(u_positive=y.sum(1), u_negative=(1-y).sum(1), u_positive_term=pos,
                    u_negative_term=neg, n_subtract=subtract, nu_raw=trace['nu_correction'],
                    nu_oracle=pos, active=active.astype(int), original_active=archived.astype(int),
                    positive_mass=(magnitude*y).sum(1),
                    negative_mass=(magnitude*(1-y)).sum(1))
    write_csv(out/'exposure.csv', ('update', *per_step),
              ((i, *row) for i, row in enumerate(zip(*per_step.values(), strict=True), 1)))
    phases = {}
    for name, start, end in [('all', 0, len(z)), ('early', 0, stages['early']),
                             ('middle', stages['early'], stages['middle']), ('late', stages['middle'], len(z))]:
        idx = slice(start, end)
        k = y[idx].sum(1)
        live = active[idx]
        total = magnitude[idx].sum()
        original_live = archived[idx]
        phases[name] = dict(steps=len(k), composition=dict(sorted(Counter(k.tolist()).items())),
                            original_inactive=int((~original_live).sum()),
                            original_live_positives=int(k[original_live].sum()),
                            original_empty_active=int(((k == 0) & original_live).sum()),
                            positives=int(k.sum()), live_positives=int(k[live].sum()),
                            negatives=int((16-k).sum()), live_negatives=int((16-k[live]).sum()),
                            unique_u=len(np.unique(schedule[2][idx])), unique_live=len(np.unique(schedule[2][idx][live])),
                            inactive=int((~live).sum()), empty_active=int(((k == 0) & live).sum()),
                            nonempty_inactive=int(((k > 0) & ~live).sum()),
                            pos_mass=float((magnitude[idx]*y[idx]).sum()/total) if total else None,
                            oracle_positive=float(pos[idx].mean()), negative_term=float(neg[idx].mean()),
                            subtract=float(subtract[idx].mean()),
                            raw_mae=float(np.abs(neg[idx]-subtract[idx]).mean()),
                            clipped_mae=float(np.abs(np.maximum(0,correction[idx])-pos[idx]).mean()))
    return phases


def fixed(out, stage, truth, groups, source):
    folder = out/'diagnostics'/stage
    with np.load(folder/'train_scores.npz') as archive:
        np.testing.assert_array_equal(archive['source_row'], source)
        scores = expit(archive['margin'].astype(float))
    p, n, u = groups
    data = {}
    for name, ids in [('P', p), ('N', n), ('U+', u[truth[u] == 1]), ('U-', u[truth[u] == 0])]:
        s = scores[ids]
        data[name] = dict(mean=s.mean(), quantiles=np.quantile(s, [.1,.5,.9]).tolist(),
                          class_recall_at_half=((s >= .5) == truth[ids]).mean())
    records = read_csv(folder/'gradients.csv')
    summary = {}
    for layer in dict.fromkeys(r['layer'] for r in records):
        summary[layer] = {}
        for term in dict.fromkeys(r['term'] for r in records):
            rows = [r for r in records if r['term'] == term and r['layer'] == layer]
            if term in ('u_positive','u_negative','n_subtract'):
                rows = [r for r in rows if int(r['active'])]
            stats = {'count': len(rows)}
            for key in ('ref_norm','norm','relative_norm','cos','projection','relative_mse'):
                vals = [float(r[key]) for r in rows if r[key]]
                stats[key] = np.mean(vals) if vals else None
                if key == 'cos':
                    stats['defined'] = len(vals)
                    stats['opposite'] = sum(v < 0 for v in vals)
                    stats['cos_sd'] = np.std(vals, ddof=1) if len(vals) > 1 else None
            summary[layer][term] = stats
    return dict(risk=read_json(folder/'risk.json'), scores=data, gradients=summary)


def pool_groups(base, source, truth, groups, schedule, metrics):
    # Both models saw all-train MLM. 'Unseen' here refers only to classification updates.
    exposed = np.zeros(len(source), dtype=bool)
    exposed[schedule[2].ravel()] = True
    pool = groups[2]
    result = {}
    for arm in ('pn', 'pnu'):
        with np.load(base/arm/'train_scores.npz') as scores:
            np.testing.assert_array_equal(scores['source_row'], source)
            p = expit(scores['margin'].astype(float))
        result[arm] = {}
        for key, ids in [('drawn', pool[exposed[pool]]), ('undrawn', pool[~exposed[pool]])]:
            result[arm][key] = dict(size=len(ids), positives=int(truth[ids].sum()),
                                    **evaluate(truth[ids], p[ids], metrics[arm]['threshold']))
    return result


def transitions(out, paths, metrics, by_id):
    predictions, ranks, info = {}, {}, {}
    for name, (folder, arm) in paths.items():
        records = [r for r in read_csv(folder/f'{arm}_predictions.csv') if r['split'] == 'test']
        ids = [int(r['source_row']) for r in records]
        if not predictions:
            common = ids
        if ids != common:
            raise ValueError('Unpaired predictions')
        labels = np.array([by_id[i].label for i in ids])
        s = np.array([float(r['probability']) for r in records])
        predictions[name] = s
        ranks[name] = rankdata(-s)
        info[name] = budgeted_ranking(labels, s)
    y = labels.astype(bool)
    pn, pnu = predictions['pn'], predictions['pnu']
    a, b = pn >= metrics['pn']['threshold'], pnu >= metrics['pnu']['threshold']
    corrected, harmed = (a != y) & (b == y), (a == y) & (b != y)
    changes = {'positive': int(y.sum()), 'negative': int((~y).sum()), 'pn_flagged': int(a.sum()),
               'pnu_flagged': int(b.sum()), 'examples': {}}
    for model, s in [('pn', pn), ('pnu', pnu)]:
        count = int(a.sum())
        cut = np.sort(s)[-count]
        ties = s == cut
        above = s > cut
        changes[model+'_matched_tp'] = float(y[above].sum() + (count-above.sum())*y[ties].mean())
    for k, mask in [('fn_to_tp', corrected & y), ('fp_to_tn', corrected & ~y),
                    ('tp_to_fn', harmed & y), ('tn_to_fp', harmed & ~y)]:
        changes[k] = int(mask.sum())
        if mask.any():
            # Median change in percentile within each transition, ties by original row.
            i = sorted(np.flatnonzero(mask), key=lambda i: (ranks['pn'][i]-ranks['pnu'][i], ids[i]))[mask.sum()//2]
            changes['examples'][k] = dict(source_row=ids[i], project=by_id[ids[i]].project,
                pn=pn[i], pnu=pnu[i], pn_rank=ranks['pn'][i], pnu_rank=ranks['pnu'][i], size=len(ids))
    write_csv(out/'transitions.csv', ('source_row','label','pn','pnu','pn_rank','pnu_rank','corrected','harmed'),
              zip(ids, labels, pn, pnu, ranks['pn'], ranks['pnu'], corrected.astype(int), harmed.astype(int), strict=True))
    return changes, info


def analyze(dataset):
    suffix = f'{dataset}/seed{SEED}/label5'
    out, base = ROOT/suffix, BASE/suffix/'random'
    config = read_json(out/'config.json')
    cfg = config['classification']
    rows, splits, labeled = original_data(dataset)
    train = sorted(splits['train'])
    source = [rows[i].source_row for i in train]
    truth = np.array([rows[i].label for i in train])
    groups, schedule = training_batches(train, labeled[5], cfg['steps'])
    paths = {m: (base, m) for m in ('pn','pnu')}
    for arm in ('oracle','replay','u_bce'):
        if arm != 'u_bce' or (out/'u_bce.json').exists():
            paths[arm] = (out, arm)
    metrics, _ = evaluate_paths(dataset, paths)
    phases = exposure(out, truth, schedule, cfg['prior'], config['stages'], 'replay')
    for arm in paths.keys() - {'pn','pnu','replay'}:
        exposure(out, truth, schedule, cfg['prior'], config['stages'], arm)
    changes, ranking = transitions(out, paths, metrics, {rows[i].source_row:rows[i] for i in splits['test']})
    result = dict(metrics=metrics, ranking=ranking, changes=changes, phases=phases,
                  pool=pool_groups(base, source, truth, groups, schedule, metrics),
                  replay=read_json(out/'replay_usage.json'),
                  fixed={k:fixed(out,k,truth,groups,source) for k in STAGES})
    write_json(out/'report.json', result)
    print(dataset, 'verified', len(paths), 'models and', cfg['steps'], 'training batches')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', choices=DATASETS, nargs='+')
    for dataset in parser.parse_args().datasets:
        analyze(dataset)
