"""Audit matched-risk runs and separate class weighting from NU estimation."""
import argparse

import numpy as np
from scipy.special import expit

from scripts.analyze_factorial import read_json, reveal_unique_test
from scripts.analyze_pnu_tapt import evaluate_paths
from scripts.probe_pnu_gradients import training_batches
from scripts.run_icvul import read_csv, write_json
from scripts.run_pnu import DATASETS, SEED, original_data
from scripts.run_pnu_balance import ARMS, BASE, ORACLE, ROOT
from src.evaluation import CLASSIFICATION_METRICS, budgeted_ranking

KEYS = (*CLASSIFICATION_METRICS, 'recall_1pct', 'hits_100')


def summarize_scores(predictions, split, unique):
    source = 'test' if split == 'test_unique' else split
    data = [r for r in predictions if r['split'] == source
            and (split != 'test_unique' or int(r['source_row']) in unique)]
    y = np.array([int(r['label']) for r in data])
    scores = np.array([float(r['probability']) for r in data])
    ranking = budgeted_ranking(y, scores)
    result = {'recall_1pct':ranking['roc_recall_100bp'], 'hits_100':ranking['top_100_recall'] * y.sum()}
    for label in (0, 1):
        s = scores[y == label]
        correct = s if label else 1-s
        result[f'class_{label}'] = dict(size=len(s), bce=-np.log(correct).mean(), mean=s.mean(),
                                        quantiles=np.quantile(s, [.1,.5,.9]).tolist())
    return result


def replay_stats(folder, arm, cfg, positive, balanced, original):
    pi = cfg['prior']
    weight = .5 if balanced else pi
    scale = .5 * weight / pi
    trace = np.genfromtxt(folder/f'{arm}_risks.csv', delimiter=',', names=True)
    np.testing.assert_array_equal(trace['update'], np.arange(1, cfg['steps']+1))
    norms = trace['preclip_norm']
    factors = np.minimum(1., 1./(norms+1e-6))
    z = np.load(folder/f'{arm}_margins.npy').astype(float)
    p, n, u = np.split(z, (8, 16), axis=1)
    p_loss, n_loss = np.logaddexp(0., -p), np.logaddexp(0., n)
    pn = weight*p_loss.mean(1) + (1-weight)*n_loss.mean(1)
    np.testing.assert_allclose(trace['pn'], pn, atol=2e-6)
    out = dict(clip_rate=(norms>1).mean(), clip_factor=factors.mean(), mean_norm=norms.mean(),
               norm_quantiles=np.quantile(norms, [.1,.5,.9]).tolist(),
               labeled_positive_bce=p_loss.mean(), labeled_negative_bce=n_loss.mean(),
               positive_count=int(positive.sum()), unique_u=positive.size)
    for label in (0, 1):
        logits = u[positive == label]
        out[f'u_class_{label}'] = dict(bce=np.logaddexp(0., (1-2*label)*logits).mean(),
                                       quantiles=np.quantile(expit(logits), [.1,.5,.9]).tolist())
    if arm == 'pn':
        np.testing.assert_allclose(trace['loss'], pn, atol=2e-6)
        return out
    target = np.logaddexp(0., -u)
    a = (positive * target).mean(1)
    residual = ((1-positive)*target).mean(1) - (1-pi)*np.logaddexp(0., -n).mean(1)
    np.testing.assert_allclose(trace['nu_correction'], a+residual, atol=4e-6)
    if arm == 'oracle':
        np.testing.assert_allclose(trace['oracle_u'], a, atol=2e-6)
        active = np.ones(len(z), dtype=bool)
        term = a
    else:
        active = trace['nu_correction'] > 0
        term = np.maximum(0, a+residual)
        if not balanced:
            old = np.genfromtxt(original/'pnu_risks.csv', delimiter=',', names=True)
            old_active = old['nu_correction'] > 0
            out.update(archived_inactive=int((~old_active).sum()),
                       archived_live_positives=int(positive[old_active].sum()))
    expected = .5*pn + .5*(1-weight)*n_loss.mean(1) + scale*term
    np.testing.assert_allclose(trace['loss'], expected, atol=2e-5)
    # d loss/d z_i on U positives. Gradient clipping multiplies all terms by one factor.
    mass = scale * (positive*expit(-u)).mean(1)*active
    out.update(inactive=int((~active).sum()), live_positives=int(positive[active].sum()),
               positive_logit_l1=mass.mean(), positive_logit_l1_clipped=(mass*factors).mean(),
               weighted_u_error=scale*np.abs(term-a).mean(), weighted_positive=scale*a.mean(),
               empty_live=int(((positive.sum(1)==0)&active).sum()))
    probe = np.genfromtxt(folder/f'{arm}_gradients.csv', delimiter=',', names=True)
    stats = {}
    for flag, key in [(0,'natural'),(1,'balanced')]:
        q = probe[probe['balanced']==flag]
        idx = q['step'].astype(int)-1
        np.testing.assert_array_equal(q['positives'], positive[idx].sum(1))
        np.testing.assert_array_equal(q['active'], active[idx])
        if flag == balanced:
            np.testing.assert_allclose(q['norm'], norms[idx], rtol=.001, atol=1e-5)
        stats[key] = {k: q[k].mean() for k in ('norm','clip_factor','positive','residual',
                                               'positive_clipped','residual_clipped')}
        stats[key].update(count=len(q), active=int(q['active'].sum()))
    for key in ('positive', 'residual'):
        np.testing.assert_allclose(stats['balanced'][key], stats['natural'][key]*.5/pi)
    out['whole_model'] = stats
    return out


def differences(prefix, metrics, view):
    def diff(a, b):
        return {k:metrics[a][view][k]-metrics[b][view][k] for k in KEYS}
    results = {arm:diff('balanced_'+arm, prefix+arm) for arm in ARMS}
    results['gap'] = diff(prefix+'oracle', prefix+'pnu')
    results['balanced_gap'] = diff('balanced_oracle', 'balanced_pnu')
    results['interaction'] = {k:results['balanced_gap'][k]-results['gap'][k] for k in KEYS}
    return results


def analyze(dataset):
    suffix = f'{dataset}/seed{SEED}/label5'
    out, old = ROOT/suffix, BASE/suffix/'random'
    cfg = read_json(out/'balanced/config.json')['classification']
    paths = {'pn':(old,'pn'), 'pnu':(old,'pnu'), 'oracle':(ORACLE/suffix,'oracle')}
    paths.update({f'{run}_{arm}':(out/run,arm) for run in ('balanced','replay') for arm in ARMS})
    metrics, _ = evaluate_paths(dataset, paths)
    unique = reveal_unique_test() if dataset == 'reveal' else None
    views = ('valid','test','test_unique') if unique else ('valid','test')
    for name, (folder, arm) in paths.items():
        pred = read_csv(folder/f'{arm}_predictions.csv')
        for v in views:
            metrics[name][v].update(summarize_scores(pred, v, unique))
    rows, splits, labeled = original_data(dataset)
    train = sorted(splits['train'])
    _, schedule = training_batches(train, labeled[5], cfg['steps'])
    if len(np.unique(schedule[2])) != schedule[2].size:
        raise ValueError('Expected no repeated U draws')
    positive = np.array([rows[i].label for i in train])[schedule[2]]
    stats = {}
    for run in ('replay','balanced'):
        folder = out/run
        settings = read_json(folder/'config.json')
        if settings['classification'] != cfg or settings['balanced'] != (run == 'balanced'):
            raise ValueError('Unmatched classification protocol')
        for arm in ARMS:
            stats[run+'_'+arm] = replay_stats(folder, arm, cfg, positive, run=='balanced', old)
    result = dict(metrics=metrics, training=stats, deltas={v:differences('',metrics,v) for v in views},
                  replay_deltas={v:differences('replay_',metrics,v) for v in views})
    write_json(out/'report.json', result)
    print(dataset, 'verified', len(paths), 'prediction sets and', 6*cfg['steps'], 'updates')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=DATASETS)
    for dataset in parser.parse_args().datasets:
        analyze(dataset)
