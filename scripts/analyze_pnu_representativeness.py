"""Compare label representativeness at fixed model parameters on the full training split."""
import argparse
from collections import Counter

import numpy as np
import torch

from scripts.analyze_factorial import read_json
from scripts.analyze_pnu_tapt import evaluate_paths
from scripts.run_baseline_benchmarks import load_model
from scripts.run_icvul import read_csv, write_csv, write_json
from scripts.run_pnu import DATASETS, SEED, original_data
from scripts.run_pnu_representativeness import ROOT, SETTINGS, select
from src.evaluation import CLASSIFICATION_METRICS
from src.model import batches, tokenize
from src.pnu import bce_risks, sample_schedule


@torch.inference_mode()
def cache_scores(out, rows, train, cfg, names, device):
    tokenizer, inputs = tokenize([rows[i] for i in train], cfg['model'], cfg['max_length'])
    source = np.array([rows[i].source_row for i in train])
    for name in names:
        path = out / name / 'train_scores.npz'
        if path.exists():
            continue
        torch.manual_seed(SEED)
        model = load_model(out / name, device).eval()
        z = np.empty(len(train), dtype=np.float32)
        if name == 'mlm':
            features = np.empty((len(train), model.config.hidden_size), dtype=np.float32)
        for ids, batch in batches(tokenizer, inputs, range(len(train)), cfg['eval_batch_size'], device):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg['bf16']):
                hidden = model.roberta(**batch).last_hidden_state
                logits = model.classifier(hidden).float()
            z[ids] = (logits[:, 1] - logits[:, 0]).cpu().numpy()
            if name == 'mlm':
                features[ids] = torch.nn.functional.normalize(hidden[:, 0].float()).cpu().numpy()
        if name == 'mlm':
            np.save(out / 'mlm_cls.npy', features)
        if not np.isfinite(z).all():
            raise ValueError(f'Nonfinite scores for {name}')
        np.savez(path, source_row=source, margin=z)
        print(out, name, 'train scores', len(z), flush=True)
        del model


def coverage(project, features, l, u):
    a, b = Counter(project[l]), Counter(project[u])
    projects = sorted(a.keys() | b.keys())
    tv = sum(abs(a[k] / len(l) - b[k] / len(u)) for k in projects) / 2
    # Linear-kernel MMD on unit CLS vectors, with the exact random-partition second moment.
    left, right = features[l].mean(0, dtype=np.float64), features[u].mean(0, dtype=np.float64)
    n = len(l) + len(u)
    center = (len(l)*left + len(u)*right) / n
    random_sq = (1 / len(l) + 1 / len(u)) * n / (n - 1) * (1 - center @ center)
    distance = np.linalg.norm(left - right)
    return dict(labeled=len(l), unlabeled=len(u), projects=len(projects), labeled_projects=len(a),
                unlabeled_projects=len(b), coverage=len(a)/len(projects), tv=tv,
                cls_distance=distance, random_rms=np.sqrt(random_sq), relative_cls=distance/np.sqrt(random_sq),
                distribution={k: [a[k], b[k]] for k in projects})


def risks(z, groups, schedule, truth):
    p, n, u = groups
    pi, beta = len(p)/(len(p)+len(n)), truth[u].mean()
    pos, neg = u[truth[u] == 1], u[truth[u] == 0]
    loss1, loss0 = np.logaddexp(0., -z), np.logaddexp(0., z)
    oracle = np.where(truth, loss1, loss0)
    full, hidden = oracle.mean(), oracle[u].mean()
    lp, up = loss1[p].mean(), loss1[pos].mean()
    ln, un = loss0[n].mean(), loss0[neg].mean()
    lcross, ucross = loss1[n].mean(), loss1[neg].mean()
    t = torch.from_numpy(z)
    r = bce_risks(t[p], t[n], t[u], pi)
    pn, corr = float(r['pn']), float(r['nu_correction'])
    pnu = .5 * (pn + float(r['nnnu']))
    raw = .5 * (pn + (1-pi)*ln + corr)
    # Raw PNU minus oracle U. Separate L-vs-U class conditionals from the prior shift.
    positive = .5 * pi * (lp-up)
    negative = (1-pi) * (ln-un)
    cross = -.5 * (1-pi) * (lcross-ucross)
    conditional = positive + negative + cross
    prior = .5 * (pi-beta) * (up + ucross - 2*un)
    np.testing.assert_allclose(raw-hidden, conditional + prior, atol=1e-8)
    bp, bn, bu = schedule
    batch_neg = (1-pi)*loss0[bn].mean(1)
    batch_pn = pi*loss1[bp].mean(1) + batch_neg
    batch_corr = loss1[bu].mean(1) - (1-pi)*loss1[bn].mean(1)
    batch_raw = .5*(batch_pn + batch_neg + batch_corr)
    clipped = batch_raw + .5*np.maximum(0., -batch_corr)
    batch_lift = (clipped-batch_raw).mean()
    sampling = batch_raw.mean()-raw
    np.testing.assert_allclose(clipped.mean()-full, conditional + prior + hidden-full + sampling + batch_lift,
                               atol=1e-8)
    return dict(pi_l=pi, pi_u=beta, l_pos=lp, u_pos=up, l_neg=ln, u_neg=un,
                l_neg_as_pos=lcross, u_neg_as_pos=ucross, oracle=full, oracle_u=hidden,
                pn=pn, pn_error=pn-full, raw=raw, pnu=pnu, pnu_error=pnu-full,
                pos_term=positive, neg_term=negative, cross_term=cross, conditional=conditional,
                prior_term=prior, pool_term=hidden-full, full_clip=pnu-raw,
                sampling=sampling, raw_sd=batch_raw.std(ddof=1), clip_rate=(batch_corr < 0).mean(),
                batch_clip=batch_lift, batch_mean=clipped.mean(), batch_error=clipped.mean()-full,
                batch_sd=clipped.std(ddof=1), batch_rmse=np.sqrt(np.mean((clipped-full)**2)))


def analyze(dataset, out, rows, train, initial, cfg, names):
    paths = {f'{s}/{m}': (out/s, m) for s in SETTINGS for m in ('pn', 'pnu')}
    metrics, seconds = evaluate_paths(dataset, paths)
    source = np.array([rows[i].source_row for i in train])
    project = np.array([rows[i].project for i in train])
    truth = np.array([rows[i].label for i in train])
    features = np.load(out / 'mlm_cls.npy', mmap_mode='r')
    _, samples = select(rows, train, initial)
    reports, records = {}, []
    scores = {}
    for name in names:
        with np.load(out / name / 'train_scores.npz') as data:
            np.testing.assert_array_equal(data['source_row'], source)
            scores[name] = data['margin'].astype(np.float64)
    for s, labeled in samples.items():
        selected = {int(r['source_row']): int(r['label']) for r in read_csv(out/s/'labeled.csv')}
        if selected != {rows[i].source_row: y for i, y in labeled.items()}:
            raise ValueError('Saved label assignment mismatch')
        mask = np.isin(source, list(selected))
        groups = [np.flatnonzero(mask & (truth == y)) for y in (1, 0)] + [np.flatnonzero(~mask)]
        schedule = [sample_schedule(ids, k, cfg['steps'], SEED + j)
                    for j, (ids, k) in enumerate(zip(groups, (8, 8, 16), strict=True))]
        dist = {str(y): coverage(project, features, groups[1-y], np.flatnonzero(~mask & (truth == y)))
                for y in (1, 0)}
        for name, z in scores.items():
            result = risks(z, groups, schedule, truth)
            records.append((s, name, *result.values()))
        usage = [read_json(out/s/f'{m}_usage.json') for m in ('pn', 'pnu')]
        for key in ('sample_draws', 'unique_samples', 'tokens', 'prior'):
            if usage[0][key] != usage[1][key]:
                raise ValueError(f'Mismatched {s} {key}')
        for arm in ('pn', 'pnu'):
            trace = np.genfromtxt(out/s/f'{arm}_risks.csv', names=True, delimiter=',')
            np.testing.assert_array_equal(trace['update'], np.arange(1, cfg['steps']+1))
            risk = trace['pn'] if arm == 'pn' else .5*(trace['pn'] + trace['nnnu'])
            np.testing.assert_allclose(trace['loss'], risk, rtol=1e-6)
        pn, pnu = metrics[s+'/pn'], metrics[s+'/pnu']
        views = ('valid', 'test', 'test_unique') if dataset == 'reveal' else ('valid', 'test')
        gains = {v: {m: pnu[v][m]-pn[v][m] for m in CLASSIFICATION_METRICS} for v in views}
        reports[s] = dict(classes=dist, pn=pn, pnu=pnu, delta=gains)
    write_csv(out / 'risk.csv', ('setting', 'model', *result), records)
    write_json(out / 'report.json', dict(mlm=read_json(out/'mlm_usage.json'), seconds=seconds, settings=reports))
    print(dataset, 'verified', len(records), 'fixed-model comparisons', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', choices=DATASETS, nargs='+')
    parser.add_argument('--cache', nargs='+', choices=('mlm', *SETTINGS))
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    for dataset in args.datasets:
        out = ROOT / dataset / f'seed{SEED}/label5'
        config = read_json(out / 'config.json')['classification']
        rows, splits, labeled = original_data(dataset)
        train = sorted(splits['train'])
        names = [name for s in (args.cache or ('mlm', *SETTINGS))
                 for name in (['mlm'] if s == 'mlm' else [s+'/pn', s+'/pnu'])]
        if args.cache:
            cache_scores(out, rows, train, config, names, torch.device(args.device))
        else:
            analyze(dataset, out, rows, train, labeled[5], config, names)
