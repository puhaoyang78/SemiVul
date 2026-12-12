"""Fixed midpoint regions for paired Random 5% nnNU diagnostics."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from scripts.analyze_factorial import read_json
from scripts.run_baseline_benchmarks import load_model, protocol
from scripts.run_icvul import write_csv, write_json
from scripts.run_pnu import DATASETS, SEED
from scripts.run_pnu_bottleneck import BASE, ROOT as HISTORY
from scripts.run_pnu_rank import matched_data
from src.model import predict, tokenize
from src.pnu import sample_schedule

ROOT = Path('results/pnu_regions')
DRAWS = 32


def experiment(dataset, device):
    suffix, rows, splits, labeled, pool, cfg = matched_data(dataset, 5, device)
    train = sorted(splits['train'])
    history = HISTORY/suffix
    meta = read_json(history/'config.json')
    if (meta['classification'] != cfg or cfg['pnu_mode'] != 'nnnu'
            or meta['stages']['middle'] != round(cfg['steps']/2)
            or set(train).intersection(splits['valid'] + splits['test'])):
        raise ValueError('Expected the original Random 5% replay and matching split')
    out = ROOT/suffix
    out.mkdir(parents=True, exist_ok=True)
    protocol(out, dict(classification=cfg, stages=meta['stages'], source=str(history),
                       regions='U top quartile including threshold ties', scoring='fp32 eval',
                       pairs=DRAWS, stratified_batch=[8, 4, 4, 8, 8]))
    groups = [np.array(sorted(i for i, v in labeled.items() if v == y)) for y in (1, 0)]
    return rows, splits, (*groups, np.asarray(pool)), cfg, history, out


def partition(scores, groups, prior):
    p, n, u = groups
    if not np.isfinite(scores[np.concatenate(groups)]).all():
        raise ValueError('Nonfinite train probabilities')
    k = (len(u)+3)//4
    boundary = np.partition(scores[u], -k)[-k]
    high = scores >= boundary
    summary = dict(boundary=float(boundary), target_high=k)
    for key, ids in zip(('P', 'N', 'U'), groups, strict=True):
        summary[key] = dict(size=len(ids), high=int(high[ids].sum()), ties=int((scores[ids] == boundary).sum()),
                            unique=len(np.unique(scores[ids])),
                            quantiles=np.quantile(scores[ids], [0, .25, .5, .75, 1]).tolist())
    summary['usable'] = all(min(high[g].sum(), (~high[g]).sum()) >= b for g, b in [(n, 4), (u, 8)])
    if summary['usable']:
        # Verify the untruncated population identity before drawing minibatches.
        loss = -np.log(scores.astype(float), where=scores > 0, out=np.zeros(len(scores)))
        if np.any(scores[np.r_[n, u]] <= 0):
            raise ValueError('Saturated probability requires logits to verify the identity')
        def region_term(g, mask):
            return mask[g].mean()*loss[g[mask[g]]].mean()
        terms = [region_term(u, m) - (1-prior)*region_term(n, m) for m in (high, ~high)]
        direct = loss[u].mean() - (1-prior)*loss[n].mean()
        np.testing.assert_allclose(sum(terms), direct, atol=1e-12, rtol=1e-12)
        summary.update(terms=terms, global_raw=direct, identity_error=abs(sum(terms)-direct))
    return high, summary


def score_regions(dataset, device):
    rows, splits, groups, cfg, history, out = experiment(dataset, device)
    train = sorted(splits['train'])
    source = np.array([rows[i].source_row for i in train])
    if (out/'regions.json').exists():
        return
    print(dataset, len(train), 'tokenizing train split', flush=True)
    t = perf_counter()
    tokenizer, inputs = tokenize([rows[i] for i in train], cfg['model'], 512)
    tokenization = perf_counter()-t
    model = load_model(history/'middle', device).float().eval()
    torch.set_float32_matmul_precision('highest')
    torch.cuda.synchronize(device)
    t = perf_counter()
    prob = predict(model, tokenizer, inputs, range(len(train)), 32, device, False)
    torch.cuda.synchronize(device)
    elapsed = perf_counter()-t
    scores = np.full(len(rows), np.nan)
    scores[train] = prob
    high, info = partition(scores, groups, cfg['prior'])
    info.update(scoring_seconds=elapsed, tokenization_seconds=tokenization,
                input_tokens=sum(map(len, inputs)), gpu=torch.cuda.get_device_name(device))
    np.savez(out/'midpoint.npz', source_row=source, probability=prob.astype(np.float32), high=high[train])
    write_json(out/'regions.json', info)
    print(dataset, info, flush=True)


def schedules(groups, high, steps):
    p, n, u = groups
    positive = sample_schedule(p, 8, steps, SEED)
    random = np.column_stack((positive, sample_schedule(n, 8, steps, SEED+1),
                              sample_schedule(u, 16, steps, SEED+2)))
    parts = [positive]
    weights = []
    for g, size in [(n, 4), (u, 8)]:
        weights.append([high[g].mean(), (~high[g]).mean()])
        for mask in (high, ~high):
            parts.append(sample_schedule(g[mask[g]], size, steps, SEED+2+len(parts)))
    return random, np.column_stack(parts), np.array(weights)


def region_terms(z, prior, weights):
    """Rows in each N/U block must be grouped by region, high then low."""
    p, n, u = z.split((8, 8, 16))
    wn, wu = weights
    n = n.view(len(wn), -1)
    u = u.view(len(wu), -1)
    base = .5*prior*F.softplus(-p).mean() + (1-prior)*(wn*F.softplus(n).mean(1)).sum()
    target = F.softplus(-u)*wu[:, None]/u.size(1)
    raw = target.sum(1) - (1-prior)*wn*F.softplus(-n).mean(1)
    return base, raw, target


def load_regions(rows, splits, groups, cfg, out):
    train = sorted(splits['train'])
    data = np.load(out/'midpoint.npz')
    np.testing.assert_array_equal(data['source_row'], [rows[i].source_row for i in train])
    scores = np.full(len(rows), np.nan)
    scores[train] = data['probability']
    high, info = partition(scores, groups, cfg['prior'])
    np.testing.assert_array_equal(high[train], data['high'])
    if not info['usable']:
        raise ValueError('Insufficient N/U region sizes')
    return high


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=DATASETS)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    for dataset in args.datasets:
        score_regions(dataset, torch.device(args.device))
