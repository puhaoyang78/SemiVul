"""Evaluate matched full-network gradients, with no optimizer or test selection."""
import argparse

import numpy as np
import torch
from torch.nn import functional as F

from scripts.analyze_factorial import read_json
from scripts.run_baseline_benchmarks import load_model
from scripts.run_icvul import write_csv, write_json
from scripts.run_pnu_regions import BASE, DATASETS, DRAWS, SEED, experiment, load_regions, region_terms, schedules
from src.model import tokenize
from src.pnu import bce_risks


def check_terms():
    z = torch.linspace(-2, 1, 32, dtype=torch.float64, requires_grad=True)
    pi = .056
    for weights in (z.new_ones((2, 1)), z.new_tensor([[.5, .5], [.5, .5]]), z.new_tensor([[.12, .88], [.25, .75]])):
        base, raw, target = region_terms(z, pi, weights)
        p, n, u = z.split((8, 8, 16))
        # Independent per-example formulation, including N's ordinary negative loss.
        wn, wu = [row.repeat_interleave(size//len(row))*len(row)/size for row, size in zip(weights, (8, 16))]
        direct = wu @ F.softplus(-u) - (1-pi)*(wn @ F.softplus(-n))
        torch.testing.assert_close(raw.sum(), direct)
        expected = .5*pi*F.softplus(-p).mean() + (1-pi)*(wn @ F.softplus(n)) + .5*direct.relu()
        if weights[0, 0] in (1., .5):
            r = bce_risks(p, n, u, pi)
            torch.testing.assert_close(expected, .5*(r['pn']+r['nnnu']))
        actual = base+.5*raw.sum().relu()
        y = (torch.arange(16)%3 == 0).double()
        torch.testing.assert_close((target.flatten()*y).sum(), wu @ (y*F.softplus(-u)))
        a, b = [torch.autograd.grad(x, z, retain_graph=True)[0] for x in (expected, actual)]
        torch.testing.assert_close(a, b)
        assert raw.relu().sum()+1e-12 >= raw.sum().relu()


def component_gram(model, batch, y, prior, weights):
    # Dropout is off. Backpropagate 8 functions at a time to limit FP32 activation memory.
    # A vector is computed only for the terms that depend on that group.
    params = tuple(model.parameters())
    k = weights.size(1)
    vectors = [None]*(1+2*k)
    scores = []
    for start in range(0, 32, 8):
        logits = model(**{key:v[start:start+8] for key, v in batch.items()}).logits.float()
        z = logits[:, 1]-logits[:, 0]
        scores.append(z.detach())
        # Unrelated logits have zero Jacobian with respect to this block.
        base, raw, target = region_terms(F.pad(z, (start, 24-start)), prior, weights)
        pos = (target*y.reshape_as(target)).sum(1)
        losses = [base, *(.5*pos), *(.5*(raw-pos))]
        if start == 0:
            ids = [0]
        elif start == 8:
            ids = [0, *range(k+1, 2*k+1)]
        else:
            region = (start-16)*k//16
            ids = [1+region, 1+k+region]
        for i in ids:
            grads = torch.autograd.grad(losses[i], params, retain_graph=i != ids[-1])
            if vectors[i] is None:
                vectors[i] = torch.cat([g.flatten() for g in grads])
            else:
                vectors[i].add_(torch.cat([g.flatten() for g in grads]))
            del grads
    matrix = torch.empty((len(vectors), len(vectors)), device=y.device)
    for i, v in enumerate(vectors):
        for j in range(i+1):
            matrix[i, j] = matrix[j, i] = v @ vectors[j]
    return torch.cat(scores), matrix.cpu().double().numpy()


def measure(model, batch, y, prior, weights):
    z, gram = component_gram(model, batch, y, prior, weights)
    _, raw, target = region_terms(z, prior, weights)
    truth = y.reshape_as(target)
    a = (target*truth).sum(1)
    def norm(v):
        return float(np.sqrt(max(v @ gram @ v, 0.)))

    raw, a = raw.detach().cpu().numpy().astype(float), a.detach().cpu().numpy().astype(float)
    counts = truth.sum(1).cpu().numpy()
    k = len(raw)
    oracle = np.r_[1., np.ones(k), np.zeros(k)]
    full = norm(oracle)
    if not full or not np.isfinite(gram).all():
        raise ValueError('Invalid full-network gradient')
    pos_mass = np.sqrt(np.diag(gram)[1:k+1])
    for name in (['random'] if k == 1 else ['stratified', 'local']):
        gate = (raw > 0) if name == 'local' else np.full(k, raw.sum() > 0)
        g = gate.astype(float)
        estimate = np.r_[1., g, g]
        pos, err = np.r_[0., g, 0*g], np.r_[0., 0*g, g]
        empty = np.r_[0., 0*g, g*(counts == 0)]
        diff = float(raw @ g-a.sum())
        yield name, dict(positives=int(counts.sum()), retained=int(counts @ g), empty_batch=int(counts.sum() == 0),
                         empty_regions=int((counts == 0).sum()), empty_active=int(((counts == 0)&gate).sum()),
                         active=int(gate.sum()), regions=k, positive_risk=float(a.sum()),
                         raw_error=float(raw.sum()-a.sum()), error=diff, raw_mae=abs(raw.sum()-a.sum()),
                         mae=abs(diff), positive_norm=norm(pos), residual_norm=norm(err), empty_norm=norm(empty),
                         available_mass=float(pos_mass.sum()), live_mass=float(pos_mass @ g),
                         oracle_norm=full, grad_norm=norm(estimate), error_norm=norm(estimate-oracle),
                         cos=float(estimate @ gram @ oracle/(norm(estimate)*full)),
                         relative_mse=(norm(estimate-oracle)/full)**2)


def summarize(records):
    result = {k:float(np.mean([rec[k] for rec in records])) for k in records[0]}
    for field, a, b in [('retention', 'retained', 'positives'), ('mass_retention', 'live_mass', 'available_mass'),
                      ('empty_activation', 'empty_active', 'empty_regions')]:
        result[field] = result[a]/result[b] if result[b] else None
    result['sd_cos'] = float(np.std([r['cos'] for r in records], ddof=1))
    result['sd_relative_mse'] = float(np.std([r['relative_mse'] for r in records], ddof=1))
    return result


def probe(dataset, device):
    rows, splits, groups, cfg, history, out = experiment(dataset, device)
    if (out/'diagnosis.json').exists():
        return
    if not read_json(out/'regions.json')['usable']:
        write_json(out/'diagnosis.json', dict(train=False, reason='insufficient regions'))
        return
    high = load_regions(rows, splits, groups, cfg, out)
    random, stratified, weights = schedules(groups, high, DRAWS)
    assert np.array_equal(random[:, :8], stratified[:, :8])
    needed = np.unique(np.r_[random, stratified])
    tokenizer, encoded = tokenize([rows[i] for i in needed], cfg['model'], 512)
    inputs = dict(zip(needed, encoded, strict=True))
    # From this point only, read training references for post-hoc evaluation.
    u = groups[-1]
    truth = {i: rows[i].label for i in u}
    rates = {name:float(np.mean([truth[i] for i in u[mask[u]]])) for name, mask in [('high', high), ('low', ~high)]}
    result = dict(rates=rates, stages={})
    print(dataset, rates, flush=True)
    torch.set_float32_matmul_precision('highest')
    for stage in ('mlm', 'middle', 'replay'):
        path = BASE/dataset/f'seed{SEED}'/'label5'/'mlm' if stage == 'mlm' else history/stage
        torch.manual_seed(SEED)
        model = load_model(path, device).float().eval()
        by_arm = {a:[] for a in ('random', 'stratified', 'local')}
        for draw in range(DRAWS):
            for ids, w in [(random[draw], np.ones((2, 1))), (stratified[draw], weights)]:
                batch = tokenizer.pad({'input_ids':[inputs[i] for i in ids]}, padding=True,
                                      pad_to_multiple_of=8, return_tensors='pt').to(device)
                y = torch.tensor([truth[i] for i in ids[16:]], dtype=torch.float32, device=device)
                region_weights = torch.as_tensor(w, dtype=torch.float32, device=device)
                for name, rec in measure(model, batch, y, cfg['prior'], region_weights):
                    by_arm[name].append(rec)
            if (draw+1)%8 == 0:
                print(dataset, stage, draw+1, flush=True)
        del model
        stats = {k:summarize(v) for k, v in by_arm.items()}
        result['stages'][stage] = stats
        write_csv(out/f'{stage}_gradients.csv', ('arm', 'draw', *by_arm['random'][0]),
                  ((arm, i+1, *v.values()) for arm, seq in by_arm.items() for i, v in enumerate(seq)))
        print(stage, {k:(v['cos'], v['relative_mse']) for k, v in stats.items()}, flush=True)
    mid = result['stages']['middle']
    result['improved'] = [k for k in ('stratified', 'local') if mid[k]['cos'] > mid['random']['cos']
                          and mid[k]['relative_mse'] < mid['random']['relative_mse']]
    result['train'] = bool(result['improved']) and rates['high'] > rates['low']
    write_json(out/'diagnosis.json', result)
    print(dataset, 'train', result['train'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=DATASETS)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    check_terms()
    for dataset in args.datasets:
        probe(dataset, torch.device(args.device))
