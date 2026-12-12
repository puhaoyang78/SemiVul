"""Frozen last-layer gradient diagnostics on the original validation rows only."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
from torch.nn import functional as F

from scripts.run_baseline_benchmarks import load_model
from scripts.run_icvul import CODEBERT, write_csv
from src.data import DEVIGN, REVEAL
from src.events import DIVERSE_SPLIT, DIVERSEVUL
from src.model import batches, tokenize
from src.pnu import bce_risks

DATASETS = ('reveal', 'devign', 'diversevul')
MODELS = ('pn', 'pnu')
ROOT = Path('results/pnu_correction')
SEED, REPEATS = 42, 100


def validation(dataset, checkpoint):
    folder = DIVERSE_SPLIT if dataset == 'diversevul' else Path(f'results/factorial_{dataset}')
    with (folder / 'splits.csv').open() as f:
        ids = [int(r['source_row']) for r in csv.DictReader(f) if r['split'] == 'valid']
    with (checkpoint / 'pn_predictions.csv').open() as f:
        labels = [(int(r['source_row']), int(r['label'])) for r in csv.DictReader(f) if r['split'] == 'valid']
    if ids != [i for i, _ in labels] or len(set(ids)) != len(ids):
        raise ValueError('Validation row mismatch')
    return ids, torch.tensor([y for _, y in labels], dtype=torch.float32)


def validation_inputs(dataset, ids):
    wanted = set(ids)
    if dataset == 'diversevul':
        with DIVERSEVUL.open() as f:
            code = {i: json.loads(line)['func'] for i, line in enumerate(f, 1) if i in wanted}
    elif dataset == 'devign':
        with DEVIGN.open() as f:
            code = {i: row['func'] for row in json.load(f) if (i := int(row['uid']) + 1) in wanted}
    else:
        code, offset = {}, 0
        for name in ('non-vulnerables.json', 'vulnerables.json'):
            with (REVEAL / name).open() as f:
                records = json.load(f)
            code.update({i: r['code'] for i, r in enumerate(records, offset + 1) if i in wanted})
            offset += len(records)
    return tokenize([SimpleNamespace(code=code[i].strip()) for i in ids], CODEBERT, 512)


@torch.inference_mode()
def extract(path, ids, tokenizer, inputs, device, cache):
    model = load_model(path, device).float().eval().requires_grad_(False)
    head = model.classifier.out_proj
    x = torch.empty(len(ids), head.in_features)
    logits = torch.empty(len(ids), 2)
    for idx, batch in batches(tokenizer, inputs, range(len(ids)), 64, device):
        def capture(module, args):
            x[idx] = args[0].cpu()

        with head.register_forward_pre_hook(capture):
            logits[idx] = model(**batch).logits.cpu()
    torch.testing.assert_close(F.linear(x, head.weight.cpu(), head.bias.cpu()), logits, atol=1e-5, rtol=1e-5)
    torch.save(dict(ids=ids, features=x, z=logits[:, 1] - logits[:, 0]), cache)
    print(path, len(ids), 'FP32 validation features cached', flush=True)


def objectives(z, q, groups, prior, mode):
    pos, neg, unl = groups
    risk = bce_risks(z[pos], z[neg], z[unl], prior)
    pn = risk['pn']
    soft = F.binary_cross_entropy_with_logits(z, q.detach(), reduction='none')
    soft_l = prior * soft[pos].mean() + (1 - prior) * soft[neg].mean()
    soft_u = soft[unl].mean()
    delta = soft_u - soft_l
    return {'PN': pn, 'PNU': .5 * (pn + risk[mode]), 'Soft': soft_u,
            'Corrected': pn + delta, 'Corrected-Mix': pn + .5 * delta}, risk[mode[2:] + '_correction']


def gradients(x, z, losses):
    # For z = logit_1 - logit_0 each row contributes opposite gradients to the two output units.
    dz = torch.stack([torch.autograd.grad(v, z, retain_graph=True)[0] for v in losses.values()])
    g = torch.cat((dz @ x, dz.sum(1, keepdim=True)), dim=1)
    return dict(zip(losses, torch.cat((-g, g), dim=1), strict=True))


def check():
    rng = torch.Generator().manual_seed(SEED)
    x = torch.randn(32, 7, generator=rng)
    w = torch.randn(2, 8, generator=rng, requires_grad=True)
    logits = F.linear(x, w[:, :-1], w[:, -1])
    z = logits[:, 1] - logits[:, 0]
    groups = torch.arange(32).split((8, 8, 16))
    p, n, u = groups
    pi = .17
    positive = pi * F.softplus(-z[p]).mean()
    negative = (1 - pi) * F.softplus(z[n]).mean()
    pn = positive + negative
    for target in (0., 1., None):
        q = torch.full_like(z, target) if target is not None else z.sigmoid()
        losses, _ = objectives(z, q, groups, pi, 'nnnu')
        raw = (positive + F.softplus(z[u]).mean() - pi * F.softplus(z[p]).mean() if target == 0
               else negative + F.softplus(-z[u]).mean() - (1 - pi) * F.softplus(-z[n]).mean())
        g = gradients(x, z, losses)
        if target is None:
            assert g['Soft'].count_nonzero() == 0
            for key in ('Corrected', 'Corrected-Mix'):
                torch.testing.assert_close(g[key], g['PN'], atol=0, rtol=0)
        else:
            for key, weight in [('PN', 0.), ('Corrected-Mix', .5), ('Corrected', 1.)]:
                expected = (1 - weight) * pn + weight * raw
                torch.testing.assert_close(losses[key], expected)
                torch.testing.assert_close(g[key], torch.autograd.grad(expected, w, retain_graph=True)[0].flatten())
    # Force a negative NU correction and check that its derivative is removed.
    clipped = torch.cat((torch.zeros(8), torch.full((8,), -5.), torch.full((16,), 5.))).requires_grad_()
    losses, correction = objectives(clipped, clipped.sigmoid(), groups, pi, 'nnnu')
    assert correction < 0 and torch.autograd.grad(losses['PNU'], clipped)[0][u].count_nonzero() == 0
    q = torch.rand(32, generator=rng, requires_grad=True)
    losses, _ = objectives(z, q, groups, pi, 'nnnu')
    ce = F.cross_entropy(logits, torch.stack((1-q, q), 1).detach(), reduction='none')
    ref = pn + ce[u].mean() - pi*ce[p].mean() - (1-pi)*ce[n].mean()
    g = gradients(x, z, losses)
    for name, loss in [('Corrected', ref), ('Soft', ce[u].mean()), ('PNU', losses['PNU'])]:
        torch.testing.assert_close(g[name], torch.autograd.grad(loss, w, retain_graph=True)[0].flatten())
    assert torch.autograd.grad(losses['Corrected'], q, allow_unused=True)[0] is None
    print('Risk, weighting, frozen reference and last-layer gradient checks passed', flush=True)


def draws(labels):
    rng = np.random.default_rng(SEED)
    strata = [np.flatnonzero(labels.numpy() == y) for y in (1, 0)]
    counts = [round(.05 * len(ids)) for ids in strata]
    for _ in range(REPEATS):
        p, n = (rng.permutation(ids)[:k] for ids, k in zip(strata, counts, strict=True))
        u = np.setdiff1d(np.arange(len(labels)), np.concatenate((p, n)))
        pool = tuple(torch.from_numpy(a) for a in (p, n, u))
        batch = tuple(torch.from_numpy(rng.choice(a, k, replace=False))
                      for a, k in zip((p, n, u), (8, 8, 16), strict=True))
        yield {'pool': pool, 'batch': batch}


def statistics(samples, oracle, pn):
    # FP32 gradients, double precision only for reporting across draws.
    g, ref, base = torch.stack(samples).double(), oracle.double(), torch.stack(pn).double()
    norm2 = ref.square().sum()
    error = (g - ref).square().sum(1) / norm2
    bias2 = (g.mean(0) - ref).square().sum() / norm2
    dispersion = (g - g.mean(0)).square().sum(1) / norm2
    torch.testing.assert_close(error.mean(), bias2 + dispersion.mean())
    valid = g.norm(dim=1) > 0
    cos = ((g @ ref) / (g.norm(dim=1) * norm2.sqrt())).clamp(-1, 1)
    reverse = (cos[valid] < 0).double()
    delta = g - base
    # Exact MSE difference vs PN = added squared norm + interaction with PN error.
    cost = delta.square().sum(1) / norm2
    interaction = 2 * ((base - ref) * delta).sum(1) / norm2
    summary = dict(cos_mean=cos[valid].mean().item() if valid.any() else None,
                   cos_sd=cos[valid].std().item() if valid.sum() > 1 else None,
                   mse_mean=error.mean().item(), mse_sd=error.std().item(),
                   bias_sq=bias2.item(), variance=dispersion.mean().item(),
                   opposite=reverse.mean().item() if valid.any() else None,
                   opposite_sd=reverse.std().item() if valid.sum() > 1 else None,
                   zero_count=int((~valid).sum()), delta_sq=cost.mean().item(), interaction=interaction.mean().item())
    return summary, [(float(c) if ok else None, float(e)) for c, e, ok in zip(cos, error, valid, strict=True)]


def diagnose(dataset, out, ids, labels, mode):
    cached = {m: torch.load(out / f'{m}.pt', map_location='cpu', weights_only=True) for m in MODELS}
    if any(t['ids'] != ids or t['features'].shape != (len(ids), 768)
           or not torch.isfinite(t['z']).all() for t in cached.values()):
        raise ValueError('Invalid validation cache')
    probabilities = {m: t['z'].sigmoid() for m, t in cached.items()}
    schedule = list(draws(labels))
    p, n, u = map(len, schedule[0]['pool'])
    prior = p / (p + n)
    scores, summaries, trials = [], [], []
    for model, t in cached.items():
        x, z = t['features'], t['z'].requires_grad_()
        oracle = gradients(x, z, {'oracle': F.binary_cross_entropy_with_logits(z, labels)})['oracle']
        precision, recall, _ = precision_recall_curve(labels, probabilities[model])
        scores.append((model, len(ids), int(labels.sum()), p, n, u, prior, mode, oracle.norm().item(),
                       roc_auc_score(labels, probabilities[model]), auc(recall, precision),
                       (probabilities[model] - labels).square().mean().item()))
        for scale in ('pool', 'batch'):
            values = {('-', 'Oracle'): [oracle] * REPEATS}
            clipped = 0
            for draw in schedule:
                groups = draw[scale]
                losses = {}
                for source, q in probabilities.items():
                    estimates, correction = objectives(z, q, groups, prior, mode)
                    for name, loss in estimates.items():
                        key = ('-' if name in ('PN', 'PNU') else source, name)
                        losses[key] = loss
                clipped += int(correction < 0)
                g = gradients(x, z, losses)
                if g[model, 'Soft'].count_nonzero():
                    raise ValueError('Nonzero self-reference gradient')
                for name in ('Corrected', 'Corrected-Mix'):
                    torch.testing.assert_close(g[model, name], g['-', 'PN'], atol=0, rtol=0)
                for key, grad in g.items():
                    values.setdefault(key, []).append(grad)
            for (source, name), samples in values.items():
                summary, detail = statistics(samples, oracle, values['-', 'PN'])
                key = (model, scale, source, name)
                summaries.append((*key, *summary.values(), clipped/REPEATS if name == 'PNU' else None))
                trials.extend((*key, i, *row) for i, row in enumerate(detail, 1))
    header = ('model', 'scale', 'reference', 'method')
    write_csv(out / 'summary.csv', (*header, *summary, 'clip_rate'), summaries)
    write_csv(out / 'trials.csv', (*header, 'draw', 'cos', 'mse'), trials)
    write_csv(out / 'validation.csv', ('model', 'size', 'positive', 'P', 'N', 'U', 'prior', 'branch',
                                       'oracle_norm', 'roc_auc', 'pr_auc', 'brier'), scores)
    print(dataset, p, n, u, len(trials), 'gradient comparisons', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', choices=MODELS)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    check()
    if args.check:
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for dataset in DATASETS:
        checkpoint = Path('results/pnu_consistency') / dataset / 'seed42/label5'
        config = json.loads((checkpoint / 'config.json').read_text())
        if (config['seed'], config['percent'], config['max_length'], config['pnu_mode']) != (SEED, 5, 512, 'nnnu'):
            raise ValueError(checkpoint)
        ids, labels = validation(dataset, checkpoint)
        out = ROOT / dataset
        out.mkdir(parents=True, exist_ok=True)
        if args.cache:
            cache = out / f'{args.cache}.pt'
            if not cache.exists():
                extract(checkpoint / args.cache, ids, *validation_inputs(dataset, ids), args.device, cache)
        else:
            diagnose(dataset, out, ids, labels, config['pnu_mode'])


if __name__ == '__main__':
    main()
