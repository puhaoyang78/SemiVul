"""Matched class weighting and clipping diagnostics for Random MLM + PN/nnNU."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.analyze_factorial import read_json
from scripts.probe_pnu_gradients import forward, training_batches
from scripts.run_baseline_benchmarks import protocol, save
from scripts.run_icvul import read_csv, write_csv, write_json
from scripts.run_pnu import DATASETS, SEED, score_checkpoint
from scripts.run_pnu_bottleneck import BASE, ROOT as ORACLE
from scripts.run_pnu_rank import matched_data, matched_inputs
from src.pnu import bce_risks, oracle_loss, train_risk

ROOT = Path('results/pnu_balance')
ARMS = ('pn', 'pnu', 'oracle')
PROBES = 32


def check_risks():
    for pi in (.056, .457, .5):
        for shift in (-6., 6.):
            z = torch.linspace(-1., 1., 32, dtype=torch.float64).requires_grad_()
            p, n, u = z.split((8, 8, 16))
            u = u + shift
            a, b = (F.softplus(-p).mean(), F.softplus(n).mean())
            correction = F.softplus(-u).mean() - (1-pi)*F.softplus(-n).mean()
            for balanced in (False, True):
                weight = .5 if balanced else pi
                r = bce_risks(p, n, u, pi, balanced=balanced)
                torch.testing.assert_close(r['nu_correction'], correction)
                pn = weight*a + (1-weight)*b
                torch.testing.assert_close(r['pn'], pn)
                for y in (None, torch.zeros_like(u), torch.arange(16) % 2, torch.ones_like(u)):
                    if y is None:
                        loss = .5*(r['pn'] + r['nnnu'])
                        term = correction.relu()
                    else:
                        loss, _ = oracle_loss(r['pn'], n, u, y, pi, 'oracle', balanced=balanced)
                        term = (y*F.softplus(-u)).sum()/16
                    expected = .5*weight*a + (1-weight)*b + .5*weight/pi*term
                    torch.testing.assert_close(loss, expected)
                    actual, ref = [torch.autograd.grad(v, z, retain_graph=True)[0] for v in (loss, expected)]
                    torch.testing.assert_close(actual, ref)
    print('Class weights, prior subtraction, clipping and Oracle gradients verified', flush=True)


def probe(model, snapshots, y, prior, arm, balanced, norms, margins, device, dest):
    """Restore sampled pre-update states after training. No optimizer or label access in capture."""
    def norm(loss):
        grads = torch.autograd.grad(loss, tuple(model.parameters()), retain_graph=True)
        return torch.stack([g.norm() for g in grads]).norm().item()

    records = []
    model.train()
    for i, (state, batch, rng) in snapshots.items():
        model.load_state_dict(state)
        torch.cuda.set_rng_state(rng, device)
        z = forward(model, {k: v.to(device) for k, v in batch.items()})
        torch.testing.assert_close(z.detach().cpu(), margins[i], rtol=0, atol=0)
        p, n, u = z.split((8, 8, 16))
        truth = torch.as_tensor(y[i], dtype=torch.float32, device=device)
        positive = (truth * F.softplus(-u)).mean()
        residual = ((1-truth) * F.softplus(-u)).mean() - (1-prior)*F.softplus(-n).mean()
        a_norm, residual_norm = norm(positive), norm(residual)
        for use_balance in (False, True):
            r = bce_risks(p, n, u, prior, balanced=use_balance)
            live = arm == 'oracle' or r['nu_correction'].item() > 0
            if arm == 'oracle':
                loss, _ = oracle_loss(r['pn'], n, u, truth, prior, 'oracle', balanced=use_balance)
            else:
                loss = .5 * (r['pn'] + r['nnnu'])
            total = norm(loss)
            if use_balance == balanced:
                np.testing.assert_allclose(total, norms[i], rtol=.001, atol=1e-5)
            scale = (.25/prior if use_balance else .5) if live else 0.
            clip = min(1., 1./(total + 1e-6))
            pos = scale*a_norm
            residual_part = scale*residual_norm if arm == 'pnu' else 0.
            records.append((i+1, int(truth.sum()), int(use_balance), int(live), total, clip, pos,
                            residual_part, pos*clip, residual_part*clip))
    write_csv(dest, ('step', 'positives', 'balanced', 'active', 'norm', 'clip_factor', 'positive',
                     'residual', 'positive_clipped', 'residual_clipped'), records)


def run(dataset, balanced, device):
    suffix, rows, splits, labeled, pool, cfg = matched_data(dataset, 5, device)
    source, previous = BASE / suffix, ORACLE / suffix
    folder = ROOT / suffix / ('balanced' if balanced else 'replay')
    old = read_json(source / 'config.json')
    if (cfg != old['classification'] or cfg != read_json(previous/'config.json')['classification']
            or old['mlm_source'] != 'all_train' or cfg['pnu_mode'] != 'nnnu'
            or {int(r['source_row']):int(r['label']) for r in read_csv(source/'random/labeled.csv')}
            != {rows[i].source_row:y for i, y in labeled.items()}
            or set(pool) != set(splits['train']) - labeled.keys()
            or set(pool).intersection(splits['valid'] + splits['test'])):
        raise ValueError('Mismatched Random/all-train protocol')
    folder.mkdir(parents=True, exist_ok=True)
    indices = np.random.default_rng(SEED).choice(cfg['steps'], PROBES, replace=False).tolist()
    protocol(folder, dict(start=str(source/'mlm'), classification=cfg, balanced=balanced,
                          probe_steps=sorted(i+1 for i in indices), clip_grad_norm=1.0))
    tokenizer, inputs = matched_inputs(rows, splits, labeled, pool, cfg)
    train = sorted(splits['train'])
    _, schedule = training_batches(train, labeled, cfg['steps'])
    for arm in ARMS:
        dest = folder/f'{arm}_gradients.csv'
        if (folder/f'{arm}.json').exists() and (arm == 'pn' or dest.exists()):
            continue
        snapshots = {}

        def capture(step, model, batch):
            if step in indices:
                snapshots[step] = ({k:v.cpu() for k,v in model.state_dict().items()},
                                   {k:v.cpu() for k,v in batch.items()}, torch.cuda.get_rng_state(device))

        privileged = ('oracle', {i:rows[i].label for i in pool}) if arm == 'oracle' else None
        norms, margins = [], []
        print(dataset, folder.name, arm, flush=True)
        model, header, trace, usage = train_risk(source/'mlm', tokenizer, inputs, labeled, pool,
            'pn' if arm == 'pn' else 'nnnu', cfg, device, arm, ranking='none', privileged=privileged,
            balanced=balanced, grad_norms=norms, margins=margins, capture=capture if arm != 'pn' else None)
        ref = previous if arm == 'oracle' else source/'random'
        recorded = read_json(ref/f'{arm}_usage.json')
        for key in ('prior', 'updates', 'unique_samples', 'sample_draws', 'tokens'):
            if usage[key] != recorded[key]:
                raise ValueError(f'Mismatched {key}')
        original = np.genfromtxt(ref/f'{arm}_risks.csv', delimiter=',', names=True)
        z = torch.stack(margins).cpu()
        pn0 = bce_risks(z[0,:8], z[0,8:16], z[0,16:], cfg['prior'])['pn']
        np.testing.assert_allclose(pn0, original['pn'][0], atol=1e-6)
        if not balanced:
            usage['steps_matching_original_loss'] = int((abs(trace[:,0]-original['loss']) < 1e-6).sum())
        if arm == 'oracle':
            usage['counterfactual_nu_clip_rate'] = usage.pop('nu_clipped_fraction')
            usage.pop('pu_clipped_fraction')
        norms = torch.stack(norms).cpu().numpy()
        if len(norms) != cfg['steps'] or not np.isfinite(norms).all():
            raise ValueError('Invalid pre-clip norm trace')
        usage['gradient_clip_rate'] = float((norms > 1).mean())
        write_csv(folder/f'{arm}_risks.csv', ('update', *header, 'preclip_norm'),
                  ((i, *r, g) for i, (r, g) in enumerate(zip(trace, norms, strict=True), 1)))
        write_json(folder/f'{arm}_usage.json', usage)
        np.save(folder/f'{arm}_margins.npy', z.numpy())
        save(model, folder/arm)
        score_checkpoint(model, folder/arm, arm, tokenizer, inputs, rows, splits, cfg, device, folder)
        if snapshots:
            truth = np.array([rows[i].label for i in train])
            probe(model, snapshots, truth[schedule[2]], cfg['prior'], arm, balanced, norms, z, device, dest)
        del model, snapshots


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=DATASETS)
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    check_risks()
    for dataset in args.datasets:
        run(dataset, not args.replay, torch.device(args.device))
