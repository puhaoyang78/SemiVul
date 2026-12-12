"""Static full-training BCE references and paired minibatch gradients, with dropout off."""
import argparse

import numpy as np
import torch
from torch.nn import functional as F

from scripts.analyze_factorial import read_json
from scripts.analyze_pnu_representativeness import risks
from scripts.run_baseline_benchmarks import load_model
from scripts.run_icvul import write_csv, write_json
from scripts.run_pnu import DATASETS, SEED, original_data
from scripts.run_pnu_bottleneck import BASE, ROOT, STAGES
from src.model import batches, tokenize
from src.pnu import bce_risks, oracle_loss, sample_schedule

PROBES = 16


def training_batches(train, labeled, steps):
    labels = np.asarray([labeled.get(i, -1) for i in train])
    groups = [np.flatnonzero(labels == y) for y in (1, 0, -1)]
    schedule = [sample_schedule(indices, size, steps, SEED + j)
                for j, (indices, size) in enumerate(zip(groups, (8, 8, 16), strict=True))]
    return groups, schedule


def forward(model, batch):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = model(**batch).logits.float()
    return logits[:, 1] - logits[:, 0]


def full_reference(model, tokenizer, inputs, truth, device):
    # One complete pass. Each summand has weight 1 / size, including the final partial batch.
    model.zero_grad(set_to_none=True)
    margins = np.empty(len(inputs), dtype=np.float32)
    for ids, batch in batches(tokenizer, inputs, range(len(inputs)), 32, device):
        z = forward(model, batch)
        F.binary_cross_entropy_with_logits(z, truth[ids], reduction='sum').div(len(inputs)).backward()
        margins[ids] = z.detach().cpu().numpy()
    reference = torch.cat([p.grad.flatten() for p in model.parameters()])
    model.zero_grad(set_to_none=True)
    return margins, reference


def blocks(model):
    layers = {'all': slice(None)}
    offset = 0
    for name, param in model.named_parameters():
        end = offset + param.numel()
        for key in ('roberta.encoder.layer.0', 'roberta.encoder.layer.5', 'roberta.encoder.layer.11', 'classifier'):
            if name.startswith(key + '.'):
                start = layers[key].start if key in layers else offset
                layers[key] = slice(start, end)
        offset = end
    if len(layers) != 5:
        raise ValueError('Expected CodeBERT blocks and classifier')
    return layers


def gradient_metrics(model, reference, batch, y, prior):
    p, n, u = forward(model, batch).split((8, 8, 16))
    r = bce_risks(p, n, u, prior)
    base = r['pn']
    neg = (1-prior)*F.softplus(n).mean()
    positive = .5*(y*F.softplus(-u)).mean()
    negative = .5*((1-y)*F.softplus(-u)).mean()
    subtract = -.5*(1-prior)*F.softplus(-n).mean()
    raw = .5*(base + neg) + positive + negative + subtract
    losses = {'pn': base, 'pnu': .5*(base+r['nnnu']), 'raw': raw,
              'oracle': oracle_loss(base, n, u, y, prior, 'oracle')[0],
              'u_bce': oracle_loss(base, n, u, y, prior, 'u_bce')[0],
              'u_positive': positive, 'u_negative': negative, 'n_subtract': subtract}
    active = float(r['nu_correction'].detach()) > 0
    parts = blocks(model)
    rows = []
    for name, loss in losses.items():
        grad = torch.cat([g.flatten() for g in torch.autograd.grad(loss, tuple(model.parameters()),
                                                                   retain_graph=True)])
        for layer, block in parts.items():
            ref, g = reference[block], grad[block]
            norm, target = g.norm(), ref.norm()
            dot = g @ ref
            rows.append((name, layer, torch.stack([target, norm, dot, (g-ref).norm()])))
        del grad, g
    values = torch.stack([row[-1] for row in rows]).cpu().numpy().astype(float)
    if not np.isfinite(values).all() or (values[:, 0] <= 0).any():
        raise ValueError('Invalid gradient or null reference')
    for (name, layer, _), (target, norm, dot, error) in zip(rows, values, strict=True):
        yield (int(y.sum()), int(active), name, layer, target, norm, norm/target,
               dot/(norm*target) if norm else None, dot/target**2, (error/target)**2)


def probe(dataset, stages, device):
    suffix = f'{dataset}/seed{SEED}/label5'
    out = ROOT / suffix
    cfg = read_json(out / 'config.json')['classification']
    rows, splits, labeled = original_data(dataset)
    train = sorted(splits['train'])
    groups, schedule = training_batches(train, labeled[5], cfg['steps'])
    tokenizer, inputs = tokenize([rows[i] for i in train], cfg['model'], cfg['max_length'])
    truth = np.array([rows[i].label for i in train])
    source = np.array([rows[i].source_row for i in train])
    y = torch.tensor(truth, device=device, dtype=torch.float)
    indices = np.random.default_rng(SEED).choice(cfg['steps'], PROBES, replace=False)
    for stage in stages:
        folder = out / 'diagnostics' / stage
        folder.mkdir(parents=True, exist_ok=True)
        if (folder/'gradients.csv').exists():
            continue
        path = BASE / suffix / 'mlm' if stage == 'mlm' else out / ('replay' if stage == 'pnu' else stage)
        torch.manual_seed(SEED)
        model = load_model(path, device).eval()
        print(dataset, stage, 'full train gradient', len(train), flush=True)
        z, ref = full_reference(model, tokenizer, inputs, y, device)
        np.savez(folder/'train_scores.npz', margin=z, source_row=source)
        risk = risks(z.astype(float), groups, schedule, truth)
        write_json(folder/'risk.json', risk)
        records = []
        for step in indices:
            ids = np.concatenate([s[step] for s in schedule])
            batch = tokenizer.pad({'input_ids': [inputs[i] for i in ids]}, padding=True,
                                  pad_to_multiple_of=8, return_tensors='pt').to(device)
            for record in gradient_metrics(model, ref, batch, y[ids[16:]], cfg['prior']):
                records.append((step+1, *record))
        write_csv(folder/'gradients.csv', ('draw', 'u_pos', 'active', 'term', 'layer', 'ref_norm',
                  'norm', 'relative_norm', 'cos', 'projection', 'relative_mse'), records)
        print(dataset, stage, 'completed', len(records), 'comparisons', flush=True)
        del model, ref


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=DATASETS)
    parser.add_argument('--stages', nargs='+', choices=STAGES, default=STAGES)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    for dataset in args.datasets:
        probe(dataset, args.stages, torch.device(args.device))
