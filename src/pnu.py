import random
from math import ceil
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification

from src.model import optimize


def bce_risks(positive, negative, unlabeled, prior):
    positive_risk = prior * F.softplus(-positive).mean()
    negative_risk = (1 - prior) * F.softplus(negative).mean()
    risks = {'pn': positive_risk + negative_risk}
    if unlabeled.numel():
        pu_correction = F.softplus(unlabeled).mean() - prior * F.softplus(positive).mean()
        nu_correction = F.softplus(-unlabeled).mean() - (1 - prior) * F.softplus(-negative).mean()
        risks.update(nnpu=positive_risk + pu_correction.relu(), nnnu=negative_risk + nu_correction.relu(),
                     pu_correction=pu_correction, nu_correction=nu_correction)
    return risks


def ranking_risks(positive, negative, unlabeled):
    """Mean symmetric losses with a higher score preferred on the left."""
    pn = torch.sigmoid(negative[None, :] - positive[:, None]).mean()
    risks = {'rank_pn': pn}
    if unlabeled.numel():
        pu = torch.sigmoid(unlabeled[None, :] - positive[:, None]).mean()
        un = torch.sigmoid(negative[None, :] - unlabeled[:, None]).mean()
        risks.update(rank_pu=pu, rank_un=un, rank_semisupervised=.5 * pn + .5 * (pu + un - .5))
    return risks


def sample_schedule(ids, batch, steps, seed):
    rng = np.random.default_rng(seed)
    draws = batch * steps
    order = np.concatenate([rng.permutation(ids) for _ in range(ceil(draws / len(ids)))])
    return order[:draws].reshape(steps, batch)


def train_risk(path, tokenizer, inputs, labeled, pool, mode, config, device, name, *, pseudo_labels=None,
               ranking=None):
    seed, steps, batch = (config[key] for key in ('seed', 'steps', 'batch_size'))
    if mode not in ('pn', 'nnpu', 'nnnu') or batch % 4:
        raise ValueError('Risk batches require PN, nnPU or nnNU and a multiple of four samples')
    positives = sorted(i for i, y in labeled.items() if y == 1)
    negatives = sorted(i for i, y in labeled.items() if y == 0)
    # The 'none' objective still uses the matched P/N/U batch.
    matched = ranking is not None
    if ranking not in (None, 'none', 'supervised', 'semisupervised') or (matched and pseudo_labels is not None):
        raise ValueError('Matched ranking requires a supported objective and no pseudo-labels')
    uses_u_batch = mode != 'pn' or matched
    if not positives or not negatives or (uses_u_batch and not pool):
        raise ValueError('Non-empty required risk sample sources must be provided')
    prior = len(positives) / len(labeled)
    joint = pseudo_labels is not None
    if joint and (mode == 'pn' or not pseudo_labels.keys() <= set(pool) or pseudo_labels.keys() & labeled.keys()
                  or any(y not in (0, 1) for y in pseudo_labels.values())):
        raise ValueError('Joint PNU requires binary pseudo-labels from the unlabeled pool')
    pseudo_batch = config['pseudo_batch'] if pseudo_labels else 0
    risk_batch = batch - pseudo_batch
    if not 0 <= pseudo_batch < batch or risk_batch % 4:
        raise ValueError('Joint sampling must leave a positive PNU batch divisible by four')
    each = risk_batch // (4 if uses_u_batch else 2)
    p = sample_schedule(positives, each, steps, seed)
    n = sample_schedule(negatives, each, steps, seed + 1)
    u = (sample_schedule(pool, risk_batch // 2, steps, seed + 2) if uses_u_batch
         else np.empty((steps, 0), dtype=int))
    q = (sample_schedule(sorted(pseudo_labels), pseudo_batch, steps, seed + 3) if pseudo_batch
         else np.empty((steps, 0), dtype=int))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=2, local_files_only=True).to(device)
    history = []
    tokens = {'unpadded': 0, 'padded': 0}

    def batches():
        for ids, pseudo_ids in zip(np.concatenate((p, n, u, q), axis=1), q, strict=True):
            sequences = [inputs[i] for i in ids]
            batch = tokenizer.pad({'input_ids': sequences}, padding=True, pad_to_multiple_of=8, return_tensors='pt')
            tokens['unpadded'] += sum(map(len, sequences))
            tokens['padded'] += batch['input_ids'].numel()
            if pseudo_batch:
                batch['pseudo_targets'] = torch.tensor([pseudo_labels[i] for i in pseudo_ids], dtype=torch.float32)
            yield batch.to(device)

    def objective(model, batch):
        targets = batch.pop('pseudo_targets', None)
        output = model(**batch).logits.float()
        logit = output[:, 1] - output[:, 0]
        with torch.autocast(device.type, enabled=False):
            positive, negative, unlabeled = logit[:each], logit[each:2 * each], logit[2 * each:risk_batch]
            risks = bce_risks(positive, negative, unlabeled if mode != 'pn' else unlabeled[:0], prior)
            loss = risks['pn'] if mode == 'pn' else .5 * (risks['pn'] + risks[mode])
            if ranking in ('supervised', 'semisupervised'):
                semi = ranking == 'semisupervised'
                risks.update(ranking_risks(positive, negative, unlabeled if semi else unlabeled[:0]))
                rank = risks['rank_semisupervised'] if semi else risks['rank_pn']
                loss = loss + config['rank_weight'] * rank
            if joint:
                pseudo_loss = (F.binary_cross_entropy_with_logits(logit[risk_batch:], targets)
                               if targets is not None else loss.new_zeros(()))
                risks.update(pnu_loss=loss, pseudo_loss=pseudo_loss)
                loss = loss + config['pseudo_weight'] * pseudo_loss
        history.append(torch.stack([loss.detach(), *(value.detach() for value in risks.values())]))
        return loss

    start = perf_counter()
    model = optimize(model, batches(), objective, config, device, name)
    per_step = torch.stack(history).cpu().numpy()
    header = ('loss', 'pn') if mode == 'pn' else ('loss', 'pn', 'nnpu', 'nnnu', 'pu_correction', 'nu_correction')
    if joint:
        header += ('pnu_loss', 'pseudo_loss')
    if ranking in ('supervised', 'semisupervised'):
        header += ('rank_pn',)
        if ranking == 'semisupervised':
            header += ('rank_pu', 'rank_un', 'rank_semisupervised')
    if len(per_step) != steps or not np.isfinite(per_step).all():
        raise RuntimeError(f'Incomplete or non-finite risk trace in {name}')
    counts = {'positive': p.size, 'negative': n.size, 'unlabeled': u.size}
    schedules = (p, n, u)
    if joint:
        counts['pseudo'] = q.size
        schedules += (q,)
    report = {'updates': steps, 'prior': prior, 'sample_draws': counts,
              'unique_samples': {key: int(np.unique(values).size) for key, values in zip(counts, schedules, strict=True)},
              'tokens': tokens, 'optimization_seconds': perf_counter() - start,
              'mean_risks': {key: float(column.mean()) for key, column in zip(header, per_step.T, strict=True)}}
    if mode != 'pn':
        report.update(pu_clipped_fraction=float((per_step[:, header.index('pu_correction')] < 0).mean()),
                      nu_clipped_fraction=float((per_step[:, header.index('nu_correction')] < 0).mean()))
    return model, header, per_step, report
