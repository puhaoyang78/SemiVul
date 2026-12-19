import random
from math import ceil
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification

from src.model import optimize, pad_inputs


def bce_risks(positive, negative, unlabeled, prior, *, balanced=False):
    def costs(scores):
        return F.softplus(-scores), F.softplus(scores)

    return conditional_risks(costs(positive), costs(negative), costs(unlabeled), prior, balanced=balanced)


def conditional_risks(positive, negative, unlabeled, prior, *, balanced=False):
    """PN, PU and NU risks from paired per-function positive and negative costs."""
    p1, p0 = positive
    n1, n0 = negative
    u1, u0 = unlabeled
    weight = .5 if balanced else prior
    positive_risk = weight * p1.mean()
    negative_risk = (1 - weight) * n0.mean()
    risks = {'pn': positive_risk + negative_risk}
    if u1.numel():
        pu_correction = u0.mean() - prior * p0.mean()
        nu_correction = u1.mean() - (1 - prior) * n1.mean()
        # Change the class weights only after subtracting the true mixture component.
        pu = pu_correction.relu() * (.5 / (1 - prior)) if balanced else pu_correction.relu()
        nu = nu_correction.relu() * (.5 / prior) if balanced else nu_correction.relu()
        risks.update(nnpu=positive_risk + pu, nnnu=negative_risk + nu,
                     pu_correction=pu_correction, nu_correction=nu_correction)
    return risks


def relative_pair_scores(vectors, ids, positive, negative, precision=None):
    """Score valid anchor/positive/negative triples from normalized features."""
    reference_count = positive + negative
    references = vectors[..., :reference_count, :].transpose(-1, -2)
    if precision is not None:
        references = precision @ references
    similarity = vectors @ references
    contrast = similarity[..., :positive, None] - similarity[..., None, positive:]
    distinct = ids[..., :, None] != ids[..., None, :reference_count]
    paired = distinct[..., :positive, None] & distinct[..., None, positive:]
    return contrast, paired


def relative_risks(cls, ids, each, prior, *, use_unlabeled, precision=None):
    """Average pair losses per anchor before estimating the PN and nnNU risks."""
    count = len(ids) if use_unlabeled else 2 * each
    vectors = F.normalize(cls[:count].float(), dim=-1)
    contrast, paired = relative_pair_scores(vectors, ids[:count], each, each, precision)
    pairs_per_anchor = paired.sum(dim=(1, 2)).clamp_min(1)

    def expected(pair_loss):
        return (pair_loss * paired).sum(dim=(1, 2)) / pairs_per_anchor

    positive = expected(F.softplus(-contrast))
    negative = expected(F.softplus(contrast))
    from_n = (1 - prior) * negative[each:2 * each].mean()
    risks = {'repr_pn': prior * positive[:each].mean() + from_n}
    if use_unlabeled:
        correction = positive[2 * each:].mean() - (1 - prior) * positive[each:2 * each].mean()
        risks.update(repr_nnnu=from_n + correction.relu(), repr_nu_correction=correction)
    return risks


def symmetric_kl(first, second):
    """Half the sum of both Bernoulli KLs, using positive-minus-negative logits."""
    return .5 * (first.sigmoid() - second.sigmoid()) * (first - second)


def paired_risks(first, second, each, prior, mode, consistency):
    # Nonnegative corrections apply separately to each forward, before averaging.
    def risk(logits):
        end = 2 * each
        return bce_risks(logits[:each], logits[each:end], logits[end:] if mode != 'pn' else logits[:0], prior)

    left, right = risk(first), risk(second)
    risks = {key: .5 * (left[key] + right[key]) for key in left}
    base = risks['pn'] if mode == 'pn' else .5 * (risks['pn'] + risks[mode])
    divergence = symmetric_kl(first, second)
    labeled, unlabeled = divergence[:2*each].mean(), divergence[2*each:].mean()
    risks.update(base=base, kl_l=labeled, kl_u=unlabeled)
    if mode != 'pn':
        for key in ('pu_correction', 'nu_correction'):
            risks[key + '_clipped'] = .5 * ((left[key] < 0).float() + (right[key] < 0).float())
    loss = base if consistency == 'none' else base + .5 * {'l': labeled, 'u': unlabeled}[consistency]
    return loss, risks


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


def oracle_loss(pn, negative, unlabeled, truth, prior, kind, *, balanced=False):
    """Privileged training-pool diagnostics. The denominator is always |U|."""
    if kind == 'oracle':
        u_term = (truth * F.softplus(-unlabeled)).mean()
        second = (.5 * F.softplus(negative).mean() + (.5 / prior) * u_term if balanced
                  else (1 - prior) * F.softplus(negative).mean() + u_term)
    elif kind == 'u_bce':
        second = u_term = F.binary_cross_entropy_with_logits(unlabeled, truth)
    else:
        raise ValueError(kind)
    return .5 * (pn + second), u_term


def train_risk(path, tokenizer, inputs, labeled, pool, mode, config, device, name, *, pseudo_labels=None,
               ranking=None, privileged=None, checkpoints=None, margins=None, balanced=False,
               grad_norms=None, capture=None, model_class=AutoModelForSequenceClassification,
               cls_features=None, relative_precision=None, unlabeled_batch_order=None):
    seed, steps, batch = (config[key] for key in ('seed', 'steps', 'batch_size'))
    if mode not in ('pn', 'nnpu', 'nnnu') or batch % 4:
        raise ValueError('Risk batches require PN, nnPU or nnNU and a multiple of four samples')
    positives = sorted(i for i, y in labeled.items() if y == 1)
    negatives = sorted(i for i, y in labeled.items() if y == 0)
    # The 'none' objective still uses the matched P/N/U batch.
    consistency = config.get('consistency')
    paired = consistency is not None
    relative = config.get('relative')
    if relative_precision is not None and relative is None:
        raise ValueError('Fixed precision is only used by the relative representation risk')
    if relative is not None and (relative not in ('pn', 'pnu') or mode != 'nnnu' or ranking != 'none'
                                 or paired or balanced or privileged is not None or pseudo_labels is not None
                                 or cls_features is not None):
        raise ValueError('Relative representation risks require matched end-to-end nnNU training')
    if balanced and (mode not in ('pn', 'nnnu') or ranking != 'none' or paired or pseudo_labels is not None
                     or (privileged is not None and privileged[0] != 'oracle')):
        raise ValueError('Balanced risks require matched PN, nnNU or Oracle-PNU')
    if privileged is not None:
        kind, truth = privileged
        if (mode != 'nnnu' or ranking != 'none' or paired or pseudo_labels is not None
                or truth.keys() != set(pool) or labeled.keys() & truth.keys() or not set(truth.values()) <= {0, 1}):
            raise ValueError('Oracle diagnostics require exactly the disjoint binary training pool')
    if paired and (consistency not in ('none', 'l', 'u') or ranking is not None or pseudo_labels is not None):
        raise ValueError('Paired dropout requires an exclusive consistency arm')
    matched = ranking is not None or paired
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
    if unlabeled_batch_order is not None:
        order = np.asarray(unlabeled_batch_order)
        if (not uses_u_batch or order.shape != (steps,) or order.dtype.kind not in 'iu'
                or not np.array_equal(np.sort(order), np.arange(steps))):
            raise ValueError('Unlabeled batch order must permute all scheduled batches once')
        u = u[order]
    q = (sample_schedule(sorted(pseudo_labels), pseudo_batch, steps, seed + 3) if pseudo_batch
         else np.empty((steps, 0), dtype=int))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = model_class.from_pretrained(path, num_labels=2, local_files_only=True).to(device)
    if relative_precision is not None:
        width = model.config.hidden_size
        if relative_precision.shape != (width, width):
            raise ValueError('Precision matrix does not match the CLS width')
        relative_precision = relative_precision.detach().to(device=device, dtype=torch.float32)
        if not torch.isfinite(relative_precision).all():
            raise ValueError('Nonfinite precision matrix')
    trainable = model
    if cls_features is not None:
        model.roberta.requires_grad_(False)
        trainable = model.classifier
    history = []
    tokens = {'unpadded': 0, 'padded': 0}

    def batches():
        for ids, pseudo_ids in zip(np.concatenate((p, n, u, q), axis=1), q, strict=True):
            batch = pad_inputs(tokenizer, inputs, ids)
            tokens['unpadded'] += int(batch['attention_mask'].sum())
            tokens['padded'] += batch['input_ids'].numel()
            if cls_features is not None:
                batch = {'cls': torch.stack([cls_features[i] for i in ids])}
            if privileged is not None:
                batch['oracle_targets'] = torch.tensor([truth[i] for i in ids[2*each:]], dtype=torch.float32)
            if pseudo_batch:
                batch['pseudo_targets'] = torch.tensor([pseudo_labels[i] for i in pseudo_ids], dtype=torch.float32)
            if relative is not None:
                batch['risk_sample_ids'] = torch.as_tensor(ids)
            yield {key: value.to(device) for key, value in batch.items()}

    def forward(net, batch):
        if cls_features is not None:
            return net(batch['cls'].unsqueeze(1)).float()
        return net(**batch).logits.float()

    def objective(model, batch):
        targets = batch.pop('pseudo_targets', None)
        hidden = batch.pop('oracle_targets', None)
        if capture is not None:
            capture(len(history), model, batch)
        if relative is not None:
            ids = batch.pop('risk_sample_ids')
            encoded = model(**batch, output_hidden_states=True)
            cls = encoded.hidden_states[-1][:, 0]
            output = encoded.logits.float()
        else:
            output = forward(model, batch)
        logit = output[:, 1] - output[:, 0]
        if margins is not None:
            margins.append(logit.detach())
        if paired:
            other = forward(model, batch)
            with torch.autocast(device.type, enabled=False):
                loss, risks = paired_risks(logit, other[:, 1] - other[:, 0], each, prior, mode, consistency)
            history.append(torch.stack([loss.detach(), *(value.detach() for value in risks.values())]))
            return loss
        with torch.autocast(device.type, enabled=False):
            positive, negative, unlabeled = logit[:each], logit[each:2 * each], logit[2 * each:risk_batch]
            risks = bce_risks(positive, negative, unlabeled if mode != 'pn' else unlabeled[:0], prior,
                              balanced=balanced)
            loss = risks['pn'] if mode == 'pn' else .5 * (risks['pn'] + risks[mode])
            if hidden is not None:
                loss, risks['oracle_u'] = oracle_loss(risks['pn'], negative, unlabeled, hidden, prior, kind,
                                                       balanced=balanced)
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
            if relative is not None:
                repr_risk = relative_risks(cls, ids, each, prior, use_unlabeled=relative == 'pnu',
                                          precision=relative_precision)
                repr_loss = repr_risk['repr_pn']
                if relative == 'pnu':
                    repr_loss = .5 * (repr_loss + repr_risk['repr_nnnu'])
                risks.update(base_loss=loss, repr_loss=repr_loss, **repr_risk)
                loss = loss + config['relative_weight'] * repr_loss
        history.append(torch.stack([loss.detach(), *(value.detach() for value in risks.values())]))
        return loss

    if paired and device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = perf_counter()
    optimize(trainable, batches(), objective, config, device, name, checkpoints, grad_norms=grad_norms)
    per_step = torch.stack(history).cpu().numpy()
    header = ('loss', 'pn') if mode == 'pn' else ('loss', 'pn', 'nnpu', 'nnnu', 'pu_correction', 'nu_correction')
    if privileged is not None:
        header += ('oracle_u',)
    if paired:
        header += ('base', 'kl_l', 'kl_u')
        if mode != 'pn':
            header += ('pu_correction_clipped', 'nu_correction_clipped')
    if joint:
        header += ('pnu_loss', 'pseudo_loss')
    if ranking in ('supervised', 'semisupervised'):
        header += ('rank_pn',)
        if ranking == 'semisupervised':
            header += ('rank_pu', 'rank_un', 'rank_semisupervised')
    if relative is not None:
        header += ('base_loss', 'repr_loss', 'repr_pn')
        if relative == 'pnu':
            header += ('repr_nnnu', 'repr_nu_correction')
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
    if paired:
        report.update(forward_batches=2 * steps, forward_samples=2 * steps * batch,
                      forward_tokens={k: 2 * v for k, v in tokens.items()})
        if device.type == 'cuda':
            report.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                          gpu=torch.cuda.get_device_name(device))
    if mode != 'pn' and paired:
        report.update(pu_clipped_fraction=report['mean_risks']['pu_correction_clipped'],
                      nu_clipped_fraction=report['mean_risks']['nu_correction_clipped'])
    elif mode != 'pn':
        report.update(pu_clipped_fraction=float((per_step[:, header.index('pu_correction')] < 0).mean()),
                      nu_clipped_fraction=float((per_step[:, header.index('nu_correction')] < 0).mean()))
    return model, header, per_step, report
