"""Two supervised encoders, a shared readout and a single distilled student."""
from math import ceil
from random import Random

import numpy as np
import torch
from torch.nn import functional as F

from src.model import initialize, pad, schedule, update

# Fixed supervised budgets for each encoder and for the shared head at all label rates.
SUPERVISED_STEPS = {'reveal': 359, 'devign': 359, 'diversevul': 2443}
STUDENT_BATCH = 32
EPOCHS = 9


def configuration(dataset, rate, n, seed, path):
    common = dict(learning_rate=2e-5, weight_decay=.01, gradient_clip=1., optimizer='AdamW',
                  scheduler='linear', warmup_fraction=.1)
    steps = SUPERVISED_STEPS[dataset]
    supervised = dict(common, steps=steps, warmup_steps=round(.1*steps), weighting='empirical class prior')
    student_steps = ceil(EPOCHS*n/STUDENT_BATCH)
    return dict(dataset=dataset, percent=rate, seed=seed, model=str(path), samples=n, max_length=512,
                bf16=True, eval_batch_size=128, encoder=dict(supervised, per_class=8),
                head=dict(supervised, per_class=16),
                student=dict(common, steps=student_steps, warmup_steps=round(.1*student_steps),
                             epochs=EPOCHS, batch_size=STUDENT_BATCH, temperature=1., kl=1., mse=1.,
                             selection='validation PR-AUC, earliest tie', threshold='validation MCC'))


def folds(y, seed):
    """Stratify and allocate odd remainders so both class counts and sizes differ by at most one."""
    a = np.zeros(len(y), dtype=bool)
    for label in (0, 1):
        ids = np.flatnonzero(y == label).tolist()
        if len(ids) < 2:
            raise ValueError('Two-fold learning requires at least two labels per class')
        count = round(len(ids)/2) if label == 0 else round(len(y)/2)-int(a.sum())
        count = min(ceil(len(ids)/2), max(len(ids)//2, count))
        a[Random(seed+label).sample(ids, count)] = True
    return a


def batches(ids, size, steps, seed):
    rng = np.random.default_rng(seed)
    draws = steps*size
    order = np.concatenate([rng.permutation(ids) for _ in range(ceil(draws/len(ids)))])
    return order[:draws].reshape(steps, size)


def fit_supervised(config, y, ids, tokenizer, tokens, device, *, features=None):
    seed = config['seed']
    cfg = config['encoder' if features is None else 'head']
    per_class = cfg['per_class']
    positives, negatives = (ids[y[ids] == label] for label in (1, 0))
    prior = len(positives)/len(ids)
    order = np.concatenate([batches(positives, per_class, cfg['steps'], seed),
                            batches(negatives, per_class, cfg['steps'], seed+1)], axis=1)
    net = initialize(config['model'], seed, device)
    if features is not None:
        net = net.classifier
    net.train()
    optimizer, scheduler = schedule(net, cfg)
    for step, idx in enumerate(order, 1):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config['bf16']):
            if features is None:
                logits = net(**pad(tokenizer, tokens, idx, device)).logits.float()
            else:
                logits = net(features[idx].to(device).unsqueeze(1)).float()
        gap = logits[:, 1]-logits[:, 0]
        loss = prior*F.softplus(-gap[:per_class]).mean() + (1-prior)*F.softplus(gap[per_class:]).mean()
        update(net, loss, optimizer, scheduler)
        if step % 200 == 0 or step == cfg['steps']:
            print('supervised', step, '/', cfg['steps'], float(loss.detach()), flush=True)
    return net.eval().requires_grad_(False)


def head_inputs(left, right, in_a, *, within=False):
    # Membership in A selects EB unless the in-fold ablation is requested.
    select_left = in_a if within else ~in_a
    return torch.where(torch.as_tensor(select_left)[:, None], left, right)


def readout(head, x):
    # Keep both dropout layers off, including when the student head is trainable.
    if head.training:
        raise ValueError('Expected a head in evaluation mode')
    hidden = torch.tanh(head.dense(x))
    return head.out_proj(hidden).float(), hidden.float()


@torch.no_grad()
def targets(head, left, right, config, device):
    probability, representation = [], []
    size = config['eval_batch_size']
    for a, b in zip(left.split(size), right.split(size), strict=True):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config['bf16']):
            la, ha = readout(head, a.to(device))
            lb, hb = readout(head, b.to(device))
        probability.append(((la.softmax(1)[:, 1]+lb.softmax(1)[:, 1])/2).cpu())
        representation.append(((ha+hb)/2).cpu())
    return torch.cat(probability), torch.cat(representation)


def student_from_head(config, head, device, *, train_head=False):
    net = initialize(config['model'], config['seed'], device)
    if head is not None:
        net.classifier.load_state_dict(head.state_dict())
    elif not train_head:
        raise ValueError('A fresh head must be trainable')
    net.classifier.requires_grad_(train_head).eval()
    return net


def distillation_step(net, batch, probability, representation, bf16):
    net.roberta.train()
    with torch.autocast(probability.device.type, dtype=torch.bfloat16, enabled=bf16):
        x = net.roberta(**batch).last_hidden_state[:, 0]
        logits, hidden = readout(net.classifier, x)
    soft = torch.stack([1-probability, probability], dim=1)
    kl = F.kl_div(logits.log_softmax(1), soft, reduction='batchmean')
    return kl, None if representation is None else F.mse_loss(hidden, representation)


def student_batches(n, seed):
    rng = np.random.default_rng(seed+2)
    indices = np.concatenate([rng.permutation(n) for _ in range(EPOCHS)])
    return [indices[j:j+STUDENT_BATCH] for j in range(0, len(indices), STUDENT_BATCH)]
