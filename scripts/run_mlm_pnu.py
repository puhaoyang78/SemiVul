"""Five full passes of MLM, either before PNU or alongside the same PNU batches."""
import argparse
import json
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from transformers import (AutoModelForMaskedLM, AutoModelForSequenceClassification,
                          DataCollatorForLanguageModeling, get_linear_schedule_with_warmup)

from scripts.run_baseline_benchmarks import protocol, save
from scripts.run_icvul import write_csv, write_json
from scripts.run_motivation import score
from scripts.run_pnu import BATCH, DATASETS, SEED
from scripts.run_pnu_rank import OUTPUT as PNU_BASELINES, matched_data, matched_inputs
from scripts.run_pnu_tapt import MLM, check_heads, classify, mlm_loss
from src.evaluation import evaluate, validation_threshold
from src.model import batches, predict, tokenize
from src.pnu import bce_risks, sample_schedule

ROOT = Path('results/mlm_pnu')
EPOCHS = 5


def schedules(train, labeled, pool):
    train = sorted(train)
    if set(labeled) & set(pool) or sorted([*labeled, *pool]) != train:
        raise ValueError('P, N and U must partition the training split')
    mlm = sample_schedule(train, len(train), EPOCHS, SEED)
    steps = ceil(len(train) / BATCH) * EPOCHS
    pos = sorted(i for i, y in labeled.items() if y == 1)
    neg = sorted(i for i, y in labeled.items() if y == 0)
    pnu = np.concatenate([sample_schedule(pos, 8, steps, SEED),
                          sample_schedule(neg, 8, steps, SEED + 1),
                          sample_schedule(pool, 16, steps, SEED + 2)], axis=1)
    if not np.all(np.sort(mlm, axis=1) == train):
        raise ValueError('MLM epoch is not a permutation')
    return mlm, pnu.reshape(EPOCHS, -1, BATCH)


def initialize(path, device):
    torch.manual_seed(SEED)
    mlm, info = AutoModelForMaskedLM.from_pretrained(path, local_files_only=True, output_loading_info=True)
    if any(not k.startswith('lm_head.') for k in info['missing_keys']):
        raise ValueError('Incomplete encoder')
    torch.manual_seed(SEED)
    pnu = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True, num_labels=2)
    pnu.roberta = mlm.roberta
    models = torch.nn.ModuleDict({'mlm': mlm, 'pnu': pnu}).to(device)
    mlm.tie_weights()
    if mlm.roberta is not pnu.roberta or not all(p.requires_grad for p in mlm.roberta.parameters()):
        raise ValueError('Expected one trainable encoder')
    return models


def masker(tokenizer, seed, validation=False):
    collator = DataCollatorForLanguageModeling(tokenizer, mlm_probability=MLM['mlm_probability'],
                                               mask_replace_prob=1. if validation else .8,
                                               random_replace_prob=0. if validation else .1)
    # Isolate mask draws from dropout, initialization and evaluation.
    collator.generator = torch.Generator().manual_seed(seed)
    return collator


def masked(batch, collator, special):
    excluded = torch.isin(batch['input_ids'], special)
    batch['input_ids'], batch['labels'] = collator.torch_mask_tokens(batch['input_ids'], excluded)
    return int((~excluded).sum()), int(batch['labels'].ne(-100).sum())


def pnu_loss(model, batch, cfg):
    with torch.autocast(batch['input_ids'].device.type, dtype=torch.bfloat16, enabled=cfg['bf16']):
        logits = model(**batch).logits.float()
    s = logits[:, 1] - logits[:, 0]
    risk = bce_risks(s[:8], s[8:16], s[16:], cfg['prior'])
    return .5 * (risk['pn'] + risk[cfg['pnu_mode']])


@torch.inference_mode()
def validate_mlm(model, tokenizer, inputs, valid, cfg, device):
    model.eval()
    collator = masker(tokenizer, SEED, validation=True)
    special = torch.tensor(tokenizer.all_special_ids)
    ce = torch.zeros((), device=device, dtype=torch.float64)
    hits = torch.zeros((), device=device, dtype=torch.long)
    total = 0
    for _, batch in batches(tokenizer, inputs, valid, BATCH, torch.device('cpu')):
        _, count = masked(batch, collator, special)
        total += count
        batch = batch.to(device)
        targets = batch.pop('labels')
        active = targets.ne(-100)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg['bf16']):
            states = model.roberta(**batch).last_hidden_state
            scores = model.lm_head(states[active]).float()
        ce += F.cross_entropy(scores, targets[active], reduction='sum')
        hits += scores.argmax(1).eq(targets[active]).sum()
    return dict(valid_targets=total, valid_ce=ce.item()/total, valid_recovery=hits.item()/total)


def exposure(pnu, epoch, sizes):
    stats = {}
    for key, part in [('positive', slice(0, 8)), ('negative', slice(8, 16)), ('unlabeled', slice(16, 32))]:
        ids = pnu[epoch, :, part]
        seen = np.unique(pnu[:epoch+1, :, part]).size
        stats[key] = dict(draws=ids.size, distinct=np.unique(ids).size, cumulative_distinct=seen,
                          coverage=seen / sizes[key])
    return stats


def train_epoch(models, phase, epoch, tokenizer, inputs, orders, cfg, optimizer, scheduler, device):
    mlm, pnu = orders
    collator = masker(tokenizer, SEED + epoch)
    special = torch.tensor(tokenizer.all_special_ids)
    steps = pnu.shape[1]
    losses = torch.zeros(2, device=device, dtype=torch.float64)
    eligible = targets = mlm_draws = 0

    def pad(ids):
        return tokenizer.pad({'input_ids': [inputs[i] for i in ids]}, padding=True,
                             pad_to_multiple_of=8, return_tensors='pt')

    models.train()
    for j in range(steps):
        optimizer.zero_grad(set_to_none=True)
        # Free the first computation graph before the second forward. Clip and step only once.
        if phase != 'pnu':
            ids = mlm[epoch, j*BATCH:(j+1)*BATCH]
            x = pad(ids)
            n, count = masked(x, collator, special)
            mlm_draws += len(ids)
            eligible += n
            targets += count
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg['bf16']):
                loss = mlm_loss(models['mlm'], x.to(device))
            loss.backward()
            losses[0] += loss.detach() * count
        if phase != 'mlm':
            loss = pnu_loss(models['pnu'], pad(pnu[epoch, j]).to(device), cfg)
            loss.backward()
            losses[1] += loss.detach()
        torch.nn.utils.clip_grad_norm_(models.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if (j+1) % 250 == 0 or j+1 == steps:
            print(phase, epoch+1, j+1, '/', steps, 'MLM/PNU',
                  losses[0].item()/max(targets, 1), losses[1].item()/(j+1), flush=True)
    stats = dict(updates=steps)
    if phase != 'pnu':
        if mlm_draws != mlm.shape[1]:
            raise ValueError('Incomplete MLM pass')
        stats.update(mlm_draws=mlm_draws, mlm_distinct=np.unique(mlm[epoch]).size, mlm_coverage=1.,
                     eligible=eligible, targets=targets, train_ce=losses[0].item()/targets)
    if phase != 'mlm':
        stats.update(train_pnu=losses[1].item()/steps, exposure=exposure(pnu, epoch, cfg['sizes']))
    return stats


def train_phase(models, phase, folder, rows, splits, tokenizer, inputs, orders, cfg, device):
    folder.mkdir(exist_ok=True)
    trace = folder / f'{phase}_epochs.json'
    resume = folder / f'{phase}_resume.pt'
    # One optimizer for both heads in joint training. Module.parameters deduplicates tied parameters.
    optimizer = torch.optim.AdamW(models.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    schedule = get_linear_schedule_with_warmup(optimizer, cfg['warmup_steps'], cfg['steps'])
    history = []
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        models.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        history = state['history']
        torch.cuda.set_rng_state(state['rng'], device)
        del state
    else:
        torch.cuda.manual_seed(SEED)
    valid = splits['valid']
    for epoch in range(len(history), EPOCHS):
        torch.cuda.synchronize(device)
        begin = perf_counter()
        stats = train_epoch(models, phase, epoch, tokenizer, inputs, orders, cfg, optimizer, schedule, device)
        torch.cuda.synchronize(device)
        stats.update(epoch=epoch+1, train_seconds=perf_counter()-begin)
        begin = perf_counter()
        stats.update(validate_mlm(models['mlm'], tokenizer, inputs, valid, cfg, device))
        if phase != 'mlm':
            if epoch+1 == EPOCHS:
                result = score(models['pnu'], tokenizer, inputs, rows, splits, cfg, device, folder, 'final')
                stats.update(valid=result['valid'], threshold=result['threshold'])
            else:
                prob = predict(models['pnu'], tokenizer, inputs, valid, cfg['eval_batch_size'], device, cfg['bf16'])
                labels = [rows[i].label for i in valid]
                t = validation_threshold(labels, prob)
                stats.update(valid=evaluate(labels, prob, t), threshold=t)
                write_csv(folder/f'valid_{epoch+1}.csv', ('source_row', 'label', 'probability'),
                          ((rows[i].source_row, rows[i].label, p) for i, p in zip(valid, prob, strict=True)))
        stats['evaluation_seconds'] = perf_counter()-begin
        history.append(stats)
        print(json.dumps(stats, allow_nan=False), flush=True)
        tmp = resume.with_suffix('.tmp')
        torch.save(dict(model=models.state_dict(), optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                        history=json.loads(json.dumps(history)), rng=torch.cuda.get_rng_state(device)), tmp)
        tmp.replace(resume)
        write_json(trace, history)
    if schedule.last_epoch != cfg['steps']:
        raise ValueError('Update count mismatch')
    for key in ('mlm', 'pnu') if phase == 'joint' else (phase,):
        save(models[key], folder/key)
    write_json(trace, history)


def run(dataset):
    device = torch.device('cuda:0')
    suffix, rows, splits, labeled, pool, cfg = matched_data(dataset, 5, device)
    train = splits['train']
    if set(train) & set(splits['valid'] + splits['test']) or cfg['pnu_mode'] != 'nnnu':
        raise ValueError('Mismatched split or branch')
    if any(cfg[k] != MLM[k] for k in ('learning_rate', 'weight_decay', 'bf16', 'batch_size')):
        raise ValueError('Expected shared MLM and PNU hyperparameters')
    orders = schedules(train, labeled, pool)
    steps = orders[1].shape[1] * EPOCHS
    cfg.update(steps=steps, warmup_steps=round(.1*steps), epochs=EPOCHS, mlm_probability=MLM['mlm_probability'],
               sizes=dict(positive=sum(labeled.values()), negative=len(labeled)-sum(labeled.values()), unlabeled=len(pool)),
               mlm_source='all_train', mlm_last_batch=len(train)%BATCH or BATCH, mask_seed='42 + zero-based epoch',
               validation_mask='fixed 15% mask-only, seed 42', selection='last epoch, max validation MCC threshold',
               gpu=torch.cuda.get_device_name(device))
    out = ROOT / suffix
    out.mkdir(parents=True, exist_ok=True)
    protocol(out, cfg)
    print(dataset, len(train), 'functions,', steps, 'batches per branch', flush=True)
    tokenizer, inputs = tokenize(rows, cfg['model'], cfg['max_length'])
    for arm, phases in [('staged', ('mlm', 'pnu')), ('joint', ('joint',))]:
        folder = out/arm
        models = initialize(cfg['model'], device)
        for phase in phases:
            train_phase(models, phase, folder, rows, splits, tokenizer, inputs, orders, cfg, device)
        del models
    joint = json.loads((out/'joint/joint_epochs.json').read_text())
    for phase, keys in [('mlm', ('mlm_draws', 'mlm_distinct', 'eligible', 'targets')),
                        ('pnu', ('exposure',))]:
        staged = json.loads((out/'staged'/f'{phase}_epochs.json').read_text())
        for a, b in zip(staged, joint, strict=True):
            if any(a[k] != b[k] for k in (*keys, 'valid_targets', 'updates')):
                raise ValueError(f'Unequal {phase} exposure')
    print(dataset, 'verified', flush=True)


def run_original_pnu_budget(dataset):
    device = torch.device('cuda:0')
    suffix, rows, splits, labeled, pool, cfg = matched_data(dataset, 5, device)
    root = ROOT / suffix
    start = root / 'staged' / 'mlm'
    history = json.loads((start.parent / 'mlm_epochs.json').read_text())
    if (len(history) != EPOCHS or not (start / 'model.safetensors').is_file()
            or any(epoch['mlm_draws'] != len(splits['train'])
                   or epoch['mlm_distinct'] != len(splits['train']) for epoch in history)):
        raise ValueError(f'Expected a completed five-epoch all-train MLM checkpoint in {start}')
    baseline = PNU_BASELINES / suffix
    out = start.parent / 'pnu_original_steps'
    out.mkdir(exist_ok=True)
    protocol(out, dict(classification=cfg, start=str(start), mlm_epochs=EPOCHS,
                       pnu_reference=str(baseline)))
    check_heads(cfg['model'], start)
    tokenizer, inputs = matched_inputs(rows, splits, labeled, pool, cfg)
    classify(out, start, 'pnu', cfg['pnu_mode'], baseline, tokenizer, inputs,
             rows, splits, labeled, pool, cfg, device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=DATASETS)
    parser.add_argument('--original-pnu-budget', action='store_true',
                        help='Reuse the completed staged MLM and restore the original 5% PNU budget.')
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.80, 0)
    for dataset in args.datasets:
        (run_original_pnu_budget if args.original_pnu_budget else run)(dataset)
