"""Supervised and confidence-based Standard SSL. PILOT and SSVD have separate official runners."""
import argparse
from fcntl import LOCK_EX, LOCK_NB, flock
from math import ceil
from time import perf_counter

import numpy as np
import torch
import transformers
from torch.nn import functional as F
from torch.utils.data import DataLoader, RandomSampler

from scripts.formal_data import ARCHIVE, CODEBERT, DATASETS, RATES, SEEDS, read_data
from src.evaluation import evaluate_valid_test
from src.io_utils import protocol, read_json, write_csv, write_json
from src.model import initialize, pad, predict, schedule, tokenize, update


def confidence_selection(p, threshold, cap):
    confidence = np.maximum(p, 1-p)
    eligible = np.flatnonzero(confidence >= threshold)
    selected = eligible[np.argsort(-confidence[eligible], kind='stable')[:cap]]
    return p >= .5, confidence, selected


def fit(start, path, labels, cfg, tokenizer, inputs, device, pseudo=None):
    if (path/'model.safetensors').exists():
        return initialize(path, cfg['seed'], device)
    seed, n, batch = cfg['seed'], cfg['steps'], cfg['batch_size']
    model = initialize(start, seed, device).train()
    ids = sorted(labels)
    if pseudo:
        if labels.keys() & pseudo.keys():
            raise ValueError('A pseudo-label overlaps a real label')
        ids.extend(sorted(pseudo))
        labels = labels | pseudo
    rng = torch.Generator().manual_seed(seed)
    sampler = RandomSampler(ids, num_samples=n*batch, generator=rng)
    if cfg['length_buckets']:
        order = list(sampler)
        groups = []
        for i in range(0, len(order), 32*batch):
            block = sorted(order[i:i+32*batch], key=lambda j: len(inputs[ids[j]]))
            groups.extend(block[j:j+batch] for j in range(0, len(block), batch))
        permutation = torch.randperm(len(groups), generator=rng).tolist()
        loader = DataLoader(ids, batch_sampler=[groups[i] for i in permutation], generator=rng)
    else:
        loader = DataLoader(ids, batch_size=batch, sampler=sampler, generator=rng)
    optimizer, scheduler = schedule(model, cfg)
    for step, indices in enumerate(loader, 1):
        idx = indices.tolist()
        tokens = pad(tokenizer, inputs, idx, device)
        y = torch.tensor([labels[i] for i in idx], device=device, dtype=torch.float32)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg['bf16']):
            logits = model(**tokens).logits.float()
        loss = F.binary_cross_entropy_with_logits(logits[:, 1]-logits[:, 0], y)
        update(model, loss, optimizer, scheduler)
        if step % 100 == 0 or step == n:
            print(path, step, n, loss.item(), flush=True)
    tmp = path.with_name('.'+path.name)
    model.save_pretrained(tmp)
    tmp.replace(path)
    return model


def score(model, out, name, rows, parts, args, cfg, device):
    ids = parts['valid']+parts['test']
    scores = predict(model, *args, ids, cfg['eval_batch_size'], device, cfg['bf16'])
    write_csv(out/f'{name}_predictions.csv', ('split', 'source_row', 'label', 'probability'),
              ((split, rows[i].source_row, rows[i].label, p)
               for split, values in [('valid', scores[:len(parts['valid'])]), ('test', scores[len(parts['valid']):])]
               for i, p in zip(parts[split], values, strict=True)))
    write_json(out/f'{name}.json', evaluate_valid_test(rows, parts['valid'], parts['test'], scores))


def run(dataset, seed, rate, device):
    torch.cuda.set_device(device)
    root = ARCHIVE/dataset/f'seed{seed}'
    out = root if rate == 100 else root/f'label{rate}'
    names = ('full',) if rate == 100 else ('supervised', 'standard')
    if all((out/f'{name}.json').exists() for name in names):
        return
    rows, parts, budgets = read_data(dataset, seed)
    large = dataset == 'diversevul'
    batch = 32 if large else 16
    cfg = dict(dataset=dataset, seed=seed, batch_size=batch, eval_batch_size=128 if large else 64,
               learning_rate=2e-5, weight_decay=.01, bf16=True, model=str(CODEBERT), max_length=512,
               binary_bce=True, length_buckets=True, torch=str(torch.__version__), transformers=transformers.__version__)
    out.mkdir(parents=True, exist_ok=True)
    inputs = tokenize(rows, CODEBERT)
    if rate == 100:
        steps = ceil(len(parts['train'])/batch)
        cfg.update(steps=steps, warmup_steps=round(steps*.1))
        write_json(out/'full_config.json', cfg)
        labels = {i: rows[i].label for i in parts['train']}
        model = fit(CODEBERT, out/'full', labels, cfg, *inputs, device)
        score(model, out, 'full', rows, parts, inputs, cfg, device)
        return
    labels = budgets[rate]
    pool = sorted(set(parts['train'])-labels.keys())
    steps = max(2443 if large else 359, ceil(len(labels)/batch))
    cfg.update(percent=rate, steps=256, warmup_steps=26, teacher_steps=steps, rounds=3, confidence=.7,
               panel_size=2048, visible_pn={'0': len(labels)-sum(labels.values()), '1': sum(labels.values())})
    protocol(out, cfg)
    write_csv(out/'labeled.csv', ('source_row','label'), ((rows[i].source_row, y) for i, y in labels.items()))
    teacher = out/'teacher'
    if not (out/'teacher_usage.json').exists():
        torch.cuda.reset_peak_memory_stats(device)
        begin = perf_counter()
        teacher_cfg = dict(cfg, steps=steps, warmup_steps=round(steps*.1), length_buckets=rate != 10)
        model = fit(CODEBERT, teacher, labels, teacher_cfg, *inputs, device)
        score(model, out, 'teacher', rows, parts, inputs, cfg, device)
        del model
        write_json(out/'teacher_usage.json', dict(seconds=perf_counter()-begin,
                   peak_mib=torch.cuda.max_memory_allocated(device)/2**20))
    shared = read_json(out/'teacher_usage.json')
    for name in names:
        if (out/f'{name}.json').exists():
            continue
        begin = perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        start = teacher
        for r in range(1, 4):
            path = out/(name if name == 'supervised' and r == 3 else f'{name}_round{r:02d}')
            data = None
            if name == 'standard' and not path.exists():
                panel = sorted(np.random.default_rng(seed+r).choice(pool, 2048, replace=False).tolist())
                model = initialize(start, seed+r, device)
                p = predict(model, *inputs, panel, cfg['eval_batch_size'], device, True)
                del model
                pred, conf, chosen = confidence_selection(p, cfg['confidence'], 512)
                data = {panel[j]: int(pred[j]) for j in chosen}
                write_csv(path.with_suffix('.csv'), ('source_row','prediction','probability','times_selected','selection_score'),
                          ((rows[i].source_row, int(pred[j]), p[j], int(i in data), conf[j]) for j, i in enumerate(panel)))
            model = fit(start, path, labels, dict(cfg, seed=seed+r), *inputs, device, data)
            start = path
            if r < 3:
                del model
        if name == 'standard':
            write_json(out/'standard_checkpoint.json', dict(path=str(start)))
        score(model, out, name, rows, parts, inputs, cfg, device)
        del model
        write_json(out/f'{name}_usage.json', dict(seconds=shared['seconds']+perf_counter()-begin,
                   peak_mib=max(shared['peak_mib'], torch.cuda.max_memory_allocated(device)/2**20)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--percent', type=int, choices=(*RATES, 100), required=True)
    args = parser.parse_args()
    folder = ARCHIVE/args.dataset/f'seed{args.seed}'
    if args.percent != 100:
        folder /= f'label{args.percent}'
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'run.lock').open('a') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        run(args.dataset, args.seed, args.percent, torch.device('cuda:0'))
