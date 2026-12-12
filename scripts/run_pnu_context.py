"""Matched variable recovery and MLM on identical training draws before PNU."""

import argparse
import json
from random import Random
from time import perf_counter

import numpy as np
import torch
import transformers
from torch.nn import functional as F
from transformers import AutoModel

from scripts.prepare_variable_context import OUTPUT
from scripts.run_baseline_benchmarks import protocol, save
from scripts.run_icvul import write_csv, write_json
from scripts.run_pnu import BATCH, DATASETS, SEED
from scripts.run_pnu_rank import matched_data, matched_inputs
from scripts.run_pnu_tapt import BASELINES, MLM, check_heads, classify, pretrain
from src.model import optimize, tokenize
from src.pnu import sample_schedule


def read_sites(root, group, rows, allowed):
    position = {rows[i].source_row: i for i in allowed}
    with (root / f'{group}_sites.jsonl').open() as stream:
        sites = {position[key]: choices for key, choices in map(json.loads, stream)}
    stats = json.loads((root / f'{group}_filter.json').read_text())
    if len(sites) != stats['counts']['eligible'] or len(allowed) != stats['total']:
        raise ValueError('Incomplete or incompatible variable annotations')
    return sites


def variable_batch(tokenizer, inputs, choices, device):
    sequences, masks, positions, offsets, labels, counts = [], [], [], [], [], []
    for i, (a, b, declarations, target) in choices:
        ids = inputs[i]
        if not (0 < a < b < len(ids) <= 512 and len(declarations) >= 2 and 0 <= target < len(declarations)):
            raise ValueError('Invalid variable site')
        sequences.append(ids[:a] + [tokenizer.mask_token_id] + ids[b:])
        masks.append(a)
        labels.append(target)
        counts.append(len(declarations))
    batch = tokenizer.pad({'input_ids': sequences}, padding=True, pad_to_multiple_of=8, return_tensors='pt')
    stride = batch.input_ids.shape[1]
    for j, (_, (a, _, declarations, _)) in enumerate(choices):
        for lo, hi in declarations:
            if not 0 < lo < hi <= a:
                raise ValueError('Incomplete or out-of-order declaration')
            offsets.append(len(positions))
            positions.extend(range(j*stride + lo, j*stride + hi))
    tensors = [torch.tensor(v, device=device) for v in (masks, positions, offsets, labels, counts)]
    return batch.to(device), tensors, sum(map(len, sequences))


def variable_scores(model, batch, sites):
    masks, positions, offsets, _, counts = sites
    states = model(**batch).last_hidden_state
    n, _, h = states.shape
    with torch.autocast(states.device.type, enabled=False):
        # One mean per declaration, including identifiers split into several BPE pieces.
        pooled = F.embedding_bag(positions, states.flatten(0, 1).float(), offsets, mode='mean')
        query = states[torch.arange(n, device=states.device), masks].float()
        rows = torch.repeat_interleave(counts, output_size=len(offsets))
        scores = (query[rows] * pooled).sum(1) / h**.5
        columns = torch.arange(len(rows), device=rows.device) - (counts.cumsum(0) - counts)[rows]
        logits = scores.new_full((n, len(rows)), -torch.inf)
        logits[rows, columns] = scores
    return logits


def train_context(out, rows, sites, order, cfg, device):
    ids = np.unique(order)
    tokenizer, tokens = tokenize([rows[i] for i in ids], cfg['model'], cfg['max_length'])
    inputs = dict(zip(ids, tokens, strict=True))
    torch.manual_seed(SEED)
    model = AutoModel.from_pretrained(cfg['model'], add_pooling_layer=False, local_files_only=True).to(device)
    rng = Random(SEED)
    history, usage, draws = [], [], []

    def batches():
        for indices in order:
            choices = [(i, rng.choice(sites[i])) for i in indices]
            draws.extend((rows[i].source_row, a, b, len(ds), target) for i, (a, b, ds, target) in choices)
            batch, spans, tokens = variable_batch(tokenizer, inputs, choices, device)
            usage.append((tokens, batch.input_ids.numel()))
            yield batch, spans

    def objective(model, data):
        batch, spans = data
        logits = variable_scores(model, batch, spans)
        loss = F.cross_entropy(logits, spans[3])
        history.append(torch.stack((loss.detach(), (logits.argmax(1) == spans[3]).float().mean())))
        return loss

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    start = perf_counter()
    optimize(model, batches(), objective, MLM, device, 'context')
    trace = torch.stack(history).cpu().numpy()
    seconds = perf_counter() - start
    if len(trace) != MLM['steps'] or not np.isfinite(trace).all():
        raise ValueError('Incomplete or non-finite variable training')
    counts = np.asarray([item[3] for item in draws])
    write_json(out / 'context_usage.json', dict(
        updates=len(trace), draws=len(draws), targets=len(draws), unique_functions=len(ids), pool=len(sites),
        coverage=len(ids)/len(sites), mean_candidates=float(counts.mean()), train_accuracy=float(trace[:, 1].mean()),
        random_accuracy=float((1/counts).mean()), mean_loss=float(trace[:, 0].mean()),
        tokens=dict(zip(('unpadded', 'padded'), np.sum(usage, axis=0).tolist(), strict=True)),
        optimization_seconds=seconds, peak_allocated_bytes=torch.cuda.max_memory_allocated(device)))
    write_csv(out / 'context_loss.csv', ('update', 'loss', 'accuracy', 'unpadded', 'padded'),
              ((i, *values, *u) for i, (values, u) in enumerate(zip(trace, usage, strict=True), 1)))
    write_csv(out / 'context_draws.csv', ('source_row', 'start', 'end', 'candidates', 'target'), draws)
    save(model, out / 'context')


@torch.inference_mode()
def recovery(path, sites, rows, tokenizer, inputs, cfg, device):
    model = AutoModel.from_pretrained(path, add_pooling_layer=False, local_files_only=True).to(device).eval()
    rng = Random(SEED)
    choices = [(i, rng.choice(sites[i])) for i in sorted(sites)]
    records = []
    for start in range(0, len(choices), BATCH):
        part = choices[start:start+BATCH]
        batch, spans, _ = variable_batch(tokenizer, inputs, part, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg['bf16']):
            predictions = variable_scores(model, batch, spans).argmax(1).tolist()
        records.extend((rows[i].source_row, a, b, len(ds), y, pred)
                       for (i, (a, b, ds, y)), pred in zip(part, predictions, strict=True))
    write_csv(path.with_name(path.name + '_recovery.csv'),
              ('source_row', 'start', 'end', 'candidates', 'target', 'prediction'), records)


def run(dataset, groups, device):
    suffix, rows, splits, initial, pool, cfg = matched_data(dataset, 5, device)
    if cfg['torch'] != torch.__version__ or cfg['transformers'] != transformers.__version__:
        raise ValueError('Training environment differs from the archived PNU run')
    root = OUTPUT / suffix
    valid = read_sites(root, 'valid', rows, splits['valid'])
    tokenizer, inputs = matched_inputs(rows, splits, initial, pool, cfg)
    for group in groups:
        out = root / group
        out.mkdir(exist_ok=True)
        sites = read_sites(root, group, rows, initial if group == 'l' else pool)
        order = sample_schedule(sorted(sites), BATCH, MLM['steps'], SEED)
        protocol(out, dict(classification=cfg, source=group, eligible=len(sites), pretraining=MLM,
                           context_targets_per_draw=1, score='dot / sqrt(hidden_size)'))
        print(dataset, group, len(sites), 'eligible', flush=True)
        if not (out / 'mlm').is_dir():
            pretrain(out, rows, sorted(sites), cfg, device, order=order)
        if not (out / 'context').is_dir():
            train_context(out, rows, sites, order, cfg, device)
        for task in ('mlm', 'context'):
            start = out / task
            check_heads(cfg['model'], start)
            if not (out / f'{task}_recovery.csv').exists():
                recovery(start, valid, rows, tokenizer, inputs, cfg, device)
            classify(out, start, task + '_pnu', cfg['pnu_mode'], BASELINES / suffix,
                     tokenizer, inputs, rows, splits, initial, pool, cfg, device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', choices=DATASETS, nargs='+')
    parser.add_argument('--groups', choices=('l', 'u'), nargs='+', default=('l', 'u'))
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    for dataset in args.datasets:
        run(dataset, args.groups, torch.device(args.device))
