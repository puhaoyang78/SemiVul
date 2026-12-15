"""Pretrain CodeBERT with MLM and Joern-derived line targets, then run original-budget PNU."""
import argparse
import json
import re
from bisect import bisect_right
from math import ceil
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from scripts.prepare_lpdp import BATCH as GRAPH_BATCH, ROOT
from scripts.run_baseline_benchmarks import load_model, protocol, save
from scripts.run_icvul import write_json
from scripts.run_mlm_pnu import EPOCHS, masked, masker
from scripts.run_pnu import BATCH, DATASETS, SEED, risk_checkpoint, score_checkpoint
from scripts.run_pnu_rank import OUTPUT as BASELINES, matched_data
from scripts.run_pnu_tapt import MLM
from src.lpdp import LPDPForClassification, LPDPForMLM, pool_lines, supervision_loss
from src.model import optimize, pad_inputs
from src.pnu import sample_schedule

NONSPACE = re.compile(r'\S')


def line_mapping(code, offsets):
    ends = [m.start() for m in re.finditer('\n', code)]
    indices = {}
    token_lines = []
    for start, end in offsets:
        match = NONSPACE.search(code, start, end)
        if match:
            line = 1 + bisect_right(ends, match.start())
            token_lines.append(indices.setdefault(line, len(indices)))
        else:
            token_lines.append(-1)
    return token_lines, indices


def tokenize_lines(rows, positions, cfg, graphs):
    tokenizer = AutoTokenizer.from_pretrained(cfg['model'], local_files_only=True, use_fast=True)
    inputs, targets = {}, {}
    for start in range(0, len(positions), 256):
        ids = positions[start:start+256]
        codes = [rows[i].code for i in ids]
        encoded = tokenizer(codes, max_length=cfg['max_length'], truncation=True, return_offsets_mapping=True)
        for i, code, tokens, offsets in zip(ids, codes, encoded.input_ids, encoded.offset_mapping, strict=True):
            line_ids, mapping = line_mapping(code, offsets)
            inputs[i] = dict(input_ids=tokens, line_ids=line_ids)
            graph = graphs.pop(rows[i].source_row, None)
            if graph:
                live = sorted(mapping[line] for line in graph['lines'] if line in mapping)
                edges = {(mapping[to], mapping[frm]) for kind in ('CDG', 'REACHING_DEF') for frm, to in graph[kind]
                         if frm in mapping and to in mapping}
                if len(live) >= 2:
                    targets[i] = (live, sorted(edges))
    return tokenizer, inputs, targets


def load_graphs(root, rows, train):
    graphs, seconds = {}, 0.
    for start in range(0, len(train), GRAPH_BATCH):
        shard = json.loads((root/f'{start//GRAPH_BATCH:04d}.json').read_text())
        expected = [rows[i].source_row for i in train[start:start+GRAPH_BATCH]]
        if shard['source_rows'] != expected:
            raise ValueError('Joern results do not match the original training split')
        shard_graphs = {int(i): g for i, g in shard['graphs'].items()}
        if not shard_graphs.keys() <= set(expected):
            raise ValueError('Unexpected graph identifiers')
        graphs.update(shard_graphs)
        seconds += shard['seconds']
    return graphs, seconds


def graph_batch(ids, width, targets, generator, device):
    # One CPU loop over functions. Construct the dense targets on device in bulk.
    live_rows, live_cols, edge_rows, edge_to, edge_from, chosen_rows, chosen_lines = [], [], [], [], [], [], []
    for j, i in enumerate(ids):
        if i not in targets:
            continue
        live, edges = targets[i]
        live_rows.extend([j]*len(live))
        live_cols.extend(live)
        edge_rows.extend([j]*len(edges))
        for to, frm in edges:
            edge_to.append(to)
            edge_from.append(frm)
        chosen_rows.append(j)
        chosen_lines.append(int(generator.choice(live)))
    live = torch.zeros((len(ids), width), dtype=torch.bool, device=device)
    direct = torch.zeros((len(ids), width, width), device=device)
    seeds = torch.zeros((len(ids), width), device=device)
    if chosen_rows:
        live[live_rows, live_cols] = True
        direct[edge_rows, edge_to, edge_from] = 1.
        seeds[chosen_rows, chosen_lines] = 1.
    return live, direct, seeds, len(chosen_rows)


def objective(model, packed, device):
    batch, (graph_live, direct, seeds, supervised) = packed
    labels = batch.pop('labels')
    line_ids = batch.pop('line_ids')
    states = model.roberta(**batch).last_hidden_state
    active = labels != -100
    scores = model.lm_head(states[active]).float()
    mlm = F.cross_entropy(scores, labels[active], reduction='sum') / active.sum().clamp_min(1)
    if supervised:
        lines, live = pool_lines(states, line_ids)
        logits, valid = model.lpdp(lines, live & graph_live)
        with torch.autocast(device.type, enabled=False):
            direct_loss, reach_loss = supervision_loss(logits, valid, direct, seeds)
    else:
        direct_loss = reach_loss = mlm.new_zeros(())
    return torch.stack((mlm, direct_loss, reach_loss))


def pretrain(out, cfg, mlm_cfg, tokenizer, inputs, targets, train, device):
    order = sample_schedule(train, len(train), EPOCHS, SEED)
    steps_per_epoch = ceil(len(train)/BATCH)
    torch.manual_seed(SEED)
    model, info = LPDPForMLM.from_pretrained(cfg['model'], local_files_only=True, output_loading_info=True)
    if any(not k.startswith(('lm_head.', 'lpdp.')) for k in info['missing_keys']):
        raise ValueError('Incomplete CodeBERT initialization')
    model.to(device)
    special = torch.tensor(tokenizer.all_special_ids)
    stats = []
    generator = np.random.default_rng(SEED)
    sums = torch.zeros(3, device=device)
    torch.cuda.reset_peak_memory_stats(device)
    begin = perf_counter()

    def loader():
        for epoch, indices in enumerate(order, 1):
            collator = masker(tokenizer, SEED + epoch - 1)
            sums.zero_()
            seen = masked_tokens = eligible = 0
            tick = perf_counter()
            for j in range(0, len(indices), BATCH):
                ids = indices[j:j+BATCH]
                x = pad_inputs(tokenizer, inputs, ids)
                width = max(1, int(x['line_ids'].max())+1)
                count, n = masked(x, collator, special)
                eligible += count
                masked_tokens += n
                aux = graph_batch(ids, width, targets, generator, device)
                seen += aux[-1]
                yield x.to(device), aux
            torch.cuda.synchronize(device)
            report = dict(epoch=epoch, mlm=float(sums[0])/steps_per_epoch,
                          direct=float(sums[1])/steps_per_epoch,
                          reachable=float(sums[2])/steps_per_epoch, draws=len(indices),
                          lpdp_draws=seen, eligible_tokens=eligible, masked_tokens=masked_tokens,
                          seconds=perf_counter()-tick)
            stats.append(report)
            write_json(out/'pretrain_epochs.json', stats)
            print(report, flush=True)

    def loss(net, batch):
        values = objective(net, batch, device)
        sums.add_(values.detach())
        return values.sum()

    optimize(model, loader(), loss, mlm_cfg, device, 'mlm_lpdp')
    if len(stats) != EPOCHS:
        raise ValueError('Incomplete pretraining')
    totals = dict(steps=mlm_cfg['steps'], seconds=perf_counter()-begin, peak_bytes=torch.cuda.max_memory_allocated(device),
                  mlm=mlm_cfg)
    save(model, out/'mlm_lpdp')
    write_json(out/'pretrain_usage.json', totals)


def run(dataset):
    device = torch.device('cuda:0')
    suffix, rows, splits, labeled, pool, cfg = matched_data(dataset, 5, device)
    train = sorted(splits['train'])
    root = ROOT/dataset
    out = ROOT/suffix
    out.mkdir(parents=True, exist_ok=True)
    control = BASELINES/suffix
    steps = ceil(len(train)/BATCH)*EPOCHS
    mlm_cfg = dict(MLM, epochs=EPOCHS, steps=steps, warmup_steps=round(.1 * steps))
    protocol(out, dict(classification=cfg, mlm=mlm_cfg,
                       extract=str(root/'joern'), lpdp=dict(projection=128, steps=3, reach_reduction='mean'),
                       gpu=torch.cuda.get_device_name(device)))
    run_mlm = not ((out/'mlm_lpdp/model.safetensors').is_file() and (out/'pretrain_usage.json').is_file())
    if run_mlm:
        graphs, extract_seconds = load_graphs(root/'joern', rows, train)
        count = len(graphs)
        kinds = {k: sum(bool(g[k]) for g in graphs.values()) for k in ('CDG', 'REACHING_DEF')}
        tokenizer, inputs, targets = tokenize_lines(rows, sorted(range(len(rows))), cfg, graphs)
        if not targets:
            raise ValueError('No aligned dependency targets')
        write_json(out/'joern_usage.json', dict(train=len(train), parsed=count, per_kind=kinds,
                                               aligned=len(targets),
                                               aligned_with_edges=sum(bool(e) for _, e in targets.values()),
                                               seconds=extract_seconds))
        pretrain(out, cfg, mlm_cfg, tokenizer, inputs, targets, train, device)
    else:
        indices = set(splits['valid']) | set(splits['test']) | labeled.keys()
        indices.update(sample_schedule(pool, 16, cfg['steps'], SEED+2).ravel())
        tokenizer, inputs, _ = tokenize_lines(rows, sorted(indices), cfg, {})
    torch.cuda.reset_peak_memory_stats(device)
    start = out/'mlm_lpdp'
    checkpoint = out/'pnu'
    model = risk_checkpoint(checkpoint, start, tokenizer, inputs, labeled, pool, cfg['pnu_mode'],
                            cfg, device, ranking='none', model_class=LPDPForClassification)
    usage = json.loads((out/'pnu_usage.json').read_text())
    reference = json.loads((control/'pnu_usage.json').read_text())
    if any(usage[k] != reference[k] for k in ('updates', 'prior', 'sample_draws', 'unique_samples', 'tokens')):
        raise ValueError('Unmatched PNU exposures')
    if model is not None:
        write_json(out/'pnu_memory.json', dict(peak_bytes=torch.cuda.max_memory_allocated(device)))
    elif not (out/'pnu.json').exists():
        model = load_model(checkpoint, device, LPDPForClassification)
    score_checkpoint(model, checkpoint, 'pnu', tokenizer, inputs, rows, splits, cfg, device, out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=DATASETS)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(.82, 0)
    for dataset in args.datasets:
        run(dataset)
