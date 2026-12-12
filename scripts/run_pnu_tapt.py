"""Task-adaptive masked language modeling before matched PN and PNU training."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers
from torch.nn import functional as F
from transformers import AutoModelForMaskedLM, AutoModelForSequenceClassification, DataCollatorForLanguageModeling

from scripts.run_baseline_benchmarks import protocol, save
from scripts.run_icvul import write_csv, write_json
from scripts.run_pnu import BATCH, DATASETS, SEED, risk_checkpoint, score_checkpoint
from scripts.run_pnu_rank import OUTPUT as BASELINES, matched_data, matched_inputs
from src.model import optimize, tokenize
from src.pnu import sample_schedule


OUTPUT = Path('results/pnu_tapt')
MLM = dict(steps=1000, batch_size=BATCH, warmup_steps=100, learning_rate=2e-5,
           weight_decay=.01, mlm_probability=.15, bf16=True)


def mlm_loss(model, batch):
    targets = batch.pop('labels')
    active = targets != -100
    # The RoBERTa MLM head is position-wise. Skip the vocabulary projection at ignored positions.
    states = model.roberta(**batch).last_hidden_state
    return F.cross_entropy(model.lm_head(states[active]).float(), targets[active])


def pretrain(out, rows, pool, config, device, *, order=None):
    if order is None:
        order = sample_schedule(pool, MLM['batch_size'], MLM['steps'], SEED)
    unique = np.unique(order)
    tokenizer, tokens = tokenize([rows[i] for i in unique], config['model'], config['max_length'])
    inputs = dict(zip(unique, tokens, strict=True))
    collate = DataCollatorForLanguageModeling(tokenizer, mlm_probability=MLM['mlm_probability'],
                                             pad_to_multiple_of=8)
    special = torch.tensor(tokenizer.all_special_ids)
    torch.manual_seed(SEED)
    model, info = AutoModelForMaskedLM.from_pretrained(config['model'], local_files_only=True, output_loading_info=True)
    if (any(not k.startswith('lm_head.') for k in info['missing_keys'])
            or not all(p.requires_grad for p in model.roberta.parameters())):
        raise ValueError('TAPT requires the full trainable CodeBERT encoder')
    model.to(device)
    counts, losses = [], []

    def batches():
        for ids in order:
            batch = tokenizer.pad({'input_ids': [inputs[i] for i in ids]}, padding=True,
                                  pad_to_multiple_of=8, return_tensors='pt')
            excluded = torch.isin(batch.input_ids, special)
            batch['input_ids'], batch['labels'] = collate.torch_mask_tokens(batch.input_ids, excluded)
            n = int((batch['labels'] != -100).sum())
            counts.append((int(batch.attention_mask.sum()), batch.input_ids.numel(), int((~excluded).sum()), n))
            yield batch.to(device)

    def objective(model, batch):
        loss = mlm_loss(model, batch)
        losses.append(loss.detach())
        return loss

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    start = perf_counter()
    optimize(model, batches(), objective, MLM, device, 'mlm')
    trace = torch.stack(losses).cpu().numpy()
    seconds = perf_counter() - start
    if len(trace) != MLM['steps'] or not np.isfinite(trace).all():
        raise ValueError('Incomplete or invalid MLM trace')
    keys = ('unpadded', 'padded', 'eligible', 'targets')
    totals = dict(zip(keys, np.sum(counts, axis=0).tolist(), strict=True))
    report = dict(updates=len(trace), draws=order.size, pool=len(pool), unique_functions=len(unique),
                  coverage=len(unique) / len(pool), tokens=totals, mask_rate=totals['targets'] / totals['eligible'],
                  token_mean_loss=float(np.average(trace, weights=np.asarray(counts)[:, -1])),
                  first_100_mean=float(trace[:100].mean()), last_100_mean=float(trace[-100:].mean()),
                  optimization_seconds=seconds, peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                  gpu=torch.cuda.get_device_name(device))
    write_csv(out / 'mlm_loss.csv', ('update', 'loss', *keys),
              ((i, loss, *count) for i, (loss, count) in enumerate(zip(trace, counts, strict=True), 1)))
    write_json(out / 'mlm_usage.json', report)
    save(model, out / 'mlm')


def check_heads(base, adapted):
    heads = []
    for path in (base, adapted):
        torch.manual_seed(SEED)
        model, info = AutoModelForSequenceClassification.from_pretrained(
            path, num_labels=2, local_files_only=True, output_loading_info=True)
        if set(info['missing_keys']) != {'classifier.' + key for key in model.classifier.state_dict()}:
            raise ValueError(f'Expected only a new binary head for {path}')
        heads.append(model.classifier.state_dict())
    if any(not torch.equal(value, heads[1][key]) for key, value in heads[0].items()):
        raise ValueError('Initial classification heads differ')


def continue_pnu(out, archive, rows, splits, initial, pool, cfg, device):
    # Match major matrix multiplications, including the projection on MLM targets.
    usage = json.loads((out / 'mlm_usage.json').read_text())
    base = json.loads((Path(cfg['model']) / 'config.json').read_text())
    h, length = base['hidden_size'], cfg['max_length']
    encoder = base['num_hidden_layers'] * (4*h*h + 2*h*base['intermediate_size'] + 2*length*h)
    mlm_macs = usage['tokens']['padded'] * encoder + usage['tokens']['targets'] * (h*h + h*base['vocab_size'])
    step_macs = BATCH * (length * encoder + h*h + 2*h)
    steps = round(mlm_macs / step_macs)
    extra = dict(cfg, seed=SEED + 1, steps=steps, warmup_steps=round(.1 * steps))
    folder = out / 'continued'
    folder.mkdir(exist_ok=True)
    protocol(folder, dict(start=str(archive / 'pnu'), classification=extra, estimated_mlm_macs=mlm_macs,
                          estimated_step_macs=step_macs))
    tokenizer, inputs = matched_inputs(rows, splits, initial, pool, extra)
    checkpoint = folder / 'pnu'
    model = risk_checkpoint(checkpoint, archive / 'pnu', tokenizer, inputs, initial, pool, cfg['pnu_mode'],
                            extra, device, ranking='none')
    score_checkpoint(model, checkpoint, 'pnu', tokenizer, inputs, rows, splits, extra, device, folder)


def run(dataset, device, stage):
    suffix, rows, splits, initial, pool, cfg = matched_data(dataset, 5, device)
    archive, out = BASELINES / suffix, OUTPUT / suffix
    old = json.loads((archive / 'config.json').read_text())
    if (any(old[k] != v for k, v in cfg.items()) or old['objectives']['pn'] != ['pn', 'none']
            or old['objectives']['pnu'] != ['pnu', 'none'] or cfg['torch'] != torch.__version__
            or cfg['transformers'] != transformers.__version__):
        raise ValueError(f'Incompatible classification baseline in {archive}')
    if set(pool).intersection(initial) or set(pool).intersection(splits['valid'] + splits['test']):
        raise ValueError('MLM data overlaps labeled or evaluation rows')
    if stage == 'continued':
        return continue_pnu(out, archive, rows, splits, initial, pool, cfg, device)
    mlm_pool = pool
    if stage == 'labeled':
        out = out / 'labeled'
        mlm_pool = sorted(initial)
    out.mkdir(parents=True, exist_ok=True)
    protocol(out, dict(classification=cfg, baselines=str(archive), mlm=MLM, mlm_source=stage + '_train'))
    print(dataset, 'MLM pool', len(mlm_pool), flush=True)
    if not (out / 'mlm').is_dir():
        pretrain(out, rows, mlm_pool, cfg, device)
    check_heads(cfg['model'], out / 'mlm')
    tokenizer, inputs = matched_inputs(rows, splits, initial, pool, cfg)
    for arm, mode in [('pn', 'pn'), ('pnu', cfg['pnu_mode'])]:
        name = 'tapt_' + arm
        classify(out, out / 'mlm', name, mode, archive, tokenizer, inputs, rows, splits, initial, pool, cfg, device)


def classify(out, start, name, mode, archive, tokenizer, inputs, rows, splits, initial, pool, cfg, device):
    checkpoint = out / name
    model = risk_checkpoint(checkpoint, start, tokenizer, inputs, initial, pool, mode, cfg,
                            device, ranking='none')
    arm = 'pn' if mode == 'pn' else 'pnu'
    before = json.loads((archive / f'{arm}_usage.json').read_text())
    after = json.loads((out / f'{name}_usage.json').read_text())
    if any(before[k] != after[k] for k in ('updates', 'prior', 'sample_draws', 'unique_samples', 'tokens')):
        raise ValueError(f'Classification exposure mismatch for {name}')
    score_checkpoint(model, checkpoint, name, tokenizer, inputs, rows, splits, cfg, device, out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', choices=DATASETS, nargs='+')
    parser.add_argument('--stage', choices=('unlabeled', 'labeled', 'continued'), default='unlabeled')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    for dataset in args.datasets:
        run(dataset, torch.device(args.device), args.stage)
