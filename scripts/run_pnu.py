import argparse
import json
from collections import Counter
from math import ceil
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
import transformers

from scripts.run_baseline_benchmarks import DATASETS, load_initial, load_model, protocol, record_round, save
from scripts.run_factorial import dataset_rows
from scripts.run_icvul import CODEBERT, read_csv, write_csv, write_json
from scripts.run_motivation import score
from src.model import predict, tokenize, train
from src.pnu import train_risk
from src.selection import confidence_selection


ROOT = Path('results/pnu_runs')
SEED = 42
MODES = ('pn', 'nnpu', 'nnnu')
FOLLOWUP = ('pn_continue', 'pnu_continue', 'pn_ssl', 'pnu_ssl')
ROUNDS = 3
CONFIDENCE = .70
PANEL = 2048
BATCH = 32


def original_data(dataset):
    rows, splits = dataset_rows(dataset)
    archive = (Path('results/event_runs/diversevul/splits.csv') if dataset == 'diversevul'
               else Path(f'results/factorial_{dataset}/splits.csv'))
    expected = [(rows[i].source_row, part) for part, ids in splits.items() for i in ids]
    recorded = [(int(r['source_row']), r['split']) for r in read_csv(archive)]
    if recorded != expected or len({source for source, _ in expected}) != len(expected):
        raise ValueError(f'Dataset split does not match {archive}')
    full, _ = load_initial(dataset, SEED, rows, splits['train'], 10)
    half = {}
    for y in (0, 1):
        ids = sorted(i for i, label in full.items() if label == y)
        half.update(dict.fromkeys(Random(SEED + y).sample(ids, round(len(ids) / 2)), y))
    return rows, splits, {5: half, 10: full}


def risk_checkpoint(checkpoint, start, tokenizer, inputs, labeled, pool, mode, config, device, *, pseudo_labels=None,
                    ranking=None):
    trace = checkpoint.with_name(checkpoint.name + '_risks.csv')
    usage = checkpoint.with_name(checkpoint.name + '_usage.json')
    if checkpoint.is_dir() and trace.is_file() and usage.is_file():
        return None
    model, header, risks, report = train_risk(start, tokenizer, inputs, labeled, pool, mode, config, device,
                                            checkpoint.name, pseudo_labels=pseudo_labels, ranking=ranking)
    write_csv(trace, ('update', *header), ((i, *values) for i, values in enumerate(risks, 1)))
    write_json(usage, report)
    save(model, checkpoint)
    return model


def bce_checkpoint(checkpoint, start, tokenizer, inputs, labeled, config, device, pseudo=None, *, pseudo_order=None):
    usage = checkpoint.with_name(checkpoint.name + '_usage.json')
    if checkpoint.is_dir() and usage.is_file():
        return
    begin = perf_counter()
    model = train(start, tokenizer, inputs, labeled, {**config, 'length_buckets': True}, device, checkpoint.name,
                  pseudo_labels=pseudo, pseudo_order=pseudo_order)
    write_json(usage, {'updates': config['steps'], 'total_sample_draws': config['steps'] * config['batch_size'],
                      'labeled_set': len(labeled), 'pseudo_set': len(pseudo or ()),
                      'pseudo_classes': dict(Counter((pseudo or {}).values())), 'optimization_seconds': perf_counter() - begin})
    save(model, checkpoint)


def score_checkpoint(model, checkpoint, name, tokenizer, inputs, rows, splits, config, device, out):
    if (out / f'{name}.json').is_file() and (out / f'{name}_predictions.csv').is_file():
        return json.loads((out / f'{name}.json').read_text())
    if model is None:
        model = load_model(checkpoint, device)
    return score(model, tokenizer, inputs, rows, splits, config, device, out, name)


def score_pool(checkpoint, path, tokenizer, inputs, ids, source, config, device, model=None):
    if path.is_file():
        return
    if model is None:
        model = load_model(checkpoint, device)
    probabilities = predict(model, tokenizer, inputs, ids, config['eval_batch_size'], device, config['bf16'])
    temporary = path.with_suffix('.tmp')
    write_csv(temporary, ('source_row', 'probability'), ((source[i], p) for i, p in zip(ids, probabilities, strict=True)))
    temporary.replace(path)


def standard_rounds(out, parents, panel, source, tokenizer, inputs, labeled, config, device):
    cap = len(panel) // 4
    for round_no in range(1, ROUNDS + 1):
        stages = {arm: out / f'{arm}_round{round_no:02d}' for arm in parents}
        files = {arm: path.with_suffix('.csv') for arm, path in stages.items()}
        if not all(path.is_file() for path in files.values()):
            scored = {}
            for arm, parent in parents.items():
                model = load_model(parent, device)
                p = predict(model, tokenizer, inputs, panel, config['eval_batch_size'], device, config['bf16'])
                del model
                scored[arm] = p, *confidence_selection(p, CONFIDENCE, cap)
            count = min(len(item[-1]) for item in scored.values())
            for arm, (p, prediction, confidence, chosen) in scored.items():
                record_round(out, arm, round_no, source, panel, prediction, p, chosen[:count], confidence)
        selected = {}
        for arm, path in files.items():
            records = read_csv(path)
            if [int(row['source_row']) for row in records] != [source[i] for i in panel]:
                raise ValueError(f'Different standard SSL panel in {path}')
            selected[arm] = {i: int(row['prediction']) for i, row in zip(panel, records, strict=True)
                             if int(row['times_selected'])}
        if len({len(items) for items in selected.values()}) != 1:
            raise ValueError('PN and PNU SSL require equal pseudo-label budgets')
        print('standard SSL round', round_no, {arm: dict(Counter(items.values())) for arm, items in selected.items()}, flush=True)
        for arm, parent in parents.items():
            bce_checkpoint(stages[arm], parent, tokenizer, inputs, labeled, {**config, 'seed': SEED + round_no}, device,
                           selected[arm])
        parents = stages
    for arm, path in parents.items():
        score_pool(path, out / f'{arm}_post_final.csv', tokenizer, inputs, panel, source, config, device)
    return parents


def run_percent(dataset, percent, initial, steps, root, rows, splits, tokenizer, inputs, device):
    out = root / f'label{percent}'
    out.mkdir(exist_ok=True)
    source = [row.source_row for row in rows]
    pool = sorted(set(splits['train']) - initial.keys())
    prior = sum(initial.values()) / len(initial)
    config = {'dataset': dataset, 'percent': percent, 'seed': SEED, 'prior': prior,
              'visible_labels': dict(Counter(initial.values())), 'unlabeled_pool': len(pool),
              'model': str(CODEBERT), 'max_length': 512, 'bf16': device.type == 'cuda' and torch.cuda.is_bf16_supported(),
              'torch': str(torch.__version__), 'transformers': transformers.__version__, 'binary_bce': True,
              'batch_size': BATCH, 'eval_batch_size': 128, 'learning_rate': 2e-5, 'weight_decay': .01,
              'steps': steps, 'warmup_steps': round(steps * .1), 'followup_steps': 256, 'rounds': ROUNDS,
              'panel_size': min(PANEL, len(pool)), 'ssl_confidence': CONFIDENCE, 'pnu_weight': .5}
    protocol(out, json.loads(json.dumps(config)))
    write_csv(out / 'labeled.csv', ('source_row', 'label'), ((source[i], y) for i, y in initial.items()))
    results = {}
    for mode in MODES:
        name = f'teacher_{mode}'
        checkpoint = out / name
        model = risk_checkpoint(checkpoint, CODEBERT, tokenizer, inputs, initial, pool, mode, config, device)
        results[mode] = score_checkpoint(model, checkpoint, name, tokenizer, inputs, rows, splits, config, device, out)
        score_pool(checkpoint, out / f'{name}_pool.csv', tokenizer, inputs, pool, source, config, device, model)
        del model
    best = max(MODES[1:], key=lambda name: (results[name]['valid']['mcc'], results[name]['valid']['pr_auc']))
    print(dataset, percent, 'validation selected', best, flush=True)
    write_json(out / 'selected_pnu.json', {'mode': best, 'criterion': ['valid_mcc', 'valid_pr_auc'],
                                          'validation': {m: metrics['valid'] for m, metrics in results.items()}})
    panel = sorted(np.random.default_rng(SEED + 1).choice(pool, min(PANEL, len(pool)), replace=False).tolist())
    parents = {'pn_continue': out / 'teacher_pn', 'pnu_continue': out / f'teacher_{best}',
               'pn_ssl': out / 'teacher_pn', 'pnu_ssl': out / f'teacher_{best}'}
    followup = {**config, 'steps': config['followup_steps'], 'warmup_steps': round(.1 * config['followup_steps'])}
    final = standard_rounds(out, {k: parents[k] for k in ('pn_ssl', 'pnu_ssl')}, panel, source, tokenizer, inputs, initial,
                            followup, device)
    for arm in ('pn_continue', 'pnu_continue'):
        parent = parents[arm]
        for round_no in range(1, ROUNDS + 1):
            stage = out / f'{arm}_round{round_no:02d}'
            step_config = {**followup, 'seed': SEED + round_no}
            if arm == 'pn_continue':
                bce_checkpoint(stage, parent, tokenizer, inputs, initial, step_config, device)
            else:
                model = risk_checkpoint(stage, parent, tokenizer, inputs, initial, pool, best, step_config, device)
                del model
            parent = stage
        final[arm] = parent
    for arm in FOLLOWUP:
        score_checkpoint(None, final[arm], arm, tokenizer, inputs, rows, splits, config, device, out)


def run(dataset, device):
    rows, splits, labels = original_data(dataset)
    root = ROOT / dataset / f'seed{SEED}'
    root.mkdir(parents=True, exist_ok=True)
    print(dataset, 'tokenizing', len(rows), 'functions', flush=True)
    tokenizer, inputs = tokenize(rows, CODEBERT, 512)
    steps = max(359, ceil(3 * len(labels[10]) / BATCH))
    for percent, initial in labels.items():
        print(dataset, percent, dict(Counter(initial.values())), 'teacher updates', steps, flush=True)
        run_percent(dataset, percent, initial, steps, root, rows, splits, tokenizer, inputs, device)
    # Keep reference labels outside the risk, selection and follow-up stages.
    write_csv(root / 'reference_labels.csv', ('source_row', 'split', 'label'),
              ((rows[i].source_row, part, rows[i].label) for part, ids in splits.items() for i in ids))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PN, PN+nnPU and PN+nnNU CodeBERT cold-start experiment')
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    run(args.dataset, torch.device(args.device))
