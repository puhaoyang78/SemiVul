import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import transformers
from torch.utils.data import RandomSampler

from scripts.analyze_pnu import evaluate_saved
from scripts.diagnose_pnu import ssl_diagnostics
from scripts.run_baseline_benchmarks import load_model, protocol, record_round
from scripts.run_icvul import read_csv, write_csv, write_json
from scripts.run_pnu import (
    BATCH, CONFIDENCE, DATASETS, FOLLOWUP, PANEL, ROOT, ROUNDS, SEED,
    original_data, risk_checkpoint, score_checkpoint, score_pool,
)
from src.evaluation import CLASSIFICATION_METRICS
from src.model import predict, tokenize
from src.pnu import sample_schedule
from src.selection import confidence_selection


OUTPUT = Path('results/pnu_joint')
ARM = 'pnu_joint'
METHODS = (*FOLLOWUP, ARM)
SOURCES = ('positive', 'negative', 'unlabeled', 'pseudo')
PSEUDO_BATCH = 4
LAMBDA = .5


def saved_panel(path, panel, source):
    records = read_csv(path)
    if [int(row['source_row']) for row in records] != [source[i] for i in panel]:
        raise ValueError(f'Saved candidates differ from the fixed PNU panel in {path}')
    scores = np.asarray([float(r['probability']) for r in records])
    chosen = np.flatnonzero([int(r['times_selected']) > 0 for r in records])
    pseudo = {panel[j]: int(records[j]['prediction']) for j in chosen}
    if (not np.isfinite(scores).all() or not np.array_equal(scores >= .5, [int(r['prediction']) for r in records])
            or np.any(np.maximum(scores[chosen], 1 - scores[chosen]) < CONFIDENCE)):
        raise ValueError(f'Saved scores or pseudo-labels violate the confidence protocol in {path}')
    return scores, pseudo


def joint_rounds(out, archive, parent, source, tokenizer, inputs, initial, pool, panel, mode, config, device):
    cap = len(panel) // 4
    for r in range(1, ROUNDS + 1):
        stage = out / f'{ARM}_round{r:02d}'
        record = stage.with_suffix('.csv')
        if not record.is_file():
            if r == 1:
                p, original = saved_panel(archive / 'pnu_ssl_round01.csv', panel, source)
            else:
                teacher = load_model(parent, device)
                p = predict(teacher, tokenizer, inputs, panel, config['eval_batch_size'], device, config['bf16'])
                del teacher
            predicted, confidence, chosen = confidence_selection(p, CONFIDENCE, cap)
            if r == 1 and {panel[j]: int(predicted[j]) for j in chosen} != original:
                raise ValueError('Round one must match the archived PNU → SSL selection')
            record_round(out, ARM, r, source, panel, predicted, p, chosen, confidence)
        _, pseudo = saved_panel(record, panel, source)
        if len(pseudo) > cap:
            raise ValueError(f'Pseudo-label budget exceeded in {record}')
        print(ARM, r, 'pseudo-label counts', dict(Counter(pseudo.values())), flush=True)
        step = {**config, 'seed': SEED + r}
        model = risk_checkpoint(stage, parent, tokenizer, inputs, initial, pool, mode, step, device, pseudo_labels=pseudo)
        del model
        parent = stage
    score_pool(parent, out / f'{ARM}_post_final.csv', tokenizer, inputs, panel, source, config, device)
    return parent


def exposure_schedule(arm, initial, pool, pseudo, seed, steps):
    positive = sorted(i for i, y in initial.items() if y == 1)
    negative = sorted(i for i, y in initial.items() if y == 0)
    empty = np.empty(0, dtype=int)
    if arm in ('pnu_continue', ARM):
        extra = PSEUDO_BATCH if pseudo else 0
        slots = (BATCH - extra) // 4
        draws = [sample_schedule(ids, count, steps, seed + offset).ravel() if count else empty
                 for offset, (ids, count) in enumerate(zip((positive, negative, pool, sorted(pseudo)),
                                                          (slots, slots, 2 * slots, extra), strict=True))]
    else:
        # Length bucketing only reorders the archived RandomSampler draws.
        ids = np.asarray([*sorted(initial), *sorted(pseudo)])
        rng = torch.Generator().manual_seed(seed)
        picked = ids[list(RandomSampler(ids, num_samples=BATCH * steps, generator=rng))]
        draws = [picked[np.isin(picked, cls)] for cls in (positive, negative, (), list(pseudo))]
    return dict(zip(SOURCES, draws, strict=True))


def exposures(out, archive, initial, pool, panel, source, steps):
    table, totals = [], {}
    for arm in METHODS:
        directory = out if arm == ARM else archive
        unique = {key: set() for key in SOURCES}
        counts = Counter()
        for r in range(1, ROUNDS + 1):
            stage = directory / f'{arm}_round{r:02d}'
            pseudo = saved_panel(stage.with_suffix('.csv'), panel, source)[1] if arm.endswith('ssl') or arm == ARM else {}
            draws = exposure_schedule(arm, initial, pool, pseudo, SEED + r, steps)
            n = {key: len(ids) for key, ids in draws.items()}
            one = {key: set(ids.tolist()) for key, ids in draws.items()}
            usage = json.loads(stage.with_name(stage.name + '_usage.json').read_text())
            total = sum(n.values())
            if usage['updates'] != steps or total != BATCH * steps:
                raise ValueError(f'Wrong total update or sample budget in {stage}')
            if arm in ('pnu_continue', ARM):
                if (any(n[k] != v for k, v in usage['sample_draws'].items())
                        or any(len(one[k]) != v for k, v in usage['unique_samples'].items())):
                    raise ValueError(f'PNU exposure reconstruction disagrees with the training log in {stage}')
            elif usage['total_sample_draws'] != total or usage['pseudo_set'] != len(pseudo):
                raise ValueError(f'BCE exposure reconstruction disagrees with the archived protocol in {stage}')
            counts.update(n)
            for key in SOURCES:
                unique[key].update(one[key])
            overlap = len(one['unlabeled'] & one['pseudo'])
            table.append((arm, r, steps, len(pseudo), total, *(n[k] for k in SOURCES),
                          *(len(one[k]) for k in SOURCES), overlap))
        totals[arm] = {'sample_draws': dict(counts),
                       'unique_samples': {key: len(ids) for key, ids in unique.items()},
                       'risk_and_pseudo_unique_overlap': len(unique['unlabeled'] & unique['pseudo'])}
    write_csv(out / 'exposures.csv',
              ('method', 'round', 'updates', 'selected_pseudo', 'total_draws', *SOURCES,
               *(f'unique_{k}' for k in SOURCES), 'risk_and_pseudo_unique_overlap'), table)
    return totals


def run_percent(root, archive, rows, splits, tokenizer, inputs, initial, source, device):
    root.mkdir(exist_ok=True)
    cfg = json.loads((archive / 'config.json').read_text())
    pool = sorted(set(splits['train']) - initial.keys())
    panel = sorted(np.random.default_rng(SEED + 1).choice(pool, min(PANEL, len(pool)), replace=False).tolist())
    recorded = {int(r['source_row']): int(r['label']) for r in read_csv(archive / 'labeled.csv')}
    if cfg['seed'] != SEED or cfg['rounds'] != ROUNDS or cfg['batch_size'] != BATCH or cfg['max_length'] != 512:
        raise ValueError(f'Archives do not match the PNU protocol in {archive}')
    if (cfg['panel_size'] != len(panel) or cfg['unlabeled_pool'] != len(pool) or cfg['ssl_confidence'] != CONFIDENCE
            or recorded != {source[i]: y for i, y in initial.items()}):
        raise ValueError(f'Archives have different labeled data or pool in {archive}')
    if cfg['bf16'] != (device.type == 'cuda' and torch.cuda.is_bf16_supported()):
        raise ValueError('Matching the archived numeric precision requires a BF16-capable GPU')
    selection = json.loads((archive / 'selected_pnu.json').read_text())
    mode = selection['mode']
    valid = selection['validation']
    if mode != max(('nnpu', 'nnnu'), key=lambda k: (valid[k]['mcc'], valid[k]['pr_auc'])):
        raise ValueError('Archived PNU teacher is not the validation-selected variant')
    teacher = archive / f'teacher_{mode}'
    steps = cfg['followup_steps']
    config = {**cfg, 'steps': steps, 'warmup_steps': round(.1 * steps),
              'initial_teacher': str(teacher), 'risk_mode': mode, 'pseudo_weight': LAMBDA,
              'pseudo_batch': PSEUDO_BATCH, 'pseudo_cap': len(panel) // 4,
              'joint_torch': str(torch.__version__), 'joint_transformers': transformers.__version__}
    protocol(root, config)
    print(cfg['dataset'], cfg['percent'], 'validation-selected', mode, flush=True)
    final = joint_rounds(root, archive, teacher, source, tokenizer, inputs, initial, pool, panel, mode, config, device)
    score_checkpoint(None, final, ARM, tokenizer, inputs, rows, splits, config, device, root)
    # Reference labels are read only after the training and pseudo-label selection finish.
    reference = {row.source_row: row.label for row in rows}
    split_sets = {split: {source[i] for i in idx} for split, idx in splits.items()}
    results = {}
    for arm in METHODS:
        path = root if arm == ARM else archive
        results[arm] = evaluate_saved(path / f'{arm}.json', path / f'{arm}_predictions.csv', reference, split_sets)
    truth = np.array([reference[i] == 1 for i in source])
    transitions = ssl_diagnostics(root, root, source, truth, (ARM,))
    previous = Path('results/pnu_diagnostics') / cfg['dataset'] / f"label{cfg['percent']}" / 'diagnostics.json'
    if previous.is_file():
        transitions.update(json.loads(previous.read_text())['ssl'])
    else:
        transitions.update(ssl_diagnostics(archive, root, source, truth))
    gain = {arm: {m: results[ARM]['test'][m] - results[arm]['test'][m] for m in CLASSIFICATION_METRICS}
            for arm in ('pnu_continue', 'pnu_ssl')}
    write_json(root / 'analysis.json', {'teacher': mode, 'results': results, 'joint_test_gain': gain,
                                        'transitions': transitions,
                                        'exposures': exposures(root, archive, initial, pool, panel, source, steps)})


def run(dataset, device):
    out = OUTPUT / dataset / f'seed{SEED}'
    if all((out / f'label{r}' / 'analysis.json').is_file() for r in (5, 10)):
        print(dataset, 'joint learning already analyzed', flush=True)
        return
    rows, splits, labels = original_data(dataset)
    out.mkdir(parents=True, exist_ok=True)
    source = [row.source_row for row in rows]
    archive = ROOT / dataset / f'seed{SEED}'
    config = json.loads((archive / 'label5' / 'config.json').read_text())
    print(dataset, 'tokenizing', len(rows), 'functions', flush=True)
    tokenizer, inputs = tokenize(rows, config['model'], config['max_length'])
    for ratio, initial in labels.items():
        stage = out / f'label{ratio}'
        if not (stage / 'analysis.json').is_file():
            run_percent(stage, archive / f'label{ratio}', rows, splits, tokenizer, inputs, initial, source, device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PNU risk and pseudo-label BCE joint learning')
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    run(args.dataset, torch.device(args.device))
