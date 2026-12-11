import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.analyze_pnu import evaluate_saved
from scripts.run_baseline_benchmarks import protocol
from scripts.run_icvul import read_csv, write_csv, write_json
from scripts.run_pnu import (
    BATCH, CONFIDENCE, DATASETS, ROOT, ROUNDS, SEED, bce_checkpoint, original_data, score_checkpoint,
)
from scripts.run_pnu_joint import saved_panel
from src.evaluation import CLASSIFICATION_METRICS
from src.model import tokenize


OUTPUT = Path('results/pnu_positive')
PAIRED = Path('results/pnu_complementarity')
TOPK = 'ssl_topk'
COMPLEMENT = 'complementary'
ARMS = (TOPK, COMPLEMENT)
POSITIVE_BUDGET = 64
NEGATIVE_BUDGET = 448


def choose(panel, ssl, pnu, seed, positive_budget=POSITIVE_BUDGET, negative_budget=NEGATIVE_BUDGET):
    panel = np.asarray(panel)
    if (len(panel) != len(set(panel)) or ssl.shape != panel.shape or pnu.shape != panel.shape
            or not all(np.isfinite(x).all() and ((0 <= x) & (x <= 1)).all() for x in (ssl, pnu))):
        raise ValueError('Expected one finite SSL and PNU probability per distinct candidate')
    order = np.empty(len(panel), dtype=int)
    order[np.argsort(panel)] = np.random.default_rng(seed).permutation(len(panel))
    top = np.lexsort((order, -ssl))[:positive_budget]
    if len(top) != positive_budget:
        raise ValueError('Too few SSL candidates for the positive budget')
    eligible = (ssl < .5) & (pnu >= CONFIDENCE)
    eligible[top] = False
    candidates = np.lexsort((order, -pnu))
    added = candidates[eligible[candidates]][:positive_budget // 2]
    removed = top[len(top) - len(added):]
    complementary = np.concatenate((top[:len(top) - len(added)], added))
    negative = (1 - ssl) >= CONFIDENCE
    negative[np.concatenate((top, added))] = False
    ranked = np.lexsort((order, ssl))
    common = ranked[negative[ranked]][:negative_budget]
    if len(common) != negative_budget:
        raise ValueError('Too few common high-confidence negative candidates for the fixed budget')

    def boundary(values, chosen, mask=None):
        if not len(chosen):
            return 0
        tied = values == values[chosen[-1]]
        return int((tied if mask is None else tied & mask).sum())

    return {TOPK: panel[top].tolist(), COMPLEMENT: panel[complementary].tolist(),
            'negative': panel[common].tolist(), 'added': panel[added].tolist(), 'removed': panel[removed].tolist(),
            'available_replacements': int(eligible.sum()), 'ssl_topk_below_half': int((ssl[top] < .5).sum()),
            'boundary_tie_count': {'ssl_positive': boundary(ssl, top), 'pnu_added': boundary(pnu, added, eligible),
                                   'ssl_negative': boundary(ssl, common, negative)}}


def archive_rounds(dataset, ratio, archive, source, by_source, pool, config):
    path = PAIRED / dataset / f'seed{SEED}' / f'label{ratio}' / 'paired_predictions.csv'
    paired = read_csv(path)
    records = [r for r in paired if r['updates_completed'] == '0']
    panel = [by_source[int(r['source_row'])] for r in records]
    if len(set(panel)) != config['panel_size'] or len(panel) != len(set(panel)) or not set(panel) <= pool:
        raise ValueError(f'Unexpected candidate panel in {path}')
    choices = []
    for step in range(ROUNDS):
        rows = [r for r in paired if int(r['updates_completed']) == step]
        if [int(r['source_row']) for r in rows] != [source[i] for i in panel]:
            raise ValueError(f'Unmatched candidates in {path}, step {step}')
        ssl, baseline = saved_panel(archive / f'pnu_ssl_round{step + 1:02d}.csv', panel, source)
        pnu = np.asarray([float(r['pnu_probability']) for r in rows])
        if not np.array_equal(ssl, [float(r['ssl_probability']) for r in rows]):
            raise ValueError(f'SSL probabilities changed in {path}, step {step}')
        if sum(int(r['ssl_selected_next']) for r in rows) != len(baseline) or any(
                bool(int(r['ssl_selected_next'])) != (i in baseline) for i, r in zip(panel, rows, strict=True)):
            raise ValueError(f'SSL selections changed in {path}, step {step}')
        if step == 0 and not np.array_equal(ssl, pnu):
            raise ValueError('Both paths must start from the shared PNU teacher')
        selection = choose(panel, ssl, pnu, SEED + step + 1)
        selection['baseline'] = baseline
        selection['scores'] = dict(zip(panel, zip(ssl, pnu, strict=True), strict=True))
        choices.append(selection)
    return panel, choices


def set_statistics(rows, ids):
    subsets = {'project': [(rows[i].project,) if rows[i].project else () for i in ids],
               'cwe': [rows[i].cwes for i in ids],
               'commit': [(f'{rows[i].project}:{rows[i].commit}',) if rows[i].commit else () for i in ids],
               'cve': [rows[i].cves for i in ids]}
    return {name: {'known_functions': sum(bool(keys) for keys in keys_by_row),
                   'keys': sorted({key for keys in keys_by_row for key in keys})}
            for name, keys_by_row in subsets.items()}


def quality(rows, ids, context):
    positives = {i for i in ids if rows[i].label == 1}
    metadata = set_statistics(rows, positives)
    return {'selected': len(ids), 'correct': len(positives), 'precision': len(positives) / len(ids) if ids else None,
            'panel_positive_coverage': len(positives) / context['panel_positives'],
            'pool_positive_coverage': len(positives) / context['pool_positives'],
            'candidate_metadata': set_statistics(rows, ids), 'true_positive_metadata': metadata,
            'panel_metadata_coverage': {key: len(fields['keys']) / len(context['panel_metadata'][key]['keys'])
                                        if context['panel_metadata'][key]['keys'] else None
                                        for key, fields in metadata.items()}}


def run_percent(out, archive, rows, splits, initial, pool, panel, choices, tokenizer, inputs, cfg, device):
    expected = {rows[i].source_row: y for i, y in initial.items()}
    recorded = {int(r['source_row']): int(r['label']) for r in read_csv(archive / 'labeled.csv')}
    if (recorded != expected or cfg['seed'] != SEED or cfg['rounds'] != ROUNDS or cfg['batch_size'] != BATCH
            or cfg['ssl_confidence'] != CONFIDENCE or cfg['max_length'] != 512 or cfg['unlabeled_pool'] != len(pool)):
        raise ValueError(f'Incompatible original PNU protocol at {archive}')
    if cfg['bf16'] != (device.type == 'cuda' and torch.cuda.is_bf16_supported()):
        raise ValueError('Matching the archived training precision requires a BF16-capable GPU')
    mode = json.loads((archive / 'selected_pnu.json').read_text())['mode']
    teacher = archive / f'teacher_{mode}'
    steps = cfg['followup_steps']
    config = {**cfg, 'steps': steps, 'warmup_steps': round(.1 * steps), 'initial_teacher': str(teacher),
              'positive_budget': POSITIVE_BUDGET, 'negative_budget': NEGATIVE_BUDGET,
              'max_replacement_fraction': .5, 'use_frozen_round_predictions': True}
    out.mkdir(parents=True, exist_ok=True)
    protocol(out, config)
    parents = dict.fromkeys(ARMS, teacher)
    checkpoint_paths, saved_assignments = [], []
    for r, chosen in enumerate(choices, 1):
        assignments = {arm: dict.fromkeys(chosen[arm], 1) | dict.fromkeys(chosen['negative'], 0) for arm in ARMS}
        shared_parent = parents[TOPK] == parents[COMPLEMENT]
        for arm in ARMS:
            order = [*chosen[arm], *chosen['negative']]
            stage = out / f'{arm}_round{r:02d}'
            if len(order) != len(assignments[arm]) or set(order) & initial.keys():
                raise ValueError('Conflicting or overlapping pseudo-label assignment')
            if arm == COMPLEMENT and shared_parent and assignments[arm] == assignments[TOPK]:
                stage = parents[TOPK]
            else:
                if arm == TOPK:
                    print(cfg['dataset'], cfg['percent'], r, 'replacements', len(chosen['added']), flush=True)
                bce_checkpoint(stage, parents[arm], tokenizer, inputs, initial, {**config, 'seed': SEED + r},
                               device, assignments[arm], pseudo_order=order)
            parents[arm] = stage
        checkpoint_paths.append({arm: str(path) for arm, path in parents.items()})
        saved_assignments.append({'baseline': chosen['baseline'], **assignments})
        for arm, assignment in saved_assignments[-1].items():
            write_csv(out / f'{arm}_round{r:02d}_pseudo.csv',
                      ('source_row', 'assigned_label', 'ssl_probability', 'pnu_probability', 'origin'),
                      ((rows[i].source_row, y, *chosen['scores'][i],
                        'pnu' if arm == COMPLEMENT and i in chosen['added'] else 'ssl')
                       for i, y in assignment.items()))
    source = [row.source_row for row in rows]
    reference = {row.source_row: row.label for row in rows}
    split_sets = {split: {source[i] for i in idx} for split, idx in splits.items()}
    results = {'baseline': evaluate_saved(archive / 'pnu_ssl.json', archive / 'pnu_ssl_predictions.csv',
                                         reference, split_sets)}
    prediction_paths = {'baseline': str(archive / 'pnu_ssl_predictions.csv')}
    for arm, path in parents.items():
        key = TOPK if path == parents[TOPK] else arm
        score_checkpoint(None, path, key, tokenizer, inputs, rows, splits, config, device, out)
        pred = out / f'{key}_predictions.csv'
        prediction_paths[arm] = str(pred)
        results[arm] = evaluate_saved(out / f'{key}.json', pred, reference, split_sets)

    # Hidden labels and event metadata only enter this post-training evaluation.
    positives = {i for i in panel if rows[i].label == 1}
    context = {'panel_positives': len(positives), 'pool_positives': sum(rows[i].label == 1 for i in pool),
               'panel_metadata': set_statistics(rows, positives)}
    round_results = []
    cumulative = {key: set() for key in ('baseline', *ARMS, 'added', 'removed')}
    for chosen, assignments in zip(choices, saved_assignments, strict=True):
        selected = {arm: {i for i, label in pseudo.items() if label == 1} for arm, pseudo in assignments.items()}
        selected.update(added=set(chosen['added']), removed=set(chosen['removed']))
        round_results.append({key: quality(rows, ids, context) for key, ids in selected.items()} |
                             {k: chosen[k] for k in ('available_replacements', 'ssl_topk_below_half', 'boundary_tie_count')})
        for key, ids in selected.items():
            cumulative[key].update(ids)
    delta = {arm: {m: results[COMPLEMENT]['test'][m] - results[arm]['test'][m] for m in CLASSIFICATION_METRICS}
             for arm in ('baseline', TOPK)}
    write_json(out / 'analysis.json', {'results': results, 'complementary_gain': delta, 'context': context,
                                       'rounds': round_results, 'cumulative': {k: quality(rows, v, context)
                                                                            for k, v in cumulative.items()},
                                       'checkpoints': checkpoint_paths, 'predictions': prediction_paths})


def run(dataset, device):
    root = OUTPUT / dataset / f'seed{SEED}'
    if all((root / f'label{r}' / 'analysis.json').is_file() for r in (5, 10)):
        print(dataset, 'using completed positive pseudo-label experiment', flush=True)
        return
    rows, splits, labels = original_data(dataset)
    source = [row.source_row for row in rows]
    by_source = {s: i for i, s in enumerate(source)}
    plans = {}
    needed = set(splits['valid']) | set(splits['test'])
    for ratio, initial in labels.items():
        if (root / f'label{ratio}' / 'analysis.json').is_file():
            continue
        archive = ROOT / dataset / f'seed{SEED}' / f'label{ratio}'
        cfg = json.loads((archive / 'config.json').read_text())
        pool = set(splits['train']) - initial.keys()
        panel, choices = archive_rounds(dataset, ratio, archive, source, by_source, pool, cfg)
        plans[ratio] = archive, pool, panel, choices, cfg
        needed.update(initial)
        needed.update(panel)
    encodings = {(cfg['model'], cfg['max_length']) for _, _, _, _, cfg in plans.values()}
    if len(encodings) != 1:
        raise ValueError('Expected a shared archived backbone and token budget')
    model, max_length = encodings.pop()
    positions = sorted(needed)
    print(dataset, 'tokenizing', len(positions), 'used functions', flush=True)
    tokenizer, tokens = tokenize([rows[i] for i in positions], model, max_length)
    inputs = [None] * len(rows)
    for i, token_ids in zip(positions, tokens, strict=True):
        inputs[i] = token_ids
    for ratio, (archive, pool, panel, choices, cfg) in plans.items():
        run_percent(root / f'label{ratio}', archive, rows, splits, labels[ratio], pool, panel, choices,
                    tokenizer, inputs, cfg, device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Matched fixed-score SSL and PNU positive pseudo-label expansion')
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    run(args.dataset, torch.device(args.device))
