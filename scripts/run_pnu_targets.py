"""Matched continuation from a saved PNU teacher with hard, soft and pairwise targets."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from scripts.analyze_pnu_research import paired_errors, read_predictions
from scripts.run_baseline_benchmarks import load_model, protocol, save
from scripts.run_icvul import read_csv, write_csv, write_json
from scripts.run_pnu import BATCH, CONFIDENCE, DATASETS, ROOT, SEED, original_data, score_checkpoint, score_pool
from scripts.run_pnu_joint import saved_panel
from src.evaluation import CLASSIFICATION_METRICS
from src.model import optimize, tokenize
from src.pnu import sample_schedule
from src.selection import confidence_selection


OUTPUT = Path('results/pnu_targets')
ARMS = ('bce', 'ssl', 'hard', 'soft', 'rank')
REAL_BATCH, RELIABLE_BATCH, PAIR_BATCH = 24, 4, 2
MAX_PAIRS = 128
EXTRA_WEIGHT = .5


def read_json(path):
    return json.loads(path.read_text())


def extra_pairs(panel, scores, reliable, seed):
    remaining = [i for i in panel if i not in reliable]
    # Seeded ties at rank boundaries. A tied pair provides no ordering target.
    ordered = sorted(np.random.default_rng(seed).permutation(remaining).tolist(), key=scores.__getitem__)
    count = min(MAX_PAIRS, len(ordered) // 2)
    return [(high, low) for high, low in zip(reversed(ordered[-count:]), ordered[:count])
            if scores[high] > scores[low]]


def training_schedule(initial, reliable, pairs, inputs, steps, seed):
    real = sample_schedule(sorted(initial), REAL_BATCH, steps, seed)
    hard = sample_schedule(sorted(reliable), RELIABLE_BATCH, steps, seed + 1)
    extra = np.asarray(pairs)[sample_schedule(list(range(len(pairs))), PAIR_BATCH, steps, seed + 2)]
    # Parallel length buckets keep the real/hard/paired slots fixed in each batch.
    lengths = np.array([len(tokens) if tokens is not None else 0 for tokens in inputs])
    for start in range(0, steps, 32):
        r, h, e = real[start:start + 32], hard[start:start + 32], extra[start:start + 32]
        r[:] = r.ravel()[np.argsort(lengths[r.ravel()], kind='stable')].reshape(r.shape)
        h[:] = h.ravel()[np.argsort(lengths[h.ravel()], kind='stable')].reshape(h.shape)
        p = e.reshape(-1, 2)
        e[:] = p[np.argsort(lengths[p].max(axis=1), kind='stable')].reshape(e.shape)
    schedule = np.concatenate((real, hard, extra.reshape(steps, -1)), axis=1)
    return schedule[np.random.default_rng(seed + 3).permutation(steps)]


def continuation_loss(logits, targets, arm):
    true_end = REAL_BATCH
    hard_end = true_end + RELIABLE_BATCH
    if arm == 'bce':
        return F.binary_cross_entropy_with_logits(logits[:true_end], targets[:true_end])
    base = F.binary_cross_entropy_with_logits(logits[:hard_end], targets[:hard_end])
    if arm == 'ssl':
        return base
    extra = logits[hard_end:]
    if arm == 'rank':
        high, low = extra.reshape(-1, 2).unbind(1)
        loss = F.softplus(low - high).mean()
    else:
        probability = targets[hard_end:]
        if arm == 'hard':
            probability = (probability >= .5).float()
        loss = F.binary_cross_entropy_with_logits(extra, probability)
    return base + EXTRA_WEIGHT * loss


def train_arm(out, start, arm, tokenizer, inputs, schedule, targets, cfg, device):
    if (out / arm).is_dir() and (out / f'{arm}_usage.json').is_file():
        return
    torch.manual_seed(cfg['seed'])
    model = load_model(start, device)
    usage = {'input_tokens': 0, 'padded_tokens': 0}
    started = perf_counter()

    def batches():
        for ids in schedule:
            sequences = [inputs[i] for i in ids]
            batch = tokenizer.pad({'input_ids': sequences}, padding=True, pad_to_multiple_of=8, return_tensors='pt')
            usage['input_tokens'] += sum(map(len, sequences))
            usage['padded_tokens'] += batch['input_ids'].numel()
            batch['targets'] = torch.tensor([targets[i] for i in ids], dtype=torch.float32)
            yield batch.to(device)

    def objective(model, batch):
        targets = batch.pop('targets')
        logits = model(**batch).logits.float()
        return continuation_loss(logits[:, 1] - logits[:, 0], targets, arm)

    optimize(model, batches(), objective, cfg, device, arm)
    save(model, out / arm)
    steps = len(schedule)
    write_json(out / f'{arm}_usage.json', {**usage, 'updates': steps, 'sample_draws': int(schedule.size),
                                           'real_supervision': steps * REAL_BATCH,
                                           'hard_supervision': steps * RELIABLE_BATCH if arm != 'bce' else 0,
                                           'extra_supervision': steps * 2 * PAIR_BATCH if arm in ARMS[2:] else 0,
                                           'seconds': perf_counter() - started})


def rank_stats(p, y):
    negative = np.sort(p[y == 0])
    positive = p[y == 1]
    lower = np.searchsorted(negative, positive, side='left')
    upper = np.searchsorted(negative, positive, side='right')
    correct, ties, total = int(lower.sum()), int((upper - lower).sum()), len(negative) * len(positive)
    return {'functions': len(p), 'positive': len(positive), 'cross_class_pairs': total, 'correct': correct,
            'ties': ties, 'concordance': (correct + .5 * ties) / total if total else None}


def candidate_diagnostics(rows, panel, scores, reliable, pairs):
    remaining = [i for i in panel if i not in reliable]
    p = np.array([scores[i] for i in remaining])
    y = np.array([rows[i].label for i in remaining])
    confidence = np.maximum(p, 1 - p)
    bins = {}
    for lo, hi in ((.5, .6), (.6, .7), (.7, .85), (.85, 1.01)):
        mask = (confidence >= lo) & (confidence < hi)
        bins[f'{lo:g}-{min(hi, 1):g}'] = rank_stats(p[mask], y[mask])
    below = p < .5
    high, low = map(np.asarray, zip(*pairs, strict=True))
    direction = np.array([rows[i].label - rows[j].label for i, j in pairs])
    single_class = [scores[i] < .5 and scores[j] < .5 for i, j in pairs]
    endpoints = set(high) | set(low)
    return {'unused': rank_stats(p, y), 'unused_positive_below_half': int(y[below].sum()),
            'teacher_negative_region': rank_stats(p[below], y[below]), 'confidence_bins': bins,
            'below_confidence': int((confidence < CONFIDENCE).sum()),
            'hard_by_label': {str(label): {'count': sum(v == label for v in reliable.values()),
                                          'correct': sum(v == label == rows[i].label for i, v in reliable.items())}
                              for label in (0, 1)},
            'extra_pairs': {'count': len(pairs), 'correct': int((direction > 0).sum()),
                            'reversed': int((direction < 0).sum()), 'same_reference_label': int((direction == 0).sum()),
                            'both_teacher_negative': sum(single_class),
                            'mean_score_gap': float(np.mean([scores[i] - scores[j] for i, j in pairs])),
                            'positive_reference': sum(rows[i].label for i in endpoints),
                            'below_confidence_endpoints': sum(max(scores[i], 1 - scores[i]) < CONFIDENCE
                                                              for i in endpoints)}}


def run_round(out, archive, rows, splits, initial, source, panel, teacher, tokenizer, inputs, cfg, device, round_no):
    out.mkdir(parents=True, exist_ok=True)
    if round_no == 1:
        p, reliable = saved_panel(archive / 'pnu_ssl_round01.csv', panel, source)
        parents = dict.fromkeys(ARMS, teacher)
    else:
        previous = out.with_name(f'round{round_no - 1:02d}')
        parents = {arm: previous / arm for arm in ARMS}
        path = out / 'teacher_panel.csv'
        score_pool(parents['ssl'], path, tokenizer, inputs, panel, source, cfg, device)
        records = read_csv(path)
        if [int(row['source_row']) for row in records] != [source[i] for i in panel]:
            raise ValueError(f'Different panel in {path}')
        p = np.array([float(row['probability']) for row in records])
        labels, _, chosen = confidence_selection(p, CONFIDENCE, len(panel) // 4)
        reliable = {panel[j]: int(labels[j]) for j in chosen}
    scores = dict(zip(panel, p.tolist(), strict=True))
    pairs = extra_pairs(panel, scores, reliable, SEED + round_no)
    if not reliable or not pairs:
        raise ValueError(f'No shared reliable set or distinct-score pairs in {out}')
    if set(initial) & set(panel) or any(i in reliable or j in reliable for i, j in pairs):
        raise ValueError(f'Training pools overlap in {out}')
    cfg = {**cfg, 'seed': SEED + round_no}
    schedule = training_schedule(initial, reliable, pairs, inputs, cfg['steps'], cfg['seed'])
    if schedule.shape != (cfg['steps'], cfg['batch_size']):
        raise ValueError('Matched batches differ from the archived forward budget')
    write_csv(out / 'pairs.csv', ('higher_source_row', 'lower_source_row', 'higher_score', 'lower_score'),
              ((source[i], source[j], scores[i], scores[j]) for i, j in pairs))
    write_csv(out / 'reliable.csv', ('source_row', 'label', 'probability'),
              ((source[i], y, scores[i]) for i, y in reliable.items()))
    targets = scores | reliable | initial
    for arm in ARMS:
        train_arm(out, parents[arm], arm, tokenizer, inputs, schedule, targets, cfg, device)
    # Reference labels enter only after all five arms have finished training.
    split_reference = {k: {source[i]: rows[i].label for i in splits[k]} for k in ('valid', 'test')}
    truth = np.array(list(split_reference['test'].values()), dtype=bool)
    results, decisions = {}, {}
    for arm in ARMS:
        results[arm] = score_checkpoint(None, out / arm, arm, tokenizer, inputs, rows, splits, cfg, device, out)
        values = read_predictions(out / f'{arm}_predictions.csv', split_reference)['test']
        decisions[arm] = values >= results[arm]['threshold']
    if round_no == 1:
        archived = 'archived_ssl'
        results[archived] = score_checkpoint(None, archive / 'pnu_ssl_round01', archived, tokenizer, inputs,
                                              rows, splits, cfg, device, out)
    deltas = {arm: {m: results[arm]['test'][m] - results['bce']['test'][m] for m in CLASSIFICATION_METRICS}
              for arm in results if arm != 'bce'}
    comparisons = {arm: paired_errors(truth, decisions['bce'], decisions[arm]) for arm in ARMS[1:]}
    usage = {arm: read_json(out / f'{arm}_usage.json') for arm in ARMS}
    for key in ('updates', 'sample_draws', 'real_supervision', 'input_tokens', 'padded_tokens'):
        if len({v[key] for v in usage.values()}) != 1:
            raise ValueError(f'Unmatched {key} in {out}')
    write_json(out / 'analysis.tmp', {'metrics': results, 'delta_vs_bce': deltas, 'test_changes_vs_bce': comparisons,
                                      'usage': usage, 'candidates': candidate_diagnostics(rows, panel, scores, reliable, pairs)})
    (out / 'analysis.tmp').replace(out / 'analysis.json')


def run(dataset, device, rounds):
    root = OUTPUT / dataset / f'seed{SEED}'
    if all((root / f'label{ratio}' / f'round{round_no:02d}' / 'analysis.json').is_file()
           for ratio in (5, 10) for round_no in range(1, rounds + 1)):
        return
    rows, splits, labeled = original_data(dataset)
    source = [row.source_row for row in rows]
    needed = set(splits['valid']) | set(splits['test'])
    plans = {}
    for ratio, initial in labeled.items():
        archive = ROOT / dataset / f'seed{SEED}' / f'label{ratio}'
        cfg = read_json(archive / 'config.json')
        pool = sorted(set(splits['train']) - initial.keys())
        panel = sorted(np.random.default_rng(SEED + 1).choice(pool, cfg['panel_size'], replace=False).tolist())
        recorded = {int(r['source_row']): int(r['label']) for r in read_csv(archive / 'labeled.csv')}
        teacher = archive / f"teacher_{read_json(archive / 'selected_pnu.json')['mode']}"
        if (recorded != {source[i]: y for i, y in initial.items()} or cfg['unlabeled_pool'] != len(pool)
                or cfg['max_length'] != 512 or cfg['batch_size'] != BATCH or cfg['ssl_confidence'] != CONFIDENCE):
            raise ValueError(f'Incompatible PNU archive at {archive}')
        if cfg['bf16'] != (device.type == 'cuda' and torch.cuda.is_bf16_supported()):
            raise ValueError('Matching the archived precision requires a BF16-capable GPU')
        steps = cfg['followup_steps']
        config = {**cfg, 'steps': steps, 'warmup_steps': round(.1 * steps), 'teacher': str(teacher),
                  'real_batch': REAL_BATCH, 'reliable_batch': RELIABLE_BATCH, 'pair_batch': PAIR_BATCH,
                  'extra_weight': EXTRA_WEIGHT, 'max_pairs': MAX_PAIRS}
        plans[ratio] = archive, panel, teacher, config
        needed.update(initial)
        needed.update(panel)
    model, max_length = plans[5][-1]['model'], plans[5][-1]['max_length']
    if any((cfg['model'], cfg['max_length']) != (model, max_length) for _, _, _, cfg in plans.values()):
        raise ValueError('Both ratios must use the same backbone and token budget')
    positions = sorted(needed)
    print(dataset, 'tokenizing', len(positions), 'functions', flush=True)
    tokenizer, tokens = tokenize([rows[i] for i in positions], model, max_length)
    inputs = [None] * len(rows)
    for i, item in zip(positions, tokens, strict=True):
        inputs[i] = item
    for ratio, (archive, panel, teacher, cfg) in plans.items():
        group = root / f'label{ratio}'
        group.mkdir(parents=True, exist_ok=True)
        protocol(group, cfg)
        for round_no in range(1, rounds + 1):
            out = group / f'round{round_no:02d}'
            if (out / 'analysis.json').is_file():
                continue
            print(dataset, ratio, 'round', round_no, flush=True)
            run_round(out, archive, rows, splits, labeled[ratio], source, panel, teacher,
                      tokenizer, inputs, cfg, device, round_no)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--rounds', type=int, choices=(1, 3), default=1)
    args = parser.parse_args()
    run(args.dataset, torch.device(args.device), args.rounds)
