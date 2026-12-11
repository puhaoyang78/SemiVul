import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification

from scripts.run_factorial import SEEDS, load_data
from scripts.run_icvul import read_csv, write_csv, write_json
from scripts.run_motivation import score
from scripts.run_review import ARMS, BUDGET, DATASETS, OUTPUT as REVIEWS, candidate_scores, diverse_split, selected_coverage
from src.badge import badge_centers, binary_gradient_embeddings
from src.data import DEVIGN
from src.model import predict, tokenize, train
from src.pseudo import capped_confident, complementary_confident, risk_deciles


OUTPUT = Path('results/review_ssl_runs')
COMPLEMENTARY = Path('results/complementary_runs')
BADGE_ARMS = ('badge', 'risk_badge')
JOINT_ARMS = ('high_risk', 'mixed', *BADGE_ARMS)
RISK_POOL = 600
CONFIDENCE = .70
PSEUDO_CAP = 1000
FOLLOWUP_STEPS = 256


def read_review(path, source_rows, eligible):
    ids = [source_rows[int(r['source_row'])] for r in read_csv(path)]
    if len(ids) != BUDGET or len(set(ids)) != BUDGET or not set(ids) <= eligible:
        raise ValueError(f'{path} violates the review budget or split')
    return ids


def badge_reviews(out, rows, real, scores, config, tokenizer, inputs, device):
    paths = {arm: out / f'{arm}_review.csv' for arm in BADGE_ARMS}
    source = {rows[i].source_row: i for i in scores}
    if all(path.is_file() and (out / f'{arm}_review.json').is_file() for arm, path in paths.items()):
        return {arm: read_review(path, source, scores.keys()) for arm, path in paths.items()}
    model = AutoModelForSequenceClassification.from_pretrained(config['checkpoint'], local_files_only=True).to(device)
    print('Extracting BADGE gradients', len(scores), flush=True)
    grads = binary_gradient_embeddings(model, tokenizer, inputs, scores, config['eval_batch_size'], device, config['bf16'])
    del model
    ids = list(scores)
    risk_indices = sorted(range(len(ids)), key=lambda j: (-scores[ids[j]], ids[j]))[:RISK_POOL]
    selected = {'badge': [ids[j] for j in badge_centers(grads, BUDGET, config['seed'])],
                'risk_badge': [ids[risk_indices[j]] for j in badge_centers(grads[risk_indices], BUDGET, config['seed'])]}
    for arm, chosen in selected.items():
        positives = sum(rows[i].label for i in chosen)
        write_csv(paths[arm], ('source_row', 'probability', 'reference_label'),
                  ((rows[i].source_row, scores[i], rows[i].label) for i in chosen))
        write_json(out / f'{arm}_review.json', {'samples': len(chosen), 'reference_positive': positives,
                                              'coverage': selected_coverage(rows, chosen, real)})
        print(arm, 'reviewed positives', positives, flush=True)
    return selected


def save_teacher(model, path):
    temporary = path.with_name(f'.{path.name}_saving')
    model.save_pretrained(temporary)
    temporary.replace(path)


def replay_summary(path, original):
    rebuilt, archived = read_csv(path), read_csv(original)
    signature = lambda data: [(r['split'], r['source_row'], r['label']) for r in data]
    if signature(rebuilt) != signature(archived):
        raise ValueError(f'Archived predictions do not match reconstructed holdouts: {original}')
    a, b = (np.array([float(r['probability']) for r in data]) for data in (rebuilt, archived))
    return {'rows': len(a), 'identical_scores': int((a == b).sum()), 'max_abs_difference': float(abs(a - b).max())}


def review_checkpoint(out, old, arm, rows, splits, labels, config, tokenizer, inputs, device):
    checkpoint = out / f'{arm}_checkpoint'
    if checkpoint.is_dir():
        return checkpoint
    model = train(config['checkpoint'], tokenizer, inputs, labels, config, device, f'{config["seed"]}/{arm}/review')
    score(model, tokenizer, inputs, rows, splits, config, device, out, arm)
    if arm not in BADGE_ARMS:
        report = replay_summary(out / f'{arm}_predictions.csv', old / f'{arm}_predictions.csv')
        write_json(out / f'{arm}_replay.json', report)
        print(arm, 'audit replay', report, flush=True)
    save_teacher(model, checkpoint)
    return checkpoint


def pseudo_labels(out, arm, rows, order, checkpoint, config, tokenizer, inputs, device):
    path = out / f'{arm}_pseudo.csv'
    by_source = {rows[i].source_row: i for i in order}
    if path.is_file() and (out / f'{arm}_pseudo.json').is_file():
        data = read_csv(path)
        selected = {by_source[int(r['source_row'])]: int(r['pseudo_label']) for r in data}
        if len(data) != len(selected) or len(selected) > PSEUDO_CAP:
            raise ValueError(f'Invalid cached pseudo-label set: {path}')
        return selected
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device)
    selected, probabilities, scanned = capped_confident(
        order, lambda ids: predict(model, tokenizer, inputs, ids, config['eval_batch_size'], device, config['bf16']),
        CONFIDENCE, PSEUDO_CAP)
    del model
    save_pseudo(out, arm, rows, order, selected, probabilities, scanned)
    return selected


def save_pseudo(out, arm, rows, order, selected, probabilities, scanned):
    path = out / f'{arm}_pseudo.csv'
    write_csv(path, ('source_row', 'pseudo_label', 'probability'),
              ((rows[i].source_row, y, probabilities[i]) for i, y in selected.items()))
    report = {'pool': len(order), 'scanned': scanned, 'accepted': len(selected), 'counts': dict(Counter(selected.values()))}
    write_json(out / f'{arm}_pseudo.json', report)
    print(arm, 'pseudo', report, flush=True)


def completed(out, name):
    return (out / f'{name}.json').is_file() and (out / f'{name}_predictions.csv').is_file()


def followup_run(out, name, checkpoint, tokenizer, inputs, rows, splits, labels, config, device, pseudo=None):
    if not completed(out, name):
        model = train(checkpoint, tokenizer, inputs, labels, config, device, f'{config["seed"]}/{name}', pseudo_labels=pseudo)
        score(model, tokenizer, inputs, rows, splits, config, device, out, name)


def complementary_run(out, old_run, rows, splits, real, reviewed, scores, order, config, tokenizer, inputs, device):
    name = 'complementary'
    checkpoint = old_run / 'high_risk_checkpoint'
    if not completed(old_run, 'high_risk_ssl') or not completed(old_run, 'high_risk_supervised') or not checkpoint.is_dir():
        raise ValueError(f'Missing saved High-risk controls in {old_run}')
    regular = read_csv(old_run / 'high_risk_pseudo.csv')
    quotas = Counter(int(r['pseudo_label']) for r in regular)
    if not 0 < len(regular) <= PSEUDO_CAP or not quotas.keys() <= {0, 1}:
        raise ValueError(f'Invalid Standard SSL pseudo-label budget in {old_run}')
    path = out / 'config.json'
    protocol = {'followup': config, 'checkpoint': str(checkpoint), 'confidence': CONFIDENCE,
                'risk_bins': 10, 'matched_counts': {str(y): n for y, n in quotas.items()}, 'standard_run': str(old_run)}
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError(f'Experiment config changed: {path}')
    write_json(path, protocol)
    if not completed(out, name):
        by_source = {rows[i].source_row: i for i in order}
        if (out / f'{name}_pseudo.json').is_file():
            selection = read_csv(out / f'{name}_pseudo.csv')
            selected = {by_source[int(r['source_row'])]: int(r['pseudo_label']) for r in selection}
            if len(selection) != len(selected):
                raise ValueError(f'Duplicate pseudo-labels in {out}')
        else:
            bands, _ = risk_deciles({rows[i].source_row: p for i, p in scores.items()})
            bins = {i: bands[rows[i].source_row] for i in scores}
            model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device)
            selected, probabilities, scanned = complementary_confident(
                order, lambda ids: predict(model, tokenizer, inputs, ids, config['eval_batch_size'], device, config['bf16']),
                CONFIDENCE, bins, reviewed, quotas)
            del model
            save_pseudo(out, name, rows, order, selected, probabilities, scanned)
        if Counter(selected.values()) != quotas:
            raise ValueError(f'{out} cannot match Standard SSL quotas {dict(quotas)}: {dict(Counter(selected.values()))}')
        labels = real | {i: rows[i].label for i in reviewed}
        followup_run(out, name, checkpoint, tokenizer, inputs, rows, splits, labels, config, device, selected)
    # DiverseVul has saved pool scores and initial weights. Its holdout
    # probabilities are needed for applying the same risk boundaries.
    if 'split_file' in config and not completed(out, 'initial_teacher'):
        teacher = AutoModelForSequenceClassification.from_pretrained(config['checkpoint'], local_files_only=True).to(device)
        score(teacher, tokenizer, inputs, rows, splits, config, device, out, 'initial_teacher')


def run(dataset, seeds, device, complementary=False):
    rows, splits = diverse_split() if dataset == 'diversevul' else load_data(dataset, DEVIGN)[:2]
    by_source = {r.source_row: i for i, r in enumerate(rows)}
    tokenizer = inputs = None
    for seed in seeds:
        key = f'{dataset}_seed{seed}'
        old = REVIEWS / key
        saved = OUTPUT / key
        out = COMPLEMENTARY / key if complementary else saved
        out.mkdir(parents=True, exist_ok=True)
        config = json.loads((old / 'config.json').read_text())
        config['bf16'] = device.type == 'cuda' and torch.cuda.is_bf16_supported()
        source = old if dataset == 'diversevul' else REVIEWS.parent / f'factorial_{dataset}' / f'seed{seed}'
        real = {by_source[int(r['source_row'])]: int(r['label']) for r in read_csv(source / 'labeled.csv')}
        eligible = set(splits['train']) - real.keys()
        scores = candidate_scores(old, old, by_source, eligible)
        if scores.keys() != eligible:
            raise ValueError(f'Archived review teacher probabilities do not cover the full pool for {key}')
        stored = {'review': config, 'risk_candidates': RISK_POOL, 'review_budget': BUDGET,
                  'followup_steps': FOLLOWUP_STEPS, 'confidence': CONFIDENCE, 'pseudo_cap': PSEUDO_CAP}
        path = saved / 'config.json'
        if path.exists() and json.loads(path.read_text()) != stored:
            raise ValueError(f'Experiment config changed: {path}')
        if complementary and not path.is_file():
            raise ValueError(f'Missing Standard SSL configuration: {path}')
        if not complementary:
            write_json(path, stored)
        if tokenizer is None:
            tokenizer, inputs = tokenize(rows, config['model'], config['max_length'])
        reviews = {a: read_review(old / f'{a}_review.csv', by_source, eligible) for a in ARMS}
        if complementary:
            reviews.update({a: read_review(saved / f'{a}_review.csv', by_source, eligible) for a in BADGE_ARMS})
        else:
            reviews.update(badge_reviews(out, rows, real, scores, config, tokenizer, inputs, device))
        order = sorted(eligible - {i for ids in reviews.values() for i in ids})
        Random(seed).shuffle(order)
        followup = {**config, 'steps': FOLLOWUP_STEPS, 'warmup_steps': round(FOLLOWUP_STEPS * .1)}
        if complementary:
            complementary_run(out, saved, rows, splits, real, reviews['high_risk'], scores, order, followup,
                              tokenizer, inputs, device)
            continue
        for arm in JOINT_ARMS:
            if all(completed(out, f'{arm}_{group}') for group in ('supervised', 'ssl')):
                continue
            labels = real | {i: rows[i].label for i in reviews[arm]}
            checkpoint = review_checkpoint(out, old, arm, rows, splits, labels, config, tokenizer, inputs, device)
            pseudo = pseudo_labels(out, arm, rows, order, checkpoint, followup, tokenizer, inputs, device)
            for group, extra in (('supervised', None), ('ssl', pseudo)):
                name = f'{arm}_{group}'
                followup_run(out, name, checkpoint, tokenizer, inputs, rows, splits, labels, followup, device, extra)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='BADGE reviews and matched supervised or self-training continuations')
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--seed', nargs='+', type=int, choices=SEEDS, default=[42])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--complementary', action='store_true', help='match saved High-risk SSL quotas with risk coverage selection')
    args = parser.parse_args()
    run(args.dataset, args.seed, torch.device(args.device), args.complementary)
