import argparse
import json
from pathlib import Path
from random import Random

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from scripts.analyze_prior_weak import save
from scripts.run_density import OUTPUT as DENSITY, case_data, dataset_rows
from scripts.run_factorial import SEEDS
from scripts.run_icvul import read_csv, write_json
from scripts.run_review import DATASETS
from src.data import DATA_ROOT
from src.equivalence import PROTOCOL, VIEWS, equivalent_views, input_prefix
from src.model import predict


OUTPUT = Path('results/equivalence_runs')
REPAIRS = DATA_ROOT / 'PrimeVul_v0.1' / 'primevul_test_paired.jsonl'
CONFIDENCE = .70
CONFIDENCE_BINS = [.75, .80, .85, .90, .95, .97, .99, .995, .999]


def encode(tokenizer, texts):
    return [tokens for start in range(0, len(texts), 256)
            for tokens in tokenizer(texts[start:start + 256], truncation=False, verbose=False)['input_ids']]


def sampled_indices(indices, cap):
    order = sorted(indices)
    return sorted(Random(42).sample(order, min(cap, len(order))))


def make_pairs(tokenizer, rows, ids, transforms=VIEWS):
    original = encode(tokenizer, [rows[i].code for i in ids])
    views = [equivalent_views(rows[i].code) for i in ids]
    inputs = [input_prefix(a) for a in original]
    pairs, audits = {}, []
    for name in transforms:
        changed = [j for j, view in enumerate(views) if view is not None and view[name] != rows[ids[j]].code]
        other = encode(tokenizer, [views[j][name] for j in changed])
        eff = []
        for j, tokens in zip(changed, other, strict=True):
            transformed = input_prefix(tokens)
            if inputs[j] != transformed:
                eff.append((j, len(inputs), len(original[j]), len(tokens)))
                inputs.append(transformed)
        count = len(eff)
        pairs[name] = eff
        audits.append({'transform': name, 'sampled': len(ids), 'unsupported': sum(v is None for v in views),
                       'source_changed': len(changed), 'same_full_tokens': sum(original[j] == b for j, b in zip(changed, other)),
                       'same_model_input': len(changed) - count, 'effective': count,
                       'original_only_truncated': sum(a > 512 >= b for _, _, a, b in eff),
                       'variant_only_truncated': sum(b > 512 >= a for _, _, a, b in eff),
                       'both_truncated': sum(min(a, b) > 512 for _, _, a, b in eff),
                       'mean_full_length_change': sum(b - a for _, _, a, b in eff) / count if count else None,
                       'mean_input_token_changes': sum(abs(len(inputs[j]) - len(inputs[k]))
                           + sum(x != y for x, y in zip(inputs[j], inputs[k])) for j, k, _, _ in eff) / count if count else None})
    return inputs, pairs, audits


def matched_accuracy(p, changed, labels):
    original_class = p >= .5
    confidence = np.maximum(p, 1 - p)
    stable = original_class == (changed >= .5)
    correct = original_class == labels
    buckets = np.searchsorted(CONFIDENCE_BINS, confidence, side='right')
    result = []
    for prediction in ('negative', 'positive', 'all'):
        mask = confidence >= CONFIDENCE
        if prediction != 'all':
            mask &= original_class == (prediction == 'positive')
        cells = []
        for cls in (False, True):
            for band in range(len(CONFIDENCE_BINS) + 1):
                group = mask & (original_class == cls) & (buckets == band)
                a, b = correct[group & stable], correct[group & ~stable]
                if len(a) and len(b):
                    cells.append((min(len(a), len(b)), float(a.mean()), float(b.mean())))
        n = sum(c[0] for c in cells)
        sa, ua = (sum(c[0] * c[j] for c in cells) / n if n else None for j in (1, 2))
        result.append({'prediction': prediction, 'stable': int((mask & stable).sum()),
                       'unstable': int((mask & ~stable).sum()), 'matched_per_group': n,
                       'stable_accuracy': sa, 'unstable_accuracy': ua,
                       'stable_minus_unstable': sa - ua if n else None})
    return result


def consistency(p, q):
    flip = (p >= .5) != (q >= .5)
    confident = np.maximum(p, 1 - p) >= CONFIDENCE
    both = confident & (np.maximum(q, 1 - q) >= CONFIDENCE)
    nc = int(confident.sum())
    conflict = int((flip & both).sum())
    return {'pairs': len(p), 'flips': int(flip.sum()), 'flip_rate': float(flip.mean()) if len(p) else None,
            'original_confident': nc, 'both_confident': int(both.sum()), 'conflicts': conflict,
            'conflict_rate': conflict / len(p) if len(p) else None,
            'conflict_per_original_confident': conflict / nc if nc else None,
            'mean_absolute_probability_change': float(np.abs(p - q).mean()) if len(p) else None}


def repair_pairs(rows, splits, tokenizer):
    def normalized(code):
        return ' '.join(code.split())

    with REPAIRS.open() as stream:
        records = [json.loads(line) for line in stream]
    pairs = []
    match_fields = ('project', 'commit_id', 'cve', 'file_name')
    for before, after in zip(records[::2], records[1::2], strict=True):
        if (before['target'], after['target']) == (1, 0) and all(
                before[k] and before[k] == after[k] for k in match_fields):
            pairs.append((before, after))
    # Filter both sides against the whole development split, including unlabeled rows.
    known_code = {normalized(r['func']) for pair in pairs for r in pair}
    development = [rows[i] for part in ('train', 'valid') for i in splits[part]]
    overlap = {x for row in development if (x := normalized(row.code)) in known_code}
    commits = {row.commit.lower() for row in development if row.commit}
    cves = {c.upper() for row in development for c in row.cves}
    clean = [(a, b) for a, b in pairs if a['commit_id'].lower() not in commits and a['cve'].upper() not in cves
             and all(normalized(r['func']) not in overlap for r in (a, b))]
    raw = encode(tokenizer, [r['func'] for pair in clean for r in pair])
    tokens = []
    truncated = 0
    for a, b in zip(raw[::2], raw[1::2], strict=True):
        before, after = input_prefix(a), input_prefix(b)
        if before != after:
            tokens.extend((before, after))
            truncated += max(len(a), len(b)) > 512
    audit = {'input_pairs': len(records) // 2, 'metadata_matched': len(pairs),
             'without_known_development_overlap': len(clean), 'input_distinct': len(tokens) // 2,
             'truncated': truncated}
    return tokens, audit


def infer(model, tokenizer, inputs, cfg, device):
    if not len(inputs):
        return np.array([])
    return predict(model, tokenizer, inputs, list(range(len(inputs))), cfg['eval_batch_size'], device, cfg['bf16'])


def historical(cfg, dataset, seed):
    rec = {'teacher': cfg['checkpoint'], 'supervised_predictions': str(cfg['supervised_from']),
           'supervised_paired_available': False, 'standard_paired_available': False}
    if seed == 42:
        rec['standard_predictions'] = str(DENSITY / f'{dataset}_seed42' / 'standard_predictions.csv')
    elif dataset != 'diversevul':
        rec['standard_predictions'] = str(Path(cfg['supervised_from']).with_name('B_predictions.csv'))
    else:
        rec['standard_predictions'] = None
    return rec


def run(dataset, seeds, device):
    rows, splits = dataset_rows(dataset)
    cohort = DENSITY / f'{dataset}_seed42'
    with np.load(cohort / 'embeddings.npz') as cached:
        clean = set(cached['source_row'].tolist())
    test = sampled_indices((i for i in splits['test'] if rows[i].source_row in clean), 4000)
    tokenizer = repair = None
    test_cache = {}
    for seed in seeds:
        out, cfg, _, archived = case_data(dataset, seed, rows, splits, OUTPUT)
        complete = out / 'completed.json'
        prior = json.loads(complete.read_text()) if complete.is_file() else {}
        available = set(prior.get('views', ('whitespace', 'comments'))) if prior.get('protocol') == PROTOCOL else set()
        pending = tuple(view for view in VIEWS if view not in available)
        if not pending:
            continue
        cfg['bf16'] = device.type == 'cuda' and torch.cuda.is_bf16_supported()
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(cfg['model'], local_files_only=True)
        if pending not in test_cache:
            test_cache[pending] = make_pairs(tokenizer, rows, test, pending)
        unlabeled = sampled_indices((i for i in archived if rows[i].source_row in clean), 6000)
        model = AutoModelForSequenceClassification.from_pretrained(cfg['checkpoint'], local_files_only=True).to(device)
        measurements, audits, quality = (
            [r for r in read_csv(out / f'{metric}.csv') if r['transform'] in available] if available else []
            for metric in ('consistency', 'transform_audit', 'matched_accuracy')
        )
        for split, ids, prepared in (('unlabeled', unlabeled, make_pairs(tokenizer, rows, unlabeled, pending)),
                                     ('test', test, test_cache[pending])):
            inputs, pairs, counts = prepared
            eligible = sorted({j for v in pairs.values() for pair in v for j in pair[:2]})
            values = np.full(len(inputs), np.nan)
            if eligible:
                values[eligible] = predict(model, tokenizer, inputs, eligible, cfg['eval_batch_size'], device, cfg['bf16'])
            audits.extend({'split': split, **row} for row in counts)
            for view, selected in pairs.items():
                for scope in ('all', 'untruncated'):
                    subset = [row for row in selected if scope == 'all' or max(row[2:]) <= 512]
                    original = np.asarray([o for o, _, _, _ in subset], dtype=int)
                    changed = np.asarray([v for _, v, _, _ in subset], dtype=int)
                    p, q = values[original], values[changed]
                    measurements.append({'split': split, 'transform': view, 'scope': scope, **consistency(p, q)})
                    if split == 'unlabeled':
                        label = np.array([rows[ids[j]].label for j in original], dtype=int)
                        quality.extend({'transform': view, 'scope': scope, **r} for r in matched_accuracy(p, q, label))
        if not available or not (out / 'repairs.json').is_file():
            if repair is None:
                repair = repair_pairs(rows, splits, tokenizer)
            pair_tokens, pair_audit = repair
            pair_p = infer(model, tokenizer, pair_tokens, cfg, device)
            before, after = pair_p[::2], pair_p[1::2]
            write_json(out / 'repairs.json', {**pair_audit, 'strict_order': float((before > after).mean()) if len(before) else None,
                                             'both_correct': float(((before >= .5) & (after < .5)).mean()) if len(before) else None,
                                             'mean_drop': float((before - after).mean()) if len(before) else None})
        save(out, 'transform_audit', audits)
        save(out, 'consistency', measurements)
        save(out, 'matched_accuracy', quality)
        write_json(complete, {'dataset': dataset, 'seed': seed, 'protocol': PROTOCOL,
                              'views': list(VIEWS), **historical(cfg, dataset, seed)})
        print(dataset, seed, 'paired teacher predictions saved', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate fixed C/C++ normalizations on saved teachers')
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--seed', nargs='+', type=int, choices=SEEDS, default=[42])
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    run(args.dataset, args.seed, torch.device(args.device))
