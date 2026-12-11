import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification

from scripts.run_factorial import SEEDS, dataset_rows
from scripts.run_icvul import read_csv, write_json
from scripts.run_motivation import score
from scripts.run_review import DATASETS, OUTPUT as REVIEWS, candidate_scores
from src.model import embed, tokenize, train


OUTPUT = Path('results/density_runs')
FORMAL = ('standard', 'density_weighted', 'density_diverse')
DIAGNOSTIC = ('dispersed_errors', 'concentrated_errors')


def case_data(dataset, seed, rows, splits, result_root=OUTPUT):
    key = f'{dataset}_seed{seed}'
    archive = REVIEWS / key
    out = result_root / key
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((archive / 'config.json').read_text())
    position = {r.source_row: i for i, r in enumerate(rows)}
    source = archive if dataset == 'diversevul' else REVIEWS.parent / f'factorial_{dataset}' / f'seed{seed}'
    initial = {position[int(r['source_row'])]: int(r['label']) for r in read_csv(source / 'labeled.csv')}
    pool = set(splits['train']) - initial.keys()
    probabilities = candidate_scores(archive, archive, position, pool)
    if probabilities.keys() != pool or not initial.keys() <= set(splits['train']):
        raise ValueError(f'Archived teacher pool or labeled set differs from the training split for {key}')
    if any(rows[i].label != y for i, y in initial.items()):
        raise ValueError(f'Archived initial labels differ for {key}')
    return out, cfg, initial, probabilities


def clean_cohort(rows, inputs, splits):
    ids = sorted(i for split in splits.values() for i in split)
    text = {i: ' '.join(rows[i].code.split()) for i in ids}
    counts = Counter(text.values())
    tokens = {i: tuple(inputs[i]) for i in ids}
    sequences = Counter(tokens.values())
    clean = {i for i in ids if counts[text[i]] == sequences[tokens[i]] == 1}
    audit = {part: {'original': len(members), 'retained': sum(i in clean for i in members),
                    'normalized_code_collisions': sum(counts[text[i]] > 1 for i in members),
                    'truncated_input_collisions': sum(sequences[tokens[i]] > 1 for i in members)}
             for part, members in splits.items()}
    return sorted(clean), audit


def prepare(dataset, seeds, device):
    rows, splits = dataset_rows(dataset)
    tokenizer = inputs = None
    for seed in seeds:
        out, cfg, _, _ = case_data(dataset, seed, rows, splits)
        cache = out / 'embeddings.npz'
        if cache.is_file() and (out / 'cohort.json').is_file():
            continue
        if tokenizer is None:
            print(dataset, 'tokenizing', len(rows), 'functions', flush=True)
            tokenizer, inputs = tokenize(rows, cfg['model'], cfg['max_length'])
            clean, audit = clean_cohort(rows, inputs, splits)
            lengths = [len(inputs[i]) for i in clean]
            print(dataset, 'clean cohort', audit, flush=True)
        bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()
        model = AutoModelForSequenceClassification.from_pretrained(cfg['checkpoint'], local_files_only=True).to(device)
        print(dataset, seed, 'extracting teacher vectors for', len(clean), 'functions', flush=True)
        vectors = embed(model.roberta, tokenizer, inputs, clean, cfg['eval_batch_size'], device, bf16)
        del model
        if not np.isfinite(vectors).all():
            raise ValueError(f'Non-finite embeddings in {out}')
        with (out / '.embeddings.tmp').open('wb') as stream:
            np.savez(stream, source_row=[rows[i].source_row for i in clean],
                     vectors=vectors.astype(np.float16), length=lengths)
        (out / '.embeddings.tmp').replace(cache)
        write_json(out / 'cohort.json', {'checkpoint': cfg['checkpoint'], 'model': cfg['model'],
                                        'max_length': cfg['max_length'], 'bf16': bf16, 'splits': audit})
        print(dataset, seed, 'teacher vectors saved', flush=True)


def continuation(dataset, seeds, device, arms=(*FORMAL, *DIAGNOSTIC)):
    rows, splits = dataset_rows(dataset)
    source = {row.source_row: i for i, row in enumerate(rows)}
    for seed in seeds:
        out, cfg, initial, probabilities = case_data(dataset, seed, rows, splits)
        summary = json.loads((out / 'analysis.json').read_text())
        cfg['bf16'] = device.type == 'cuda' and torch.cuda.is_bf16_supported()
        if cfg['bf16'] != json.loads((out / 'cohort.json').read_text())['bf16']:
            raise ValueError(f'Device precision differs from the prepared experiment in {out}')
        if all((out / f'{arm}.json').is_file() and (out / f'{arm}_predictions.csv').is_file()
               for arm in arms):
            continue
        selected, weights = {}, {}
        with np.load(out / 'embeddings.npz') as saved:
            clean = {source[i] for i in saved['source_row']}
        for arm in (*FORMAL, *DIAGNOSTIC):
            records = read_csv(out / f'{arm}_selection.csv')
            selected[arm] = {source[int(r['source_row'])]: int(r['label']) for r in records}
            if (len(records) != len(selected[arm]) or len(records) != summary['budget']
                    or not selected[arm].keys() <= probabilities.keys() & clean):
                raise ValueError(f'Invalid pseudo-label size or membership in {out}, {arm}')
            if arm in FORMAL and any(y != int(probabilities[i] >= .5)
                                     or max(probabilities[i], 1 - probabilities[i]) < summary['confidence']
                                     for i, y in selected[arm].items()):
                raise ValueError(f'Invalid formal pseudo-label in {out}, {arm}')
            if arm == 'density_weighted':
                weights = {source[int(r['source_row'])]: float(r['weight']) for r in records}
        if (selected['density_weighted'] != selected['standard']
                or Counter(selected['density_diverse'].values()) != Counter(selected['standard'].values())
                or not np.isclose(sum(weights.values()), summary['budget'], atol=1e-8)):
            raise ValueError(f'Formal controls are not matched in {out}')
        left, right = (selected[a] for a in DIAGNOSTIC)
        if (left.keys() != right.keys() or Counter(left.values()) != Counter(right.values())
                or any(rows[i].label != 0 for i in left)
                or summary['noise']['concentrated']['cosine_median_max'] <= summary['noise']['dispersed']['cosine_median_max']):
            raise ValueError(f'Noise controls are not matched or separated in {out}')
        needed = sorted(initial.keys() | set(splits['valid']) | set(splits['test'])
                        | set().union(*(selected[a].keys() for a in arms)))
        tokenizer, tokens = tokenize([rows[i] for i in needed], cfg['model'], cfg['max_length'])
        inputs = dict(zip(needed, tokens, strict=True))
        protocol = {'checkpoint': cfg['checkpoint'], 'steps': cfg['steps'], 'warmup_steps': cfg['warmup_steps'],
                    'batch_size': cfg['batch_size'], 'learning_rate': cfg['learning_rate'], 'bf16': cfg['bf16'],
                    'seed': seed, 'labeled': len(initial), 'methods': [*FORMAL, *DIAGNOSTIC]}
        path = out / 'training.json'
        if path.exists():
            if json.loads(path.read_text()) != protocol:
                raise ValueError(f'Training config changed in {out}')
        else:
            temporary = out / f'.training_{arms[0]}.tmp'
            write_json(temporary, protocol)
            temporary.replace(path)
        for arm in arms:
            if (out / f'{arm}.json').is_file() and (out / f'{arm}_predictions.csv').is_file():
                continue
            model = train(cfg['checkpoint'], tokenizer, inputs, initial, cfg, device, f'{dataset}/{seed}/{arm}',
                          pseudo_labels=selected[arm], pseudo_weights=weights if arm == 'density_weighted' else None)
            score(model, tokenizer, inputs, rows, splits, cfg, device, out, arm)
            del model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare deduplicated teachers for density experiments')
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--seed', nargs='+', type=int, choices=SEEDS, default=[42])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--train', action='store_true', help='continue from the already analyzed, matched cohorts')
    parser.add_argument('--arms', nargs='+', choices=(*FORMAL, *DIAGNOSTIC), default=(*FORMAL, *DIAGNOSTIC))
    args = parser.parse_args()
    if not args.train and args.arms != (*FORMAL, *DIAGNOSTIC):
        parser.error('--arms requires --train')
    device = torch.device(args.device)
    if args.train:
        continuation(args.dataset, args.seed, device, args.arms)
    else:
        prepare(args.dataset, args.seed, device)
