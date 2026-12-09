import argparse
import json
import shlex
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForSequenceClassification

from scripts.run_icvul import CODEBERT, read_csv, write_csv, write_json
from scripts.run_motivation import archive_vectors, confidence_data, recover_selection, representation_subset, score
from src.data import DEVIGN, REVEAL, load_devign, load_reveal, nested_labels, split_devign, split_reveal
from src.events import diverse_split
from src.model import tokenize, train


SEEDS = (42, 1234, 123456)
TEACHERS = {'teacher_BCE': ('A', 'B'), 'teacher_SupCon': ('C', 'D')}


def load_data(dataset, devign_path):
    if dataset == 'reveal':
        rows = load_reveal(REVEAL)
        return rows, split_reveal(rows, 42), len(rows)
    rows, raw_count = load_devign(devign_path)
    return rows, split_devign(rows, 42), raw_count


def dataset_rows(dataset):
    return diverse_split() if dataset == 'diversevul' else load_data(dataset, DEVIGN)[:2]


def split_audit(rows, splits, raw_count, diagnostic):
    code = [' '.join(row.code.split()) for row in rows]
    audit = {'source_rows': raw_count, 'retained_rows': len(rows), 'diagnostic_rows': len(diagnostic),
             'split_labels': {split: dict(Counter(rows[i].label for i in ids)) for split, ids in splits.items()},
             'overlap': {}}
    for left, right in combinations(splits, 2):
        left_ids, right_ids = splits[left], splits[right]
        text_left = {code[i] for i in left_ids}
        result = {'right_rows_with_duplicate_code': sum(code[i] in text_left for i in right_ids)}
        for field in ('commit', 'source_group'):
            values_left = {getattr(rows[i], field) for i in left_ids} - {''}
            values_right = {getattr(rows[i], field) for i in right_ids} - {''}
            result[f'shared_{field}_keys'] = len(values_left & values_right) if values_left and values_right else None
        audit['overlap'][f'{left}_{right}'] = result
    return audit


def completed(out, name, representation=True):
    suffixes = ('.json', '_predictions.csv', '_cls.npy') if representation else ('.json', '_predictions.csv')
    return all((out / f'{name}{suffix}').is_file() for suffix in suffixes)


def run_seed(args, seed, rows, splits, tokenizer, inputs, sample, device, quotas):
    out = args.output / f'seed{seed}'
    out.mkdir(exist_ok=True)
    initial = nested_labels(rows, splits['train'], (5, 10), seed)[10]
    pool = [i for i in splits['train'] if i not in initial]
    config = {'seed': seed, 'batch_size': 16, 'steps': 359, 'warmup_steps': 36, 'learning_rate': 2e-5,
              'weight_decay': 0.01, 'binary_bce': True, 'bf16': device.type == 'cuda' and torch.cuda.is_bf16_supported(),
              'supcon_temperature': 0.07, 'supcon_weight': 0.0}
    provenance = {**config, 'dataset': args.dataset, 'model': str(args.model.resolve()), 'max_length': 512,
                  'eval_batch_size': 64, 'teacher_supcon_weight': 0.10, 'quotas': dict(quotas),
                  'torch': torch.__version__, 'transformers': transformers.__version__}
    if (out / 'config.json').exists():
        if json.loads((out / 'config.json').read_text()) != json.loads(json.dumps(provenance)):
            raise ValueError(f'{out} config does not match the requested run')
    else:
        write_json(out / 'config.json', provenance)
    labeled = [(rows[i].source_row, label) for i, label in initial.items()]
    labeled_path = out / 'labeled.csv'
    if labeled_path.exists():
        recorded = [(int(r['source_row']), int(r['label'])) for r in read_csv(labeled_path)]
        if recorded != labeled:
            raise ValueError(f'{out} recorded 10% labels differ from the requested run')
    else:
        write_csv(labeled_path, ('source_row', 'label'), labeled)
    print(args.dataset, seed, 'real', dict(Counter(initial.values())), 'pseudo', dict(quotas), flush=True)

    for teacher, (supervised, augmented) in TEACHERS.items():
        if args.bce_reference and teacher != 'teacher_BCE':
            continue
        checkpoint = out / teacher
        if not checkpoint.is_dir():
            weight = provenance['teacher_supcon_weight'] if teacher == 'teacher_SupCon' else 0.0
            model = train(args.model, tokenizer, inputs, initial, {**config, 'supcon_weight': weight},
                          device, f'{seed}/{teacher}')
            temporary = checkpoint.with_name(f'.{teacher}_saving')
            model.save_pretrained(temporary)
            temporary.replace(checkpoint)
            del model
        if not completed(out, teacher, not args.bce_reference):
            model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device)
            score(model, tokenizer, inputs, rows, splits, config, device, out, teacher)
            if not args.bce_reference:
                archive_vectors(model.roberta, tokenizer, inputs, sample, config, device, out, teacher)
            del model
        arms = {supervised: initial}
        if not args.bce_reference:
            selected, saved = recover_selection(out, teacher, rows, pool, quotas)
            if not saved:
                model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device)
                threshold = json.loads((out / f'{teacher}.json').read_text())['threshold']
                selected = confidence_data(model, tokenizer, inputs, rows, pool, threshold, quotas, config, device, out, teacher)
                del model
            if selected is not None:
                arms[augmented] = initial | selected
        for arm, labels in arms.items():
            if completed(out, arm, not args.bce_reference):
                continue
            model = train(checkpoint, tokenizer, inputs, labels, config, device, f'{seed}/{arm}')
            score(model, tokenizer, inputs, rows, splits, config, device, out, arm)
            if not args.bce_reference:
                archive_vectors(model.roberta, tokenizer, inputs, sample, config, device, out, arm)
            del model


def main():
    parser = argparse.ArgumentParser(description='Two-stage BCE and SupCon factorial motivation experiment')
    parser.add_argument('dataset', choices=('reveal', 'devign'))
    parser.add_argument('--seed', nargs='+', type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument('--model', type=Path, default=CODEBERT)
    parser.add_argument('--devign', type=Path, default=DEVIGN)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--bce-reference', action='store_true', help='prepare only the BCE teacher and matched supervised reference')
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    args.output.mkdir(parents=True, exist_ok=True)
    rows, splits, raw_count = load_data(args.dataset, args.devign)
    args_record = {'dataset': args.dataset, 'source': str(args.devign if args.dataset == 'devign' else REVEAL),
                   'split_seed': 42, 'command': shlex.join([sys.executable, '-m', 'scripts.run_factorial', *sys.argv[1:]])}
    run_path = args.output / 'run.json'
    if run_path.exists():
        recorded = json.loads(run_path.read_text())
        if any(recorded[key] != args_record[key] for key in ('dataset', 'source', 'split_seed')):
            raise ValueError(f'{args.output} split provenance does not match the requested run')
    else:
        write_json(run_path, args_record)
    tokenizer, inputs = tokenize(rows, args.model, 512)
    sample = [] if args.bce_reference else representation_subset(rows, inputs, splits)
    meta = split_audit(rows, splits, raw_count, sample)
    if args.dataset == 'devign' and any(audit['right_rows_with_duplicate_code'] or audit['shared_commit_keys']
                                        for audit in meta['overlap'].values()):
        raise ValueError('Devign split contains repeated code or shared commits')
    write_json(args.output / 'split_audit.json', meta)
    write_csv(args.output / 'splits.csv', ('source_row', 'split', 'project', 'commit', 'label'),
              ((rows[i].source_row, part, rows[i].project, rows[i].commit, rows[i].label)
               for part, indices in splits.items() for i in indices))
    if not args.bce_reference:
        write_csv(args.output / 'representation_rows.csv', ('source_row', 'project', 'label', 'commit', 'cves', 'source_group'),
                  ((rows[i].source_row, rows[i].project, rows[i].label, rows[i].commit, '|'.join(rows[i].cves),
                    rows[i].source_group) for i in sample))
    quotas = Counter({label: round(0.05 * n) for label, n in Counter(rows[i].label for i in splits['train']).items()})
    for seed in args.seed:
        run_seed(args, seed, rows, splits, tokenizer, inputs, sample, device, quotas)


if __name__ == '__main__':
    main()
