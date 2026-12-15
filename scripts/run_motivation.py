import argparse
import csv
import json
import platform
import shlex
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
import torch
import transformers
from transformers import AutoModel, AutoModelForSequenceClassification

from scripts.run_icvul import CODEBERT, write_csv, write_json
from src.data import ICVUL, REVEAL, load_icvul, load_reveal, nested_labels, split_icvul, split_reveal
from src.evaluation import CLASSIFICATION_METRICS, evaluate, evaluate_valid_test, label_metrics
from src.model import embed, predict, tokenize, train
from src.selection import select_pseudo_labels


PROPORTIONS = (5, 10, 30, 100)
SEED = 42
BATCH_SIZE = 16
EVAL_BATCH = 64


def load_dataset(name):
    if name == 'icvul':
        rows, _ = load_icvul(ICVUL)
        return rows, split_icvul(rows, SEED)
    rows = load_reveal(REVEAL)
    return rows, split_reveal(rows, SEED)


def representation_subset(rows, inputs, splits):
    # Catch identical model inputs as well as text duplicates (including exact
    # copies whose only visible differences are beyond the token budget).
    keys = [(' '.join(row.code.split()), tuple(tokens)) for row, tokens in zip(rows, inputs, strict=True)]
    other = splits['train'] + splits['test']
    outside_text = {keys[i][0] for i in other}
    outside_tokens = {keys[i][1] for i in other}
    counts_text = Counter(keys[i][0] for i in splits['valid'])
    counts_tokens = Counter(keys[i][1] for i in splits['valid'])
    return [i for i in splits['valid'] if keys[i][0] not in outside_text and keys[i][1] not in outside_tokens
            and counts_text[keys[i][0]] == counts_tokens[keys[i][1]] == 1]


def score(model, tokenizer, inputs, rows, splits, config, device, out, name, *, cls_features=None):
    valid, test = splits['valid'], splits['test']
    scores = predict(model, tokenizer, inputs, valid + test, config.get('eval_batch_size', EVAL_BATCH), device,
                     config['bf16'], cls_features=cls_features)
    result = evaluate_valid_test(rows, valid, test, scores)
    write_csv(out / f'{name}_predictions.csv', ('split', 'source_row', 'label', 'probability'),
              ((split, rows[i].source_row, rows[i].label, p)
               for split, ids, probabilities in (('valid', valid, scores[:len(valid)]), ('test', test, scores[len(valid):]))
               for i, p in zip(ids, probabilities, strict=True)))
    write_json(out / f'{name}.json', result)
    print(name, result['valid']['roc_auc'], result['test']['mcc'], flush=True)
    return result


def confidence_data(model, tokenizer, inputs, rows, pool, threshold, quotas, config, device, out, name):
    scores = predict(model, tokenizer, inputs, pool, EVAL_BATCH, device, config['bf16'])
    predicted = (scores >= threshold).astype(int)
    decisions = {i: (int(y), float(p if y else 1 - p)) for i, y, p in zip(pool, predicted, scores, strict=True)}
    available = Counter(predicted.tolist())
    pool_metrics = evaluate([rows[i].label for i in pool], scores, threshold)
    report = {'pool_metrics': pool_metrics, 'available': dict(available), 'quotas': dict(quotas)}
    if any(available[label] < quota for label, quota in quotas.items()):
        write_json(out / f'{name}_pseudo.json', {**report, 'status': 'insufficient_predictions'})
        print(f'{name}: class quota infeasible ({dict(available)} available, {dict(quotas)} required)', flush=True)
        return None
    selected = select_pseudo_labels(decisions, quotas, config['seed'], confidence=True)
    selected_metrics = label_metrics([rows[i].label for i in selected], list(selected.values()))
    report['selected_metrics'] = selected_metrics
    report['pool_positive_recall'] = selected_metrics['confusion_matrix'][1][1] / sum(rows[i].label for i in pool)
    by_id = dict(zip(pool, scores, strict=True))
    write_csv(out / f'{name}_pseudo.csv', ('source_row', 'pseudo_label', 'probability', 'gold_label'),
              ((rows[i].source_row, y, by_id[i], rows[i].label) for i, y in selected.items()))
    write_json(out / f'{name}_pseudo.json', {**report, 'status': 'complete'})
    return selected


def archive_vectors(encoder, tokenizer, inputs, sample, config, device, out, name):
    vectors = embed(encoder, tokenizer, inputs, sample, EVAL_BATCH, device, config['bf16'])
    temporary = out / f'.{name}_cls.tmp'
    with temporary.open('wb') as stream:
        np.save(stream, vectors)
    temporary.replace(out / f'{name}_cls.npy')


def recover_selection(out, name, rows, pool, quotas):
    path = out / f'{name}_pseudo.json'
    if not path.is_file():
        return None, False
    data = json.loads(path.read_text())
    if data['status'] == 'insufficient_predictions':
        return None, True
    source = {rows[i].source_row: i for i in pool}
    with (out / f'{name}_pseudo.csv').open(newline='') as stream:
        selected = {source[int(row['source_row'])]: int(row['pseudo_label']) for row in csv.DictReader(stream)}
    if Counter(selected.values()) != quotas:
        raise ValueError(f'{name}: saved pseudo-labels do not meet the fixed quotas')
    return selected, True


def run(args):
    rows, splits = load_dataset(args.dataset)
    labeled = nested_labels(rows, splits['train'], PROPORTIONS, SEED)
    quotas = Counter(labeled[5].values())
    low_steps = (len(labeled[30]) + sum(quotas.values()) + BATCH_SIZE - 1) // BATCH_SIZE
    full_steps = (len(labeled[100]) + BATCH_SIZE - 1) // BATCH_SIZE
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    config = {'seed': SEED, 'dataset': args.dataset, 'model': str(args.model.resolve()), 'max_length': 512,
              'batch_size': BATCH_SIZE, 'eval_batch_size': EVAL_BATCH, 'low_steps': low_steps, 'full_steps': full_steps,
              'bf16': device.type == 'cuda' and torch.cuda.is_bf16_supported(), 'learning_rate': 2e-5,
              'weight_decay': 0.01, 'quotas': dict(quotas), 'device': str(device),
              'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
              'python': platform.python_version(), 'torch': torch.__version__, 'transformers': transformers.__version__,
              'scikit_learn': sklearn.__version__, 'numpy': np.__version__,
              'command': shlex.join([sys.executable, '-m', 'scripts.run_motivation', *sys.argv[1:]])}
    out = args.output
    if not (args.stages or args.resume):
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / 'config.json', config)
        write_csv(out / 'splits.csv', ('source_row', 'split', 'project', 'label', 'first_visible_percent'),
                  ((rows[i].source_row, split, rows[i].project, rows[i].label,
                    next((percent for percent in PROPORTIONS if i in labeled[percent]), ''))
                   for split, ids in splits.items() for i in ids))
    print(args.dataset, 'rows', {k: len(v) for k, v in splits.items()}, 'quotas', quotas, 'steps', low_steps, full_steps,
          flush=True)
    tokenizer, inputs = tokenize(rows, args.model, 512)
    sample = representation_subset(rows, inputs, splits)
    if args.stages or args.resume:
        source = json.loads((out / 'config.json').read_text())
        for field in ('dataset', 'model', 'quotas', 'low_steps', 'full_steps', 'bf16', 'batch_size', 'seed'):
            if source[field] != json.loads(json.dumps(config[field])):
                raise ValueError(f'Checkpoint run disagrees on {field}')
        with (out / 'representation_rows.csv').open(newline='') as stream:
            saved_rows = [int(row['source_row']) for row in csv.DictReader(stream)]
        if saved_rows != [rows[i].source_row for i in sample]:
            raise ValueError('Representation validation rows differ from the original run')
    else:
        write_csv(out / 'representation_rows.csv', ('source_row', 'project', 'label', 'commit', 'cves', 'source_group'),
                  ((rows[i].source_row, rows[i].project, rows[i].label, rows[i].commit, '|'.join(rows[i].cves),
                    rows[i].source_group) for i in sample))
        if 5 in args.percent:
            encoder = AutoModel.from_pretrained(args.model, local_files_only=True, add_pooling_layer=False).to(device)
            archive_vectors(encoder, tokenizer, inputs, sample, config, device, out, 'pretrained')
            del encoder

    for percent in (10,) if args.stages else args.percent:
        initial = labeled[percent]
        pool = [i for i in splits['train'] if i not in initial]
        steps = full_steps if percent == 100 else low_steps
        train_config = {**config, 'steps': steps, 'warmup_steps': round(0.1 * steps)}
        teacher = f'supervised_{percent}'
        stages = {round(fraction * steps): out / f'teacher_10_step{round(fraction * steps):04d}'
                  for fraction in (0.25, 0.5, 0.75)} if percent == 10 else {}
        if args.stages:
            candidates = {folder.name: folder for folder in stages.values()}
        else:
            candidates = {teacher: None}
        for name, checkpoint in candidates.items():
            student = f'student_{percent}' if not args.stages else f'student_{name}'
            if args.resume and (out / f'{student}_delta.json').is_file():
                continue
            teacher_saved = (out / f'{name}_cls.npy').is_file()
            selected, selection_saved = (recover_selection(out, name, rows, pool, quotas)
                                          if args.resume and teacher_saved and percent != 100 else (None, False))
            if args.resume and teacher_saved and (percent == 100 or selection_saved):
                metrics = json.loads((out / f'{name}.json').read_text())
            else:
                if checkpoint is None:
                    model = train(args.model, tokenizer, inputs, initial, train_config, device, teacher, checkpoints=stages)
                else:
                    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device)
                metrics = score(model, tokenizer, inputs, rows, splits, config, device, out, name)
                archive_vectors(model.roberta, tokenizer, inputs, sample, config, device, out, name)
                if percent != 100:
                    selected = confidence_data(model, tokenizer, inputs, rows, pool, metrics['threshold'], quotas,
                                               config, device, out, name)
                del model
            if percent == 100 or selected is None:
                continue
            model = train(args.model, tokenizer, inputs, initial | selected, train_config, device, student)
            result = score(model, tokenizer, inputs, rows, splits, config, device, out, student)
            archive_vectors(model.roberta, tokenizer, inputs, sample, config, device, out, student)
            write_json(out / f'{student}_delta.json', {split: {metric: result[split][metric] - metrics[split][metric]
                                                               for metric in CLASSIFICATION_METRICS}
                                                       for split in ('valid', 'test')})
            del model


def main():
    parser = argparse.ArgumentParser(description='CodeBERT cold-start and representation experiments')
    parser.add_argument('dataset', choices=('icvul', 'reveal'))
    parser.add_argument('--model', type=Path, default=CODEBERT)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--percent', type=int, nargs='+', choices=PROPORTIONS, default=PROPORTIONS)
    parser.add_argument('--stages', action='store_true', help='run the saved 10% teacher checkpoint controls')
    parser.add_argument('--resume', action='store_true', help='reuse completed model and pseudo-label artifacts')
    args = parser.parse_args()
    if len(set(args.percent)) != len(args.percent):
        parser.error('each percent should appear at most once')
    run(args)


if __name__ == '__main__':
    main()
