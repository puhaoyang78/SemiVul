import argparse
import json
import shlex
import sys
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForSequenceClassification

from scripts.run_event_training import event_splits
from scripts.run_icvul import CODEBERT, read_csv, write_csv, write_json
from scripts.run_motivation import score
from scripts.run_review import DIVERSE_BATCH, DIVERSE_TEACHER_PASSES
from src.cwe import CWEClassifier, type_supervision
from src.data import describe, initial_labels
from src.evaluation import CLASSIFICATION_METRICS
from src.events import DIVERSEVUL, BIGVUL, DIVERSE_METADATA, DIVERSE_SPLIT, diverse_split, load_event_data
from src.model import predict, tokenize, train
from src.selection import select_pseudo_labels


METHODS = ('binary', 'binary_cwe', 'cwe_specific')
CAPS = {0: 5000, 1: 1000}
MIN_SUPPORT = 20
CWE_WEIGHT = .5


def summarize_data(rows, ids):
    positives = [rows[i] for i in ids if rows[i].label]
    return {**describe(rows, ids), 'missing_commit': sum(not rows[i].commit for i in ids),
            'missing_cve': sum(not rows[i].cves for i in ids),
            'positive_multilabel': sum(len(row.cwes) > 1 for row in positives),
            'positive_cwe_counts': dict(Counter(cwe for row in positives for cwe in row.cwes).most_common())}


def data(dataset):
    if dataset == 'diversevul':
        rows, splits = diverse_split()
        audited, report = event_splits(rows, dataset)
        if audited != splits:
            raise ValueError('The saved DiverseVul split differs from the audited event split')
        report.update({'source': str(DIVERSEVUL), 'commit_metadata': str(DIVERSE_METADATA),
                       'saved_split': str(DIVERSE_SPLIT / 'splits.csv')})
    else:
        rows, raw = load_event_data(dataset)
        splits, report = event_splits(rows, dataset)
        report.update(raw, source=str(BIGVUL))
    return rows, splits, {**report, 'before_deduplication': summarize_data(rows, range(len(rows)))}


def prior_binary(rows, labeled, pool, config):
    prior = Path(f'results/review_runs/diversevul_seed{config["seed"]}')
    if not (prior / 'teacher_pool.csv').is_file():
        return None, None
    saved = json.loads((prior / 'training_config.json').read_text())
    fields = ('seed', 'model', 'max_length', 'batch_size', 'learning_rate', 'weight_decay',
              'binary_bce', 'bf16', 'torch', 'transformers')
    if (any(saved[field] != config[field] for field in fields) or saved['teacher_steps'] != config['steps']
            or saved['teacher_warmup_steps'] != config['warmup_steps']
            or Path(saved['split_file']) != DIVERSE_SPLIT / 'splits.csv'):
        raise ValueError('The saved DiverseVul teacher has a different training protocol')
    expected = {rows[i].source_row: y for i, y in labeled.items()}
    observed = {int(r['source_row']): int(r['label']) for r in read_csv(prior / 'labeled.csv')}
    if expected != observed:
        raise ValueError('The saved DiverseVul teacher used different labels')
    return prior / 'teacher_BCE', load_pool(prior / 'teacher_pool.csv', rows, pool)


def load_pool(path, rows, pool):
    records = read_csv(path)
    probabilities = {int(row['source_row']): float(row['probability']) for row in records}
    if len(records) != len(probabilities) or probabilities.keys() != {rows[i].source_row for i in pool}:
        raise ValueError(f'{path} does not cover the exact unlabeled pool')
    return np.asarray([probabilities[rows[i].source_row] for i in pool])


def model_result(name, cls, options, train_targets, pseudo, checkpoint, context):
    rows, splits, labeled, tokenizer, inputs, config, device, out = context
    result_path = out / f'{name}.json'
    if result_path.is_file() and (out / f'{name}_predictions.csv').is_file():
        if not checkpoint.is_dir():
            raise FileNotFoundError(checkpoint)
        return None, json.loads(result_path.read_text())
    if checkpoint.is_dir():
        model = cls.from_pretrained(checkpoint, local_files_only=True).to(device)
    else:
        model = train(config['model'], tokenizer, inputs, labeled, config, device, name,
                      pseudo_labels=pseudo, model_class=cls, model_options=options, cwe_targets=train_targets)
        temporary = out / f'.{name}_saving'
        model.save_pretrained(temporary)
        temporary.replace(checkpoint)
    metrics = score(model, tokenizer, inputs, rows, splits, config, device, out, name)
    return model, metrics


def pseudo_quality(rows, pool, scores, candidates, selected, seed):
    truth = np.asarray([rows[i].label for i in pool], dtype=bool)
    order = np.random.default_rng(seed).permutation(len(pool))
    order = order[np.argsort(-scores[order], kind='stable')]
    cumulative = np.cumsum(truth[order])
    precision = cumulative / np.arange(1, len(order) + 1)
    references = {}
    for target in (.5, .7, .9):
        feasible = np.flatnonzero(precision >= target)
        index = int(feasible[-1]) if len(feasible) else -1
        references[str(target)] = {'count': index + 1, 'recall': float(cumulative[index] / truth.sum()) if index >= 0 else 0.}
    same_size = {k: float(precision[k - 1]) for k in (100, 500, 1000, 2000) if k <= len(order)}
    totals = Counter(cwe for i in pool if rows[i].label for cwe in (rows[i].cwes or ('Unknown',)))

    def positive_stats(ids):
        by_type = defaultdict(Counter)
        true_count = sum(rows[i].label for i in ids)
        for i in ids:
            label = rows[i].label
            for cwe in rows[i].cwes or ('Unknown',):
                by_type[cwe]['true_positive' if label else 'false_positive'] += 1
        by_cwe = {}
        for cwe in sorted(totals.keys() | by_type.keys()):
            tp = by_type[cwe]['true_positive']
            fp = by_type[cwe]['false_positive']
            by_cwe[cwe] = {'pool_positives': totals[cwe], 'true_positive': tp, 'false_positive': fp,
                           'precision_in_reference_group': tp / (tp + fp) if tp + fp else None,
                           'recall': tp / totals[cwe] if totals[cwe] else None}
        return {'count': len(ids), 'correct': true_count, 'precision': true_count / len(ids) if ids else None,
                'recall': float(true_count / truth.sum()), 'by_cwe': by_cwe}

    return {'predicted_positive': positive_stats([i for i, (label, _) in candidates.items() if label]),
            'selected_positive': positive_stats([i for i, label in selected.items() if label]),
            'selected_negative_accuracy': (sum(rows[i].label == 0 for i, label in selected.items() if not label)
                                           / sum(not label for label in selected.values())) if 0 in selected.values() else None,
            'precision_at_top_k': same_size, 'max_recall_at_reference_precision': references}


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    print(f'{args.dataset}: reading source data', flush=True)
    rows, splits, summary = data(args.dataset)
    labeled = initial_labels(rows, splits['train'], args.percent / 100, args.seed)
    pool = [i for i in splits['train'] if i not in labeled]
    heads, type_counts, targets = type_supervision(rows, labeled, MIN_SUPPORT)
    steps = ceil(DIVERSE_TEACHER_PASSES * len(labeled) / DIVERSE_BATCH)
    config = {'dataset': args.dataset, 'seed': args.seed, 'labeled_percent': args.percent,
              'model': str(CODEBERT), 'max_length': 512, 'batch_size': DIVERSE_BATCH, 'eval_batch_size': 128,
              'steps': steps, 'warmup_steps': round(steps * .1), 'learning_rate': 2e-5, 'weight_decay': .01,
              'bf16': torch.cuda.is_bf16_supported(), 'binary_bce': True, 'heads': heads, 'cwe_weight': CWE_WEIGHT,
              'min_support': MIN_SUPPORT, 'pseudo_caps': {str(y): n for y, n in CAPS.items()},
              'torch': torch.__version__, 'transformers': transformers.__version__,
              'command': shlex.join([sys.executable, '-m', 'scripts.run_cwe', *sys.argv[1:]])}
    config_path = out / 'config.json'
    if config_path.is_file() and json.loads(config_path.read_text()) != config:
        raise ValueError(f'{out} contains a different training configuration')
    write_json(config_path, config)
    summary.update({name: summarize_data(rows, ids) for name, ids in splits.items()})
    summary.update(initial=summarize_data(rows, labeled), pool=summarize_data(rows, pool),
                   initial_cwe_counts=dict(type_counts))
    write_json(out / 'data_summary.json', summary)
    write_csv(out / 'splits.csv', ('source_row', 'split', 'initially_labeled', 'label', 'project', 'commit', 'cves', 'cwes'),
              ((rows[i].source_row, name, int(i in labeled), rows[i].label, rows[i].project, rows[i].commit,
                '|'.join(rows[i].cves), '|'.join(rows[i].cwes)) for name, ids in splits.items() for i in ids))
    print(f'{args.dataset}: initial {dict(Counter(labeled.values()))}, pool={len(pool)}, '
          f'heads={heads}, steps={steps}', flush=True)
    tokenizer, inputs = tokenize(rows, CODEBERT, config['max_length'])
    context = rows, splits, labeled, tokenizer, inputs, config, device, out
    teacher_results, probabilities, candidates = {}, {}, {}
    for method in METHODS:
        cls = AutoModelForSequenceClassification if method == 'binary' else CWEClassifier
        specific = method == 'cwe_specific'
        options = None if method == 'binary' else {'num_labels': len(heads) + (0 if specific else 2),
                                                    'cwe_specific': specific, 'cwe_weight': CWE_WEIGHT}
        name = f'teacher_{method}'
        checkpoint = out / name
        cached_scores = None
        if args.dataset == 'diversevul' and args.percent == 10 and method == 'binary':
            cached_checkpoint, cached_scores = prior_binary(rows, labeled, pool, config)
            if cached_checkpoint is not None:
                checkpoint = cached_checkpoint
                write_json(out / 'binary_teacher_source.json', {'checkpoint': str(checkpoint),
                                                                'pool': str(checkpoint.parent / 'teacher_pool.csv')})
        model, metrics = model_result(name, cls, options, None if method == 'binary' else targets, None, checkpoint, context)
        pool_path = out / f'{name}_pool.csv'
        if pool_path.is_file():
            scores = load_pool(pool_path, rows, pool)
        else:
            if cached_scores is None:
                if model is None:
                    model = cls.from_pretrained(checkpoint, local_files_only=True).to(device)
                scores = predict(model, tokenizer, inputs, pool, config['eval_batch_size'], device, config['bf16'])
            else:
                scores = cached_scores
            write_csv(pool_path, ('source_row', 'probability'),
                      ((rows[i].source_row, p) for i, p in zip(pool, scores, strict=True)))
        del model
        teacher_results[method] = metrics
        probabilities[method] = scores
        yhat = scores >= metrics['threshold']
        candidates[method] = {i: (int(y), float(p if y else 1 - p)) for i, y, p in zip(pool, yhat, scores, strict=True)}

    available = {name: Counter(y for y, _ in items.values()) for name, items in candidates.items()}
    quotas = {y: min(cap, *(counts[y] for counts in available.values())) for y, cap in CAPS.items()}
    print(f'{args.dataset}: available {available}, shared quotas {quotas}', flush=True)
    selections = {name: select_pseudo_labels(candidates[name], quotas, args.seed, confidence=True) for name in METHODS}
    student_results = {}
    for name, selected in selections.items():
        model_name = f'student_{name}'
        scores = dict(zip(pool, probabilities[name], strict=True))
        write_csv(out / f'{model_name}_pseudo.csv', ('source_row', 'pseudo_label', 'probability'),
                  ((rows[i].source_row, y, scores[i]) for i, y in selected.items()))
        if selected:
            model, result = model_result(model_name, AutoModelForSequenceClassification, None, None, selected,
                                         out / model_name, context)
            student_results[name] = result
            del model

    pseudo_results = {name: pseudo_quality(rows, pool, probabilities[name], candidates[name], selections[name], args.seed)
                      for name in METHODS}
    baseline = teacher_results['binary']['test']
    binary_student = student_results.get('binary', teacher_results['binary'])['test']
    write_json(out / 'summary.json', {'teachers': teacher_results, 'students': student_results,
                                     'candidate_counts': available, 'quotas': quotas, 'pseudo_quality': pseudo_results,
                                     'student_gain_over_supervised': {
                                         name: {m: result['test'][m] - baseline[m] for m in CLASSIFICATION_METRICS}
                                         for name, result in student_results.items()},
                                     'student_gain_over_binary_pseudo': {
                                         name: {m: result['test'][m] - binary_student[m] for m in CLASSIFICATION_METRICS}
                                         for name, result in student_results.items()}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CWE supervision and semi-supervised binary classification')
    parser.add_argument('dataset', choices=('diversevul', 'bigvul'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--percent', default=10, choices=(10, 30), type=int)
    run(parser.parse_args())
