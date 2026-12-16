import argparse
import csv
import json
import platform
import shlex
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import sklearn
import torch
import transformers

from src.data import ICVUL, describe, initial_labels, load_icvul, split_icvul
from src.evaluation import METRICS, coverage, evaluate_valid_test, pseudo_summary, test_cwe_recall
from src.model import predict, tokenize, train
from src.selection import select_oracles, select_pseudo_labels


CODEBERT = Path('/home/PublicData/PHY-data/resource/codebert-base')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, header, rows, *, lineterminator='\r\n'):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, lineterminator=lineterminator)
        writer.writerow(header)
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def score_splits(model, tokenizer, inputs, rows, valid, test, config, device, out, name, initial_cwes):
    scores = predict(model, tokenizer, inputs, valid + test, config['eval_batch_size'], device, config['bf16'])
    result = evaluate_valid_test(rows, valid, test, scores)
    threshold = result['threshold']
    predictions = scores >= threshold
    write_csv(out / f'{name}_predictions.csv', ('split', 'source_row', 'label', 'p_vulnerable', 'prediction'),
              (('valid' if j < len(valid) else 'test', rows[i].source_row, rows[i].label, scores[j], int(predictions[j]))
               for j, i in enumerate(valid + test)))
    result['test_cwe_recall'] = test_cwe_recall(rows, test, scores[len(valid):], threshold, initial_cwes)
    print(f'{name} test {result["test"]}', flush=True)
    return result


def run(args):
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Use a CUDA-enabled environment or pass --device cpu explicitly.')
    seed, labeled_fraction = 42, 0.05
    rows, raw_summary = load_icvul(args.data)
    splits = split_icvul(rows, seed)
    initial = initial_labels(rows, splits['train'], labeled_fraction, seed)
    unlabelled = [i for i in splits['train'] if i not in initial]
    quotas = Counter(initial.values())
    steps = (6 * len(initial) + args.batch_size - 1) // args.batch_size
    config = {'seed': seed, 'labeled_fraction': labeled_fraction, 'max_length': 512,
              'batch_size': args.batch_size, 'eval_batch_size': args.eval_batch_size, 'steps': steps,
              'warmup_steps': round(steps * 0.1), 'learning_rate': 2e-5, 'weight_decay': 0.01,
              'augmentation_quotas': dict(quotas), 'bf16': device.type == 'cuda' and torch.cuda.is_bf16_supported(),
              'data': str(args.data.resolve()), 'model': str(args.model.resolve()), 'device': str(device),
              'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None, 'cuda': torch.version.cuda,
              'python': platform.python_version(), 'torch': torch.__version__, 'transformers': transformers.__version__,
              'numpy': np.__version__, 'scikit_learn': sklearn.__version__,
              'command': shlex.join([sys.executable, '-m', 'scripts.run_icvul', *sys.argv[1:]])}
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'config.json', config)
    write_csv(out / 'splits.csv', ('source_row', 'split', 'initially_labeled', 'project', 'commit'),
              ((rows[i].source_row, name, int(i in initial), rows[i].project, rows[i].commit)
               for name, indices in splits.items() for i in indices))
    summary = {**raw_summary, 'splits': {name: describe(rows, ids) for name, ids in splits.items()},
               'initial': describe(rows, initial), 'unlabeled': describe(rows, unlabelled)}
    for field in ('project', 'commit', 'cves'):
        identifiers = {name: {value for i in ids for value in (rows[i].cves if field == 'cves' else (getattr(rows[i], field),))}
                       for name, ids in splits.items()}
        summary[f'{field}_overlap'] = {f'{left}_{right}': len(identifiers[left] & identifiers[right])
                                       for left, right in combinations(identifiers, 2)}
    write_json(out / 'data_summary.json', summary)
    print(f'ICVul initial={dict(quotas)} steps={steps} device={device}', flush=True)

    initial_cwes = Counter(cwe for i, label in initial.items() if label == 1 for cwe in rows[i].cwes)
    tokenizer, inputs = tokenize(rows, args.model, config['max_length'])
    valid, test = splits['valid'], splits['test']
    model = train(args.model, tokenizer, inputs, initial, config, device, 'supervised')
    supervised = score_splits(model, tokenizer, inputs, rows, valid, test, config, device, out, 'supervised', initial_cwes)
    write_json(out / 'supervised.json', supervised)
    pool_scores = predict(model, tokenizer, inputs, unlabelled, config['eval_batch_size'], device, config['bf16'])
    del model

    predicted = (pool_scores >= supervised['threshold']).astype(int)
    probability_by_id = dict(zip(unlabelled, pool_scores, strict=True))
    predictions = {i: (int(label), float(score if label else 1 - score))
                   for i, label, score in zip(unlabelled, predicted, pool_scores, strict=True)}
    random_selection = select_pseudo_labels(predictions, quotas, seed)
    confidence = select_pseudo_labels(predictions, quotas, seed, confidence=True)
    oracle_correct, oracle_diverse = select_oracles(predictions, rows, initial, quotas, seed)
    selections = {'random': random_selection, 'confidence': confidence, 'oracle_correct': oracle_correct,
                  'oracle_diverse': oracle_diverse}
    write_csv(out / 'pseudo_labels.csv', ('method', 'source_row', 'pseudo_label', 'p_vulnerable', 'gold_label', 'gold_cwes'),
              ((name, rows[i].source_row, label, probability_by_id[i], rows[i].label, '|'.join(rows[i].cwes))
               for name, selection in selections.items() for i, label in selection.items()))
    pool_correct_positives = [i for i in unlabelled if predictions[i][0] == rows[i].label == 1]
    pseudo = {name: pseudo_summary(rows, selection, initial_cwes) for name, selection in selections.items()}
    write_json(out / 'pseudo_summary.json', {'methods': pseudo, 'initial_cwe_counts': dict(sorted(initial_cwes.items())),
               'all_teacher_predictions': pseudo_summary(rows, {i: p[0] for i, p in predictions.items()}, initial_cwes),
               'teacher_correct_positive_pool': coverage(rows, pool_correct_positives, initial_cwes)})

    results = {'supervised': supervised}
    for name, selected in selections.items():
        model = train(args.model, tokenizer, inputs, initial | selected, config, device, name)
        results[name] = score_splits(model, tokenizer, inputs, rows, valid, test, config, device, out, name, initial_cwes)
        write_json(out / f'{name}.json', results[name])
        del model
    write_csv(out / 'test_metrics.csv', ('method', *METRICS),
              ((name, *(result['test'][metric] for metric in METRICS)) for name, result in results.items()))


def main():
    parser = argparse.ArgumentParser(description='Run the five controlled ICVul motivation experiments')
    parser.add_argument('--data', type=Path, default=ICVUL)
    parser.add_argument('--model', type=Path, default=CODEBERT)
    parser.add_argument('--output', type=Path, default=Path('results/icvul_seed42'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--eval-batch-size', type=int, default=64)
    args = parser.parse_args()
    if min(args.batch_size, args.eval_batch_size) < 1:
        parser.error('batch sizes must be positive')
    run(args)


if __name__ == '__main__':
    main()
