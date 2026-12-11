import argparse
import json
from collections import Counter
from math import ceil
from pathlib import Path
from random import Random

import torch
import transformers
from transformers import AutoModelForSequenceClassification

from scripts.run_factorial import SEEDS, load_data
from scripts.run_icvul import CODEBERT, read_csv, write_csv, write_json
from scripts.run_motivation import score
from scripts.run_polarity import DATASETS as PRIOR_DATASETS, PRIOR
from src.data import DEVIGN, initial_labels
from src.evaluation import evaluate, label_metrics, validation_threshold
from src.events import DIVERSE_SPLIT, diverse_split
from src.model import predict, tokenize, train


OUTPUT = Path('results/review_runs')
DATASETS = (*PRIOR_DATASETS, 'diversevul')
ARMS = ('random', 'high_risk', 'uncertainty', 'mixed')
BUDGET = 200
DIVERSE_TEACHER_PASSES = 3
DIVERSE_BATCH = 32


def orders(scores, seed):
    random = sorted(scores)
    Random(seed).shuffle(random)
    return {
        'random': random,
        'high_risk': sorted(scores, key=lambda i: (-scores[i], i)),
        'uncertainty': sorted(scores, key=lambda i: (abs(scores[i] - .5), i)),
    }


def candidate_scores(prior, out, source_rows, eligible):
    cache = out / 'teacher_pool.csv'
    if cache.exists():
        pools = [cache]
        column = 'probability'
    else:
        pools = sorted(prior.glob('*_pool.csv'))
        column = 'score'
    scores = {}
    for path in pools:
        for row in read_csv(path):
            i, p = source_rows[int(row['source_row'])], float(row[column])
            if i not in eligible or scores.setdefault(i, p) != p:
                raise ValueError(f'Invalid or inconsistent teacher probability in {path}')
    return scores


def selected_indices(rank, rows, matched):
    if not matched:
        arms = {name: ids[:BUDGET] for name, ids in rank.items()}
        half = arms['high_risk'][:BUDGET // 2]
        remainder = set(half)
        arms['mixed'] = half + [i for i in rank['random'] if i not in remainder][:BUDGET // 2]
        return arms
    targets = Counter(rows[i].label for i in rank['random'][:BUDGET])
    return {f'{arm}_matched': [i for y, n in sorted(targets.items())
                              for i in [j for j in rank[arm] if rows[j].label == y][:n]]
            for arm in ('high_risk', 'uncertainty')}


def diverse_config(out, seed, real, bf16):
    teacher_steps = ceil(DIVERSE_TEACHER_PASSES * len(real) / DIVERSE_BATCH)
    steps = ceil((len(real) + BUDGET) / DIVERSE_BATCH)
    return {'seed': seed, 'model': str(CODEBERT), 'max_length': 512, 'batch_size': DIVERSE_BATCH,
            'eval_batch_size': 128, 'steps': steps, 'warmup_steps': round(steps * .1),
            'teacher_steps': teacher_steps, 'teacher_warmup_steps': round(teacher_steps * .1),
            'teacher_passes': DIVERSE_TEACHER_PASSES, 'learning_rate': 2e-5, 'weight_decay': .01,
            'binary_bce': True, 'bf16': bf16, 'torch': torch.__version__, 'transformers': transformers.__version__,
            'checkpoint': str(out / 'teacher_BCE'), 'supervised_from': str(out / 'supervised_predictions.csv'),
            'split_file': str(DIVERSE_SPLIT / 'splits.csv'), 'labeled_count': len(real)}


def prepare_diverse_teacher(out, rows, splits, real, config, tokenizer, inputs, device):
    checkpoint = Path(config['checkpoint'])
    teacher_path = out / 'teacher_BCE.json'
    if not checkpoint.is_dir():
        teacher_config = {**config, 'steps': config['teacher_steps'], 'warmup_steps': config['teacher_warmup_steps']}
        model = train(CODEBERT, tokenizer, inputs, real, teacher_config, device, f'{config["seed"]}/teacher')
        temporary = checkpoint.with_name('.teacher_saving')
        model.save_pretrained(temporary)
        temporary.replace(checkpoint)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device)
    if not teacher_path.is_file():
        ids = splits['valid']
        probabilities = predict(model, tokenizer, inputs, ids, config['eval_batch_size'], device, config['bf16'])
        labels = [rows[i].label for i in ids]
        threshold = validation_threshold(labels, probabilities)
        metrics = evaluate(labels, probabilities, threshold)
        write_json(teacher_path, {'threshold': threshold, 'valid': metrics})
        print(config['seed'], 'teacher validation', metrics, flush=True)
    return model, json.loads(teacher_path.read_text())['threshold']


def metadata_keys(row, field):
    if field == 'cwe':
        return row.cwes
    value = getattr(row, field)
    return (value,) if value else ()


def selected_coverage(rows, selected, real):
    coverage = {}
    for scope, subset in (('all', selected), ('positive', [i for i in selected if rows[i].label])):
        initial = real if scope == 'all' else [i for i, y in real.items() if y]
        items = {}
        for field in ('project', 'commit', 'cwe'):
            found = [metadata_keys(rows[i], field) for i in subset]
            known = {key for values in found for key in values}
            previously_seen = {key for i in initial for key in metadata_keys(rows[i], field)}
            items[field] = {'known_rows': sum(bool(x) for x in found), 'distinct': len(known),
                            'new_vs_initial': len(known - previously_seen), 'counts': dict(Counter(k for ks in found for k in ks))}
        coverage[scope] = items
    return coverage


def run(dataset, seeds, device, statistics_only, matched, only_arms=None):
    diverse = dataset == 'diversevul'
    if diverse:
        rows, splits = diverse_split()
    else:
        rows, splits, _ = load_data(dataset, DEVIGN)
    source_rows = {row.source_row: i for i, row in enumerate(rows)}
    root = Path('results') / f'factorial_{dataset}'
    if not diverse:
        saved_split = [(int(r['source_row']), r['split']) for r in read_csv(root / 'splits.csv')]
        if saved_split != [(rows[i].source_row, part) for part, ids in splits.items() for i in ids]:
            raise ValueError(f'{dataset} data does not match the saved BCE split')
    tokenizer = inputs = None
    bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    for seed in seeds:
        prior = PRIOR / f'{dataset}_seed{seed}'
        out = OUTPUT / f'{dataset}_seed{seed}'
        out.mkdir(parents=True, exist_ok=True)
        if diverse:
            real = initial_labels(rows, splits['train'], .10, seed)
            config = diverse_config(out, seed, real, bf16)
            protocol = out / 'training_config.json'
            if protocol.is_file() and json.loads(protocol.read_text()) != config:
                raise ValueError(f'{out} does not match the saved DiverseVul training protocol')
            write_json(protocol, config)
            write_csv(out / 'labeled.csv', ('source_row', 'label'), ((rows[i].source_row, y) for i, y in real.items()))
            print(dataset, seed, 'initial', dict(Counter(real.values())), 'teacher steps', config['teacher_steps'],
                  'continuation steps', config['steps'], flush=True)
        else:
            source = root / f'seed{seed}'
            config = json.loads((prior / 'config.json').read_text())
            config['bf16'] = bf16
            real = {source_rows[int(r['source_row'])]: int(r['label']) for r in read_csv(source / 'labeled.csv')}
        eligible = set(splits['train']) - real.keys()
        scores = candidate_scores(prior, out, source_rows, eligible)
        missing = sorted(eligible - scores.keys())
        model = None
        if diverse:
            teacher_path = out / 'teacher_BCE.json'
            if not teacher_path.is_file() or missing:
                if tokenizer is None:
                    tokenizer, inputs = tokenize(rows, config['model'], config['max_length'])
                model, teacher_threshold = prepare_diverse_teacher(out, rows, splits, real, config, tokenizer, inputs, device)
            else:
                teacher_threshold = json.loads(teacher_path.read_text())['threshold']
        else:
            teacher_threshold = json.loads((source / 'teacher_BCE.json').read_text())['threshold']
        if missing:
            if tokenizer is None:
                tokenizer, inputs = tokenize(rows, config['model'], config['max_length'])
            if model is None:
                model = AutoModelForSequenceClassification.from_pretrained(config['checkpoint'], local_files_only=True).to(device)
            scores.update(zip(missing, predict(model, tokenizer, inputs, missing, config['eval_batch_size'],
                                               device, config['bf16']), strict=True))
            cache = out / '.teacher_pool.tmp'
            write_csv(cache, ('source_row', 'probability'),
                      ((rows[i].source_row, scores[i]) for i in sorted(scores)))
            cache.replace(out / 'teacher_pool.csv')
        del model
        provenance = out / 'config.json'
        if not provenance.exists():
            write_json(provenance, {**config, 'pool': len(eligible), 'reused_probabilities': len(eligible) - len(missing),
                                    'new_probabilities': len(missing), 'teacher_error_threshold': teacher_threshold,
                                    'budget': BUDGET})
        rank = orders(scores, seed)
        arms = selected_indices(rank, rows, matched)
        if diverse:
            if not matched:
                arms.update(selected_indices(rank, rows, True))
            arms.pop('uncertainty_matched')
        for name, selected in arms.items():
            if len(set(selected)) != BUDGET:
                raise ValueError(f'{name} must select {BUDGET} distinct samples')
            gold = [rows[i].label for i in selected]
            teacher_prediction = [int(scores[i] >= teacher_threshold) for i in selected]
            metrics = label_metrics(gold, teacher_prediction)
            metrics.update({'samples': len(selected), 'reference_positive': sum(gold),
                            'reference_negative': len(gold) - sum(gold),
                            'teacher_errors': sum(y != pred for y, pred in zip(gold, teacher_prediction, strict=True)),
                            'projects': dict(Counter(rows[i].project for i in selected))})
            if diverse:
                metrics['coverage'] = selected_coverage(rows, selected, real)
            write_json(out / f'{name}_review.json', metrics)
            write_csv(out / f'{name}_review.csv', ('source_row', 'probability', 'reference_label', 'teacher_prediction'),
                      ((rows[i].source_row, scores[i], y, pred)
                       for i, y, pred in zip(selected, gold, teacher_prediction, strict=True)))
            print(dataset, seed, name, 'positive', sum(gold), 'teacher errors', metrics['teacher_errors'], flush=True)
        if statistics_only:
            continue
        if diverse:
            arms = {'supervised': [], **arms}
        if only_arms:
            arms = {name: arms[name] for name in only_arms}
            if tokenizer is None and any(not (out / f'{name}.json').is_file() for name in arms):
                needed = sorted(real.keys() | {i for selected in arms.values() for i in selected}
                                | set(splits['valid']) | set(splits['test']))
                tokenizer, tokens = tokenize([rows[i] for i in needed], config['model'], config['max_length'])
                inputs = dict(zip(needed, tokens, strict=True))
        trained = {}
        for name, selected in arms.items():
            selection = frozenset(selected)
            if (out / f'{name}.json').exists() and (out / f'{name}_predictions.csv').exists():
                trained[selection] = name
                continue
            if selection in trained:
                reference = trained[selection]
                for suffix in ('.json', '_predictions.csv'):
                    path = out / f'{name}{suffix}'
                    if not path.exists() and not path.is_symlink():
                        path.symlink_to(f'{reference}{suffix}')
                print(dataset, seed, name, 'reuses', reference, 'for identical training data', flush=True)
                continue
            if tokenizer is None:
                tokenizer, inputs = tokenize(rows, config['model'], config['max_length'])
            labels = real | {i: rows[i].label for i in selected}
            model = train(config['checkpoint'], tokenizer, inputs, labels, config, device, f'{dataset}/{seed}/{name}')
            score(model, tokenizer, inputs, rows, splits, config, device, out, name)
            del model
            trained[selection] = name


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare review yield with learning from the reviewed reference labels')
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--seed', nargs='+', type=int, choices=SEEDS, default=[42])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--statistics-only', action='store_true')
    parser.add_argument('--matched', action='store_true', help='match the original Random reference-label counts')
    parser.add_argument('--arms', nargs='+', choices=('supervised', *ARMS, 'high_risk_matched'),
                        help='run selected continuations from an already scored DiverseVul teacher')
    args = parser.parse_args()
    if args.arms:
        if args.dataset != 'diversevul' or len(args.seed) != 1 or args.statistics_only or args.matched:
            parser.error('--arms requires one DiverseVul seed and a continuation run')
        if not (OUTPUT / f'diversevul_seed{args.seed[0]}' / 'teacher_pool.csv').is_file():
            parser.error('--arms requires complete saved teacher probabilities')
    run(args.dataset, args.seed, torch.device(args.device), args.statistics_only, args.matched, args.arms)
