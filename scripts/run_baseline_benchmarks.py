"""CodeBERT comparison of released semi-supervised vulnerability baselines."""

import argparse
import json
import math
from shutil import copyfile
from collections import Counter
from pathlib import Path
from time import perf_counter
from random import Random

import numpy as np
import torch
import transformers
from transformers import AutoModelForSequenceClassification

from scripts.run_factorial import SEEDS, dataset_rows
from scripts.run_icvul import CODEBERT, read_csv, write_csv, write_json
from scripts.run_motivation import score
from src.evaluation import evaluate
from src.model import predict, tokenize, train
from src.selection import confidence_selection
from src.semisupervised import PilotModel, SSVDModel, pilot_distances, ssvd_mc, ssvd_select, train_ssvd


OUTPUT = Path('results/baseline_reproduction/unified')
DATASETS = ('reveal', 'devign', 'diversevul')
ARMS = ('supervised', 'standard', 'pilot', 'ssvd')


def load_model(path, device, cls=AutoModelForSequenceClassification):
    return cls.from_pretrained(path, local_files_only=True).to(device)


def save(model, path):
    pending = path.with_name(f'.{path.name}_saving')
    model.save_pretrained(pending)
    if not path.is_dir():
        pending.replace(path)
    else:
        # Publish the configuration after replacing the weights.
        for file in sorted(pending.iterdir(), key=lambda file: file.name == 'config.json'):
            file.replace(path / file.name)
        pending.rmdir()


def pilot_checkpoint_ready(out):
    config = out / 'pilot' / 'config.json'
    return config.is_file() and json.loads(config.read_text()).get('pilot_contrast_initial') == 0.5


def completed(out, name):
    return ((out / f'{name}.json').is_file()
            and (name != 'pilot' or pilot_checkpoint_ready(out)))


def nested_half(full, seed):
    half = {}
    for y in (0, 1):
        ids = sorted(i for i, label in full.items() if label == y)
        half.update(dict.fromkeys(Random(seed + y).sample(ids, round(len(ids) / 2)), y))
    return half


def load_initial(dataset, seed, rows, train_ids, percent):
    archive = (Path(f'results/review_runs/{dataset}_seed{seed}') if dataset == 'diversevul'
               else Path(f'results/factorial_{dataset}/seed{seed}'))
    position = {rows[i].source_row: i for i in train_ids}
    labels = {position[int(r['source_row'])]: int(r['label']) for r in read_csv(archive / 'labeled.csv')}
    if any(rows[i].label != y for i, y in labels.items()):
        raise ValueError(f'Archived label disagrees with source in {archive}')
    if percent == 5:
        return nested_half(labels, seed), None
    if percent == 10:
        return labels, archive / 'teacher_BCE'
    counts = Counter(labels.values())
    for label in (0, 1):
        remaining = [i for i in train_ids if i not in labels and rows[i].label == label]
        rng = np.random.default_rng(seed + label)
        rng.shuffle(remaining)
        target = round(0.30 * (counts[label] + len(remaining)))
        labels.update(dict.fromkeys(remaining[:target - counts[label]], label))
    return labels, None


def trained(path, start, tokenizer, inputs, labels, cfg, device, cls=AutoModelForSequenceClassification, **kwargs):
    if path.is_dir():
        return load_model(path, device, cls)
    model = train(start, tokenizer, inputs, labels, cfg, device, str(path), model_class=cls, **kwargs)
    save(model, path)
    return model


def record_round(out, name, round_no, source, pool, predictions, probabilities, selected, signal=None, variance=None):
    # Selection counts preserve the released SSVD sampler's draw multiplicity.
    counts = Counter(selected)
    extras = signal if signal is not None else [None] * len(pool)
    variances = variance if variance is not None else [None] * len(pool)
    write_csv(out / f'{name}_round{round_no:02d}.csv',
              ('source_row', 'prediction', 'probability', 'times_selected', 'selection_score', 'predictive_variance'),
              ((source[i], int(y), p, counts[j], s, v)
               for j, (i, y, p, s, v) in enumerate(zip(pool, predictions, probabilities, extras, variances, strict=True))))


def confidence_or_ssvd(name, out, start, source, tokenizer, inputs, labeled, pool, cfg, device, valid, val_y):
    used = set()
    cls = SSVDModel if name == 'ssvd' else AutoModelForSequenceClassification
    if name == 'ssvd':
        base_scores = np.asarray([float(r['probability']) for r in read_csv(out / 'ssvd_teacher_predictions.csv')
                                  if r['split'] == 'valid'])
        best = evaluate(val_y, base_scores, 0.5)
    for round_no in range(1, cfg['rounds'] + 1):
        stage = out / f'{name}_round{round_no:02d}'
        path = stage.with_suffix('.csv')
        report = stage.with_suffix('.json')
        if path.is_file() and stage.is_dir() and (name != 'ssvd' or report.is_file()):
            used.update(int(r['source_row']) for r in read_csv(path) if int(r['times_selected']) > 0)
            if name != 'ssvd':
                start = stage
            elif (record := json.loads(report.read_text()))['promoted']:
                best = record['valid_at_0.5']
                start = stage
            continue
        rng = np.random.default_rng(cfg['seed'] + round_no)
        panel = sorted(rng.choice(pool, min(cfg['panel_size'], len(pool)), replace=False).tolist())
        step_config = {**cfg, 'seed': cfg['seed'] + round_no}
        model = load_model(start, device, cls)
        predicted_variance = None
        if name == 'ssvd':
            torch.manual_seed(step_config['seed'])
            np.random.seed(step_config['seed'])
            prediction, probability, draws = ssvd_mc(model, tokenizer, inputs, panel, cfg['eval_batch_size'],
                                                      device, cfg['bf16'], cfg['mc_passes'])
            chosen, signal = ssvd_select(draws, prediction, [source[i] for i in panel], used)
            predicted_variance = draws.var(axis=0)[np.arange(len(panel)), prediction]
            pseudo = [(panel[j], int(prediction[j]), float(predicted_variance[j])) for j in chosen]
            used.update(source[i] for i, _, _ in pseudo)
            updates = 0
            if pseudo:
                model, updates = train_ssvd(model, tokenizer, inputs, labeled, pseudo, step_config, device, str(stage))
            val_scores = predict(model, tokenizer, inputs, valid, cfg['eval_batch_size'], device, cfg['bf16'])
            validation = evaluate(val_y, val_scores, 0.5)
            promoted = validation['f1'] > best['f1'] and validation['accuracy'] + 0.005 >= best['accuracy']
            state = {'updates': updates, 'valid_at_0.5': validation, 'promoted': promoted, 'parent': str(start)}
            if promoted:
                best = validation
        elif name == 'standard':
            probability = predict(model, tokenizer, inputs, panel, cfg['eval_batch_size'], device, cfg['bf16'])
            prediction, signal, chosen = confidence_selection(probability, cfg['confidence'], len(panel) // 4)
            del model
            model = train(start, tokenizer, inputs, labeled, step_config, device, str(stage),
                          pseudo_labels={panel[j]: int(prediction[j]) for j in chosen})
        else:
            raise ValueError(name)
        print(name, 'round', round_no, 'selected', len(chosen), flush=True)
        record_round(out, name, round_no, source, panel, prediction, probability, chosen, signal, predicted_variance)
        save(model, stage)
        del model
        if name == 'ssvd':
            write_json(report, state)
        if name != 'ssvd' or promoted:
            start = stage
    return start


def pilot(out, source, tokenizer, inputs, positives, train_ids, cfg, device, rows, splits):
    pool = sorted(set(train_ids) - positives.keys())
    write_csv(out / 'pilot_labeled.csv', ('source_row', 'label'), ((source[i], y) for i, y in positives.items()))
    warm_cfg = {**cfg, 'steps': cfg['pilot_warm_steps'], 'binary_bce': False}
    warm_cfg['warmup_steps'] = round(warm_cfg['steps'] * 0.1)
    start = out / 'pilot_teacher'
    model = trained(start, CODEBERT, tokenizer, inputs, {**dict.fromkeys(pool, 0), **positives}, warm_cfg,
                    device, PilotModel)
    if not (out / 'pilot_teacher.json').is_file():
        score(model, tokenizer, inputs, rows, splits, cfg, device, out, 'pilot_teacher')
    first = out / 'pilot_round00.csv'
    by_source = {source[i]: i for i in train_ids}
    if first.is_file():
        pseudo = {by_source[int(r['source_row'])]: 0 for r in read_csv(first) if int(r['times_selected'])}
    else:
        sum_distance, mean_distance = pilot_distances(model, tokenizer, inputs, list(positives), pool,
                                                      cfg['eval_batch_size'], device, cfg['bf16'])
        # The advertised positive sampling rate and the observed number of anchors
        # suffice to compute the release's unlabeled-pool quantile.
        count = min(len(pool) - 1, round(cfg['percent'] / 100 * len(pool)))
        chosen = np.flatnonzero((sum_distance > np.sort(sum_distance)[-count - 1])
                                & (mean_distance > np.sort(mean_distance)[-count - 1]))
        pseudo = {pool[j]: 0 for j in chosen}
        write_csv(first, ('source_row', 'prediction', 'probability', 'times_selected', 'selection_score',
                          'centroid_l1_distance'),
                  ((source[i], 0, '', int(i in pseudo), float(distance), float(centroid))
                   for i, distance, centroid in zip(pool, sum_distance, mean_distance, strict=True)))
    del model
    print('pilot distance selection', len(pseudo), 'reliable negatives', flush=True)
    start = out / 'pilot_reliable_negative'
    model = trained(start, CODEBERT, tokenizer, inputs, positives | pseudo, cfg, device, PilotModel)
    del model
    added = dict.fromkeys(pseudo, 0)
    for round_no in range(1, cfg['rounds'] + 1):
        stage = out / f'pilot_round{round_no:02d}'
        if stage.with_suffix('.csv').is_file() and stage.is_dir():
            for r in read_csv(stage.with_suffix('.csv')):
                if int(r['times_selected']):
                    i = by_source[int(r['source_row'])]
                    pseudo[i], added[i] = int(r['prediction']), round_no
            start = stage
            continue
        weights = {i: 1 - age / (cfg['rounds'] + 1) for i, age in added.items()}
        model = trained(stage, start, tokenizer, inputs, positives, {**cfg, 'seed': cfg['seed'] + round_no},
                        device, PilotModel, pseudo_labels=pseudo, pseudo_weights=weights or None)
        ids = list(positives) + list(pseudo)
        remaining = [i for i in pool if i not in pseudo]
        probabilities = predict(model, tokenizer, inputs, ids + remaining, cfg['eval_batch_size'], device, cfg['bf16'])
        labeled_prob, remaining_prob = probabilities[:len(ids)], probabilities[len(ids):]
        negative_scores = np.sort(labeled_prob[labeled_prob < 0.5])
        limit = negative_scores[min(len(negative_scores) - 1, round(0.8 * len(negative_scores)))] if len(negative_scores) else 0.
        rn = np.flatnonzero((remaining_prob < 0.5) & (remaining_prob <= limit))
        # Official rank threshold includes the boundary item.
        target = min(len(remaining), round(len(rn) * len(positives) / len(pool)) + 1)
        rp = np.argsort(-remaining_prob, kind='stable')[:target]
        rn = np.setdiff1d(rn, rp, assume_unique=True)
        inferred = (remaining_prob >= 0.5).astype(np.int8)
        inferred[rp] = 1
        chosen = np.r_[rn, rp]
        record_round(out, 'pilot', round_no, source, remaining, inferred, remaining_prob, chosen)
        for j in chosen:
            pseudo[remaining[j]], added[remaining[j]] = int(inferred[j]), round_no
        print('pilot round', round_no, 'new +', len(rp), 'new -', len(rn), flush=True)
        del model
        start = stage
    stage = out / 'pilot'
    settings = {**cfg, 'binary_bce': False}
    if stage.is_dir() and not pilot_checkpoint_ready(out):
        (out / 'pilot.json').unlink(missing_ok=True)
        model = train(CODEBERT, tokenizer, inputs, positives | pseudo, settings, device, str(stage),
                      model_class=PilotModel, model_options={'pilot_mixed': True})
        save(model, stage)
    else:
        model = trained(stage, CODEBERT, tokenizer, inputs, positives | pseudo, settings,
                        device, PilotModel, model_options={'pilot_mixed': True})
    score(model, tokenizer, inputs, rows, splits, cfg, device, out, 'pilot')


def protocol(out, cfg):
    path = out / 'config.json'
    if path.is_file() and json.loads(path.read_text()) != cfg:
        raise ValueError(f'Existing configuration differs in {out}')
    if not path.is_file():
        write_json(path, cfg)


def run(args):
    device = torch.device(args.device)
    rows, splits = dataset_rows(args.dataset)
    source = [row.source_row for row in rows]
    train_ids = splits['train']
    if len(set(source)) != len(source):
        raise ValueError('Dataset source row identifiers must be unique')
    root = OUTPUT / args.dataset
    root.mkdir(parents=True, exist_ok=True)
    if not (root / 'splits.csv').exists():
        write_csv(root / 'splits.csv', ('source_row', 'split'), ((source[i], part) for part, ids in splits.items() for i in ids))
    print(args.dataset, 'tokenizing', len(rows), 'functions', flush=True)
    tokenizer, inputs = tokenize(rows, CODEBERT, 512)
    if not (root / 'input_lengths.csv').is_file():
        write_csv(root / 'input_lengths.csv', ('source_row', 'input_tokens'),
                  ((source[i], len(inputs[i])) for ids in splits.values() for i in ids))
    large = args.dataset == 'diversevul'
    for seed in args.seed:
        seed_dir = root / f'seed{seed}'
        seed_dir.mkdir(exist_ok=True)
        batch = 32 if large else 16
        cfg = {'dataset': args.dataset, 'seed': seed, 'batch_size': batch, 'eval_batch_size': 128 if large else 64,
               'learning_rate': 2e-5, 'weight_decay': 0.01, 'bf16': torch.cuda.is_bf16_supported(),
               'model': str(CODEBERT), 'max_length': 512, 'steps': 256, 'warmup_steps': 26,
               'binary_bce': True, 'length_buckets': True, 'rounds': args.rounds, 'panel_size': args.panel,
               'mc_passes': 20, 'confidence': 0.70, 'torch': str(torch.__version__),
               'transformers': transformers.__version__}
        for percent in (() if args.full_only else args.percent):
            out = seed_dir / f'label{percent}'
            out.mkdir(exist_ok=True)
            if all(completed(out, name) for name in args.arm):
                continue
            initial, archive = load_initial(args.dataset, seed, rows, train_ids, percent)
            teacher_steps = max(2443 if large else 359, math.ceil(len(initial) / batch))
            settings = {**cfg, 'percent': percent, 'teacher_steps': teacher_steps,
                        'pilot_warm_steps': min(2443, math.ceil(len(train_ids) / batch)),
                        'visible_pn': dict(Counter(initial.values())),
                        'visible_pu': {0: 0, 1: sum(initial.values())},
                        'archived_teacher': str(archive) if archive else None,
                        'ssvd_teacher_learning_rate': 5e-5, 'ssvd_teacher_weight_decay': 1e-8,
                        'ssvd_pseudo_batch': 26, 'ssvd_real_batch': 6, 'ssvd_student_schedule': 'constant',
                        'ssvd_updates': 'one per selected-pool traversal'}
            # JSON keys are strings in persisted configurations.
            settings = json.loads(json.dumps(settings))
            protocol(out, settings)
            write_csv(out / 'labeled.csv', ('source_row', 'label'), ((source[i], y) for i, y in initial.items()))
            teacher_path = archive or (out / 'teacher')
            need_bce = any(arm in ('supervised', 'standard') for arm in args.arm)
            if need_bce and not (out / 'teacher.json').is_file():
                begin = perf_counter()
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats(device)
                teacher_cfg = {**settings, 'steps': teacher_steps, 'warmup_steps': round(teacher_steps / 10)}
                if archive and not archive.is_dir():
                    raise FileNotFoundError(archive)
                if archive and not large:
                    predictions = archive.parent / 'teacher_BCE_predictions.csv'
                    expected = [(part, rows[i].source_row, rows[i].label) for part in ('valid', 'test')
                                for i in splits[part]]
                    recorded = [(r['split'], int(r['source_row']), int(r['label'])) for r in read_csv(predictions)]
                    if recorded != expected:
                        raise ValueError(f'Archived predictions differ from the current evaluation split: {predictions}')
                    copyfile(predictions, out / 'teacher_predictions.csv')
                    copyfile(archive.parent / 'teacher_BCE.json', out / 'teacher.json')
                else:
                    model = trained(teacher_path, CODEBERT, tokenizer, inputs, initial, teacher_cfg, device)
                    score(model, tokenizer, inputs, rows, splits, settings, device, out, 'teacher')
                    del model
                if not archive:
                    write_json(out / 'teacher_usage.json', dict(seconds=perf_counter()-begin,
                               peak_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None))
            unlabeled = sorted(set(train_ids) - initial.keys())
            for name in args.arm:
                if completed(out, name):
                    continue
                if name == 'pilot':
                    anchors = {i: y for i, y in initial.items() if y == 1}
                    pilot(out, source, tokenizer, inputs, anchors, train_ids, settings, device, rows, splits)
                    continue
                begin = perf_counter()
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats(device)
                cls = SSVDModel if name == 'ssvd' else AutoModelForSequenceClassification
                start = teacher_path
                if name == 'ssvd':
                    start = out / 'ssvd_teacher'
                    if not (out / 'ssvd_teacher.json').is_file():
                        ssvd_cfg = {**settings, 'steps': teacher_steps, 'warmup_steps': round(teacher_steps / 10),
                                    'learning_rate': 5e-5, 'weight_decay': 1e-8, 'binary_bce': False}
                        model = trained(start, CODEBERT, tokenizer, inputs, initial, ssvd_cfg, device, SSVDModel)
                        score(model, tokenizer, inputs, rows, splits, settings, device, out, 'ssvd_teacher')
                        del model
                if name == 'supervised':
                    for round_no in range(1, settings['rounds'] + 1):
                        stage = out / (name if round_no == settings['rounds'] else f'{name}_round{round_no:02d}')
                        model = trained(stage, start, tokenizer, inputs, initial,
                                        {**settings, 'seed': seed + round_no}, device)
                        start = stage
                        if round_no < settings['rounds']:
                            del model
                else:
                    valid = splits['valid']
                    stage = confidence_or_ssvd(name, out, start, source, tokenizer, inputs, initial, unlabeled,
                                               settings, device, valid, [rows[i].label for i in valid])
                    write_json(out / f'{name}_checkpoint.json', {'path': str(stage)})
                    model = load_model(stage, device, cls)
                score(model, tokenizer, inputs, rows, splits, settings, device, out, name)
                del model
                if name in ('supervised', 'standard') and (out/'teacher_usage.json').is_file():
                    shared = json.loads((out/'teacher_usage.json').read_text())
                    peak = torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None
                    write_json(out/f'{name}_usage.json', dict(seconds=shared['seconds']+perf_counter()-begin,
                               peak_mib=max(peak,shared['peak_mib']) if peak is not None else None))
        if (args.full or args.full_only) and not (seed_dir / 'full.json').is_file():
            full_cfg = {**cfg, 'steps': math.ceil(len(train_ids) / batch)}
            full_cfg['warmup_steps'] = round(full_cfg['steps'] / 10)
            write_json(seed_dir / 'full_config.json', full_cfg)
            model = trained(seed_dir / 'full', CODEBERT, tokenizer, inputs, {i: rows[i].label for i in train_ids},
                            full_cfg, device)
            score(model, tokenizer, inputs, rows, splits, full_cfg, device, seed_dir, 'full')
            del model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--seed', nargs='+', type=int, choices=SEEDS, default=[42])
    parser.add_argument('--percent', nargs='+', type=int, choices=(5, 10, 30), default=[10, 30])
    parser.add_argument('--arm', nargs='+', choices=ARMS, default=ARMS)
    parser.add_argument('--full', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--full-only', action='store_true', help='run only the full-supervision reference')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--panel', type=int, default=2048)
    run(parser.parse_args())
