"""Train Cross-Fitted Knowledge Distillation and its matched ablations."""

import argparse
from collections import Counter
from contextlib import nullcontext
from fcntl import LOCK_EX, flock
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from scripts.crossfit_ssl_data import CrossFitData, CrossFitInputs, fit_head, metrics, pooled_targets
from scripts.run_baseline_benchmarks import OUTPUT as BASELINES, SEEDS, load_model, protocol
from scripts.run_crossfit_calibration import ROOT as PREVIOUS_SSL
from scripts.run_crossfit_probe import ROOT as FOLD_ARCHIVE
from scripts.run_crossfit_ssl import BATCH, DATASETS, ROOT as PREVIOUS_KD, atomic_torch
from scripts.run_crossfit_ssl import bucketed_distillation_orders, step_orders, train
from scripts.run_icvul import read_csv, write_json
from scripts.run_pnu import risk_checkpoint
from scripts.run_pnu_representation import cached_cls, read
from src.evaluation import CLASSIFICATION_METRICS
from src.model import predict, tokenize

ROOT = Path('results/cfkd')
FULL = 'cfkd'
BEFORE = 'before_ssl'
NO_CF = 'without_cross_fitting'
NO_FEATURE = 'without_feature_distillation'
NO_U = 'without_unlabeled_data'
NO_L = 'without_labeled_retention'
METHODS = (FULL, NO_CF, NO_FEATURE, NO_U, NO_L, BEFORE)
TARGETS = ('l_p', 'l_r', 'v_p', 'v_r')


def experiment_config(data):
    seen = {data.rows[i].source_row: y for i, y in data.labels.items()}
    path = BASELINES / data.dataset / f"seed{data.cfg['seed']}/label10/labeled.csv"
    baseline_labels = read_csv(path)
    if (len(seen) != len(baseline_labels)
            or seen != {int(r['source_row']): int(r['label']) for r in baseline_labels}
            or data.a.keys() & data.b.keys() or data.a | data.b != data.labels):
        raise ValueError(f'Visible labels or disjoint fold membership disagree with {path}')
    counts = {name: {str(k): n for k, n in Counter(labels.values()).items()}
              for name, labels in (('A', data.a), ('B', data.b))}
    return dict(dataset=data.dataset, seed=data.cfg['seed'], labeled_fraction=.10, label_source=str(path),
                folds=counts, fold_training=data.cfg, fold_assignment='archived 10% split and nested_half by seed',
                steps=(len(data.pool) + BATCH - 1) // BATCH, unlabeled_count=len(data.pool),
                distill_batch=BATCH, optimizer='AdamW', warmup_fraction=.1, gradient_clip=1.,
                ssl_bucketing_window=32*BATCH, validation_selection='PR-AUC; earliest tie',
                threshold_selection='validation maximum MCC')


def teacher_features(data):
    if data.cfg['seed'] == 42:
        return data.cls
    dir_ = data.output / 'folds'
    dir_.mkdir(exist_ok=True)
    positions = sorted(set(data.labeled) | set(data.valid))
    feature_sets = []
    for name, labels in (('A', data.a), ('B', data.b)):
        checkpoint = dir_ / name
        # The historical A encoder used the matched PN forward schedule. Its U inputs have no loss.
        fold_cfg = dict(data.cfg, batch_size=32 if name == 'A' else 16)
        protocol(dir_, dict(fold_a=dict(data.cfg, batch_size=32), fold_b=data.cfg,
                            fold_a_objective='PN, matched forward', fold_b_objective='PN'))
        pool = sorted(set(data.splits['train']) - labels.keys()) if name == 'A' else []
        if not (checkpoint / 'model.safetensors').is_file():
            risk_checkpoint(checkpoint, data.cfg['model'], data.tokenizer, data.inputs, labels, pool, 'pn',
                            fold_cfg, data.device, **({'ranking': 'none'} if name == 'A' else {}))
        repeat = read(checkpoint.with_name(checkpoint.name + '_usage.json'))
        if repeat['updates'] != data.cfg['steps'] or repeat['sample_draws'] != dict(
                positive=8*data.cfg['steps'], negative=8*data.cfg['steps'],
                unlabeled=(16 if name == 'A' else 0)*data.cfg['steps']):
            raise ValueError(f'Unexpected teacher exposures in {checkpoint}')
        feature_sets.append(cached_cls(dir_ / f'{name}_cls.npz', checkpoint, data.tokenizer, data.inputs,
                                       positions, data.cfg, data.device))
    return feature_sets


def get_teacher(data, crossed):
    archive = PREVIOUS_KD / data.dataset / 'distill/pooled_teacher'
    out = archive if crossed and data.cfg['seed'] == 42 else data.output / 'teachers' / (
        'cross_fitted' if crossed else 'within_fold')
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'head.pt'
    cache = out / 'targets.npz'
    if not path.is_file() or not cache.is_file():
        features = teacher_features(data)
        # Encoder A was supervised on A. Flip that assignment only for cross fitting.
        joined = {i: features[int((i in data.a) == crossed)][i] for i in data.labeled}
        head = fit_head(data, data.labels, joined, str(out), pooled=True)
        targets = {}
        for prefix, ids in (('l', data.labeled), ('v', data.valid)):
            p, r, _ = pooled_targets(data, head, *(torch.stack([x[i] for i in ids]) for x in features))
            targets.update({f'{prefix}_p': p, f'{prefix}_r': r})
        data.combine(cache, dict(**data.target_ids(), **targets))
        atomic_torch(path, {k: v.cpu() for k, v in head.state_dict().items()})
        del head
    head = load_model(data.cfg['model'], data.device).classifier.eval().requires_grad_(False)
    head.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return head, data.checked_targets(cache, TARGETS)


def stage_config(data, cfg, phase, feature, *, initial=None, retention=True, unlabeled=True):
    steps = cfg['steps']
    return dict(data.cfg, steps=steps, warmup_steps=round(.1*steps), micro_batch=0,
                model=data.cfg['model'] if initial is None else initial,
                distillation_phase=phase, feature_distillation=feature,
                labeled_retention=retention, unlabeled_distillation=unlabeled,
                batch_per_branch=BATCH, temperature=1., kl_weight=1., mse_weight=1.,
                validation_selection=cfg['validation_selection'], threshold_selection=cfg['threshold_selection'])


def reuse(data, configuration, name, prior_dir):
    prior_config = read(prior_dir / 'config.json')
    run = read(prior_dir / 'final.json')
    fields = ('seed', 'steps', 'warmup_steps', 'model', 'max_length', 'learning_rate', 'weight_decay', 'bf16',
              'eval_batch_size', 'micro_batch', 'temperature')
    draws = configuration['steps'] * BATCH
    usage = run['usage']
    if (any(prior_config[k] != configuration[k] for k in fields) or not run['reload_exact']
            or usage['label_ignored_draws'] != draws or not (Path(run['checkpoint']) / 'model.safetensors').is_file()):
        raise ValueError(f'Historical distillation protocol does not match {prior_dir}')
    if configuration['distillation_phase'] == 'semi_supervised':
        if (prior_config['length_bucket_window'] != 32*BATCH or usage['unlabeled_distinct'] != len(data.pool)
                or any(prior_config[k] != 1. for k in ('labeled_kl_weight', 'labeled_mse_weight', 'unlabeled_kl_weight'))):
            raise ValueError(f'Historical SSL protocol does not match {prior_dir}')
    elif usage['unlabeled_draws'] != 0:
        raise ValueError(f'Historical teacher distillation used unlabeled inputs in {prior_dir}')
    return dict(run, arm=name, reused_from=str(prior_dir / 'final.json'))


def save_result(out, name, cfg, result):
    path = out / name
    path.mkdir(exist_ok=True)
    protocol(path, cfg)
    if not (path / 'final.json').is_file():
        write_json(path / 'final.json', dict(result, arm=name))


def initial_student(data, cfg, variant, head, targets, orders):
    init_cfg = stage_config(data, cfg, 'teacher_to_student', variant != NO_FEATURE, unlabeled=False)
    if data.cfg['seed'] == 42 and variant == BEFORE:
        archive = PREVIOUS_KD / data.dataset / 'distill/A8'
        result = reuse(data, init_cfg, BEFORE, archive)
        save_result(data.output, BEFORE, init_cfg, result)
        return result
    intermediate = data.output / 'initial_students'
    intermediate.mkdir(exist_ok=True)
    return train(data, variant, init_cfg, orders, targets, head, intermediate, False, None)


def uncorrected_targets(data, variant, initial):
    if data.cfg['seed'] == 42 and variant == BEFORE:
        source = PREVIOUS_SSL / data.dataset
        if read(source / 'preparation.json')['a8_checkpoint'] != initial:
            raise ValueError(f'Archived uncorrected probabilities have a different initializer for {data.dataset}')
        return data.checked_targets(source / 'calibration_targets.npz', ('u_C6',))['u_C6']
    cache = data.output / 'initial_students' / f'{variant}_probabilities.npz'
    cache.parent.mkdir(exist_ok=True)
    if not cache.is_file():
        model = load_model(initial, data.device)
        z = predict(model, data.tokenizer, data.inputs, data.pool, data.cfg['eval_batch_size'], data.device,
                    data.cfg['bf16'], logit_margin=True)
        data.combine(cache, dict(**data.target_ids(), u_p=expit(z).astype(np.float32)))
    return data.checked_targets(cache, ('u_p',))['u_p']


def run(dataset, seed, methods, device):
    out = ROOT / dataset / f'seed{seed}'
    out.mkdir(parents=True, exist_ok=True)
    pending = [name for name in methods if not (out / name / 'final.json').is_file()]
    if not pending:
        return
    if seed == 42:
        data = CrossFitData(dataset, out, device)
    else:
        data = CrossFitInputs(dataset, out, device, seed)
        data.cfg = dict(read(FOLD_ARCHIVE / dataset / 'config.json')['fold_training'], seed=seed)
        if data.cfg['bf16'] and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
            raise ValueError('CFKD uses the archived BF16 protocol')
        data.tokenize_train()
    cfg = experiment_config(data)
    protocol(out, cfg)
    orders = step_orders(data, cfg['steps'])
    ssl_orders = bucketed_distillation_orders(data, cfg['steps'])
    standard = [name for name in pending if name not in (NO_CF, NO_FEATURE)]
    for variant, names in ((BEFORE, standard), (NO_CF, [NO_CF]), (NO_FEATURE, [NO_FEATURE])):
        names = [name for name in names if name in pending]
        if not names:
            continue
        with (out / 'teachers.lock').open('a') as lock:
            flock(lock, LOCK_EX)
            head, target = get_teacher(data, variant != NO_CF)
        # The shared complete-method initializer is also the Before SSL control.
        with ((out / 'initial.lock').open('a') if variant == BEFORE else nullcontext()) as lock:
            if lock is not None:
                flock(lock, LOCK_EX)
            before = initial_student(data, cfg, variant, head, target, orders)
            if variant == BEFORE:
                init_cfg = stage_config(data, cfg, 'teacher_to_student', True, unlabeled=False)
                save_result(out, BEFORE, init_cfg, before)
            if any(n not in (BEFORE, NO_U) and not (seed == 42 and n == FULL) for n in names):
                target['u_p'] = uncorrected_targets(data, variant, before['checkpoint'])
        del head
        for name in names:
            if name == BEFORE:
                continue
            ssl_cfg = stage_config(data, cfg, 'semi_supervised', variant != NO_FEATURE, initial=before['checkpoint'],
                                   retention=name != NO_L, unlabeled=name != NO_U)
            if seed == 42 and name == FULL:
                saved = reuse(data, ssl_cfg, name, PREVIOUS_SSL / dataset / 'C6')
                save_result(out, name, ssl_cfg, saved)
            else:
                train(data, name, ssl_cfg, ssl_orders, target, None, out, False, None)


def evaluate(dataset, seed, methods, device):
    out = ROOT / dataset / f'seed{seed}'
    pending = [name for name in methods if not (out / name / 'test.json').is_file()]
    if not pending:
        return
    cfg = read(out / 'config.json')['fold_training']
    if cfg['bf16'] and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
        raise ValueError('CFKD evaluation uses the archived BF16 protocol')
    data = CrossFitInputs(dataset, out, device, seed)
    ids = data.splits['test']
    truth = np.asarray([data.rows[i].label for i in ids])
    tokenizer, inputs = tokenize([data.rows[i] for i in ids], cfg['model'], cfg['max_length'])
    for name in pending:
        result = read(out / name / 'final.json')
        validation = result['selected']
        checkpoint = Path(result['checkpoint'])
        if read(checkpoint / 'decision.json')['threshold'] != validation['threshold']:
            raise ValueError(f'Mismatched validation threshold in {checkpoint}')
        if result.get('reused_from'):
            source = (PREVIOUS_SSL if name == FULL else PREVIOUS_KD) / dataset
            if name == FULL:
                archived = read(source / 'evaluation.json')['metrics']
                test, = (r for r in archived if (r['arm'], r['split'], r['stage']) == ('C6', 'test', 'selected'))
            else:
                test = read(source / 'distill/A8/test.json')['selected']
            if (test['threshold'], test['step']) != (validation['threshold'], validation['step']):
                raise ValueError(f'Mismatched archived test result for {name}')
        else:
            model = load_model(checkpoint, device)
            p = predict(model, tokenizer, inputs, list(range(len(ids))), cfg['eval_batch_size'], device, cfg['bf16'])
            test = metrics(truth, p, validation['threshold'])
        write_json(out / name / 'test.json', dict(dataset=dataset, seed=seed, method=name,
                   n=len(ids), positives=int(truth.sum()),
                   **{k: test[k] for k in ('threshold', *CLASSIFICATION_METRICS, 'brier')}))
        print(dataset, seed, name, 'validation/test PR-AUC', validation['pr_auc'], test['pr_auc'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', metavar='dataset')
    parser.add_argument('--seed', nargs='+', type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--evaluate', action='store_true')
    args = parser.parse_args()
    if not set(args.datasets) <= set(DATASETS):
        parser.error(f"datasets must come from {', '.join(DATASETS)}")
    for dataset in args.datasets:
        for seed in args.seed:
            (evaluate if args.evaluate else run)(dataset, seed, args.methods, torch.device(args.device))
