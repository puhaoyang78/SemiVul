"""Train PN, PNU and batch-matched PNU with within-fold and cross-fitted distillation."""

import argparse
from fcntl import LOCK_EX, flock
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from scripts.crossfit_ssl_data import CrossFitInputs, fit_head, metrics, pooled_targets
from scripts.run_baseline_benchmarks import SEEDS, load_model, protocol
from scripts.run_cfkd import ROOT as CFKD, experiment_config, stage_config
from scripts.run_crossfit_ssl import DATASETS, atomic_torch, saved_model, step_orders, train
from scripts.run_icvul import write_csv, write_json
from scripts.run_label_reuse_probe import load_features
from scripts.run_mlm_pnu import EPOCHS, ROOT as MLM
from scripts.run_pnu import original_data
from scripts.run_pnu_representation import ROOT as REPRESENTATION, cached_cls, read
from src.model import predict, tokenize
from src.pnu import sample_schedule, train_risk

ROOT = Path('results/matched_pnu_crossfit')
MODES = ('pn', 'pnu', 'matched_pnu')
HEADS = ('within_fold', 'cross_fitted')
FOLDS = ('A', 'B')


def load_inputs(dataset, seed, device):
    out = ROOT / dataset / f'seed{seed}'
    out.mkdir(parents=True, exist_ok=True)
    data = CrossFitInputs(dataset, out, device, seed)
    cfg = read(CFKD / dataset / f'seed{seed}/config.json')
    data.cfg = cfg['fold_training']
    if experiment_config(data) != cfg:
        raise ValueError('The labeled folds or training protocol disagree with CFKD')
    start = MLM / dataset / 'seed42/label5/staged/mlm'
    epochs = read(start.parent / 'mlm_epochs.json')
    train_count = len(data.splits['train'])
    if (len(epochs) != EPOCHS or not (start / 'model.safetensors').is_file()
            or any(e['mlm_draws'] != train_count or e['mlm_distinct'] != train_count for e in epochs)):
        raise ValueError(f'Invalid five-epoch MLM initializer {start}')
    if set(data.pool) & data.labels.keys() or len(data.pool) + len(data.labels) != train_count:
        raise ValueError('PNU must use only the true 90% unlabeled training pool')
    with (out / 'config.lock').open('a') as lock:
        flock(lock, LOCK_EX)
        protocol(out, dict(cfkd=cfg, mlm=str(start), mlm_epochs=EPOCHS, risk_batch=[8, 8, 16],
                           unlabeled_matching='minimize total cosine distance; one-to-one U batch permutation',
                           risk_mixture=[0.5, 0.5], validation_quarters=[25, 50, 75, 100],
                           student_init=data.cfg['model'], student_phase='teacher_to_student'))
    return data, cfg, start


def quarter_callbacks(steps, callback):
    return {ceil(steps*k/4): callback for k in range(1, 5)}


def fold_schedules(data, labels):
    seed, steps = data.cfg['seed'], data.cfg['steps']
    p, n = (sorted(i for i, y in labels.items() if y == k) for k in (1, 0))
    return (sample_schedule(p, 8, steps, seed), sample_schedule(n, 8, steps, seed+1),
            sample_schedule(data.pool, 16, steps, seed+2))


def minimum_matching(n_vectors, u_vectors):
    def unit_means(vectors):
        means = vectors.mean(axis=1, dtype=np.float64)
        norms = np.linalg.norm(means, axis=1, keepdims=True)
        if np.any(norms == 0) or not np.isfinite(norms).all():
            raise ValueError('Nonfinite or zero batch representation')
        return means/norms

    n, u = unit_means(n_vectors), unit_means(u_vectors)
    if len(n) != len(u):
        raise ValueError('The two sides of batch matching must have equal size')
    distance = 1 - np.clip(n @ u.T, -1, 1)
    i, order = linear_sum_assignment(distance)
    np.testing.assert_array_equal(i, np.arange(len(n)))
    np.testing.assert_array_equal(np.sort(order), i)
    ordinary, matched = distance.diagonal(), distance[i, order]
    if matched.sum() > ordinary.sum() + 1e-10:
        raise ValueError('Minimum assignment cost exceeds the natural-order pairing')
    return order, ordinary, matched


def match_batches(data, start):
    out = data.output / 'matching'
    out.mkdir(exist_ok=True)
    cache = out / 'batches.npz'
    if not cache.is_file():
        begin = perf_counter()
        schedules = {fold: fold_schedules(data, labels) for fold, labels in zip(FOLDS, (data.a, data.b))}
        wanted = sorted(set(int(i) for _, n, u in schedules.values() for i in np.r_[n.ravel(), u.ravel()]))
        archive = REPRESENTATION / data.dataset / 'seed42/label5'
        old = read(archive / 'config.json')
        old_cfg = old['classification']
        if (old['start']['mlm5'] != str(start)
                or any(old_cfg[key] != data.cfg[key] for key in ('bf16', 'max_length', 'eval_batch_size'))):
            raise ValueError('Archived MLM CLS source or precision differs')
        _, splits, seed42 = original_data(data.dataset)
        archive_pool = sorted(set(splits['train']) - seed42[5].keys())
        archive_u = sample_schedule(archive_pool, 16, old_cfg['steps'], 44)
        available = sorted(set(splits['valid']) | set(splits['test']) | seed42[5].keys() | set(archive_u.ravel()))
        features, reused = load_features([(archive / 'mlm5_cls.npz', available)], wanted, out / 'mlm_cls.npz',
                                         start, data.tokenizer, data.inputs, data.cfg, data.device)
        matrix = torch.stack([features[i] for i in wanted]).numpy()
        arrays = {}
        for fold, (_, n, u) in schedules.items():
            order, natural, matched = minimum_matching(matrix[np.searchsorted(wanted, n)],
                                                       matrix[np.searchsorted(wanted, u)])
            np.testing.assert_array_equal(np.sort(u[order].ravel()), np.sort(u.ravel()))
            arrays.update({f'{fold}_order': order, f'{fold}_natural': natural, f'{fold}_matched': matched})
        data.combine(cache, arrays)
        write_json(out / 'usage.json', dict(clipped_cosine=True, seconds=perf_counter()-begin,
                                           required_functions=len(wanted), reused_cls=reused,
                                           newly_encoded=len(wanted)-reused))
    with np.load(cache) as stored:
        return {fold: stored[f'{fold}_order'] for fold in FOLDS}


def train_fold(data, mode, fold, labels, start, order):
    out = data.output / mode / 'encoders' / fold
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / 'selected'
    decision = out / 'selection.json'
    risk = 'pn' if mode == 'pn' else 'nnnu'
    cfg = dict(data.cfg, batch_size=16 if mode == 'pn' else 32)
    protocol(out, dict(classification=cfg, fold=fold, objective=risk, mlm=str(start),
                       unlabeled_batch_order='minimum_cosine_assignment' if order is not None else 'native',
                       uses_unlabeled=mode != 'pn'))
    if not decision.is_file():
        validation = []
        margins = [] if mode != 'pn' else None

        def validate_fold(step, model):
            p = predict(model, data.tokenizer, data.inputs, data.valid, cfg['eval_batch_size'],
                        data.device, cfg['bf16'])
            score = dict(step=step, **metrics(data.y_valid, p))
            if not validation or score['pr_auc'] > max(r['pr_auc'] for r in validation):
                saved_model(model, data, checkpoint)
                np.save(out / 'valid.npy', p)
            validation.append(score)
            model.train()
            print(data.dataset, data.cfg['seed'], mode, fold, step, 'validation PR-AUC', score['pr_auc'], flush=True)

        model, header, risks, usage = train_risk(start, data.tokenizer, data.inputs, labels,
                                               data.pool if mode != 'pn' else [], risk, cfg, data.device,
                                               f'{data.dataset}/{mode}/{fold}', unlabeled_batch_order=order,
                                               margins=margins, checkpoints=quarter_callbacks(cfg['steps'], validate_fold))
        write_csv(out / 'risks.csv', ('update', *header), ((i, *row) for i, row in enumerate(risks, 1)))
        if margins is not None:
            np.save(out / 'training_margins.npy', torch.stack(margins).float().cpu().numpy())
        write_json(decision, dict(validation=validation, selected=max(validation, key=lambda r: r['pr_auc']),
                                  checkpoint=str(checkpoint), usage=usage))
        del model
    selected = read(decision)
    if selected['selected'] != max(selected['validation'], key=lambda r: r['pr_auc']):
        raise ValueError(f'Invalid encoder checkpoint selection in {out}')
    return checkpoint


def shared_teacher(data, mode, scheme, features):
    out = data.output / mode / scheme
    out.mkdir(exist_ok=True)
    weight = out / 'head.pt'
    path = out / 'targets.npz'
    selection = out / 'teacher.json'
    keys = ('l_p', 'l_r', 'v_p', 'v_r')
    head = load_model(data.cfg['model'], data.device).classifier.eval().requires_grad_(False)
    if not selection.is_file():
        crossed = scheme == 'cross_fitted'
        joined = {i: features[int((i in data.a) == crossed)][i] for i in data.labeled}
        validation = []
        valid = [torch.stack([f[i] for i in data.valid]) for f in features]

        def validate_head(step, fitted):
            fitted.eval()
            p, _, _ = pooled_targets(data, fitted, *valid, need_repr=False)
            score = dict(step=step, **metrics(data.y_valid, p))
            if not validation or score['pr_auc'] > max(r['pr_auc'] for r in validation):
                atomic_torch(weight, {k: v.cpu() for k, v in fitted.state_dict().items()})
            validation.append(score)
            fitted.train()
            print(data.dataset, data.cfg['seed'], mode, scheme, step,
                  'teacher validation PR-AUC', score['pr_auc'], flush=True)

        fit_head(data, data.labels, joined, f'{mode}/{scheme}', pooled=True,
                 checkpoints=quarter_callbacks(data.cfg['steps'], validate_head))
        head.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True))
        targets = {}
        for prefix, ids in (('l', data.labeled), ('v', data.valid)):
            p, r, _ = pooled_targets(data, head, *(torch.stack([x[i] for i in ids]) for x in features))
            targets.update({f'{prefix}_p': p, f'{prefix}_r': r})
        data.combine(path, dict(**data.target_ids(), **targets))
        selected = max(validation, key=lambda r: r['pr_auc'])
        if metrics(data.y_valid, targets['v_p']) != {k: v for k, v in selected.items() if k != 'step'}:
            raise ValueError('Reloaded shared head predictions disagree with validation selection')
        write_json(selection, dict(validation=validation, selected=selected, checkpoint=str(weight)))
    else:
        head.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True))
    return head, data.checked_targets(path, keys)


def run(data, cfg, start, modes):
    pending = [mode for mode in modes if not all((data.output / mode / s / 'student/final.json').is_file()
                                                 for s in HEADS)]
    if not pending:
        return
    sampled = (sample_schedule(data.pool, 16, data.cfg['steps'], data.cfg['seed']+2)
               if any(m != 'pn' for m in pending) else np.empty(0, dtype=int))
    data.tokenize_train(np.unique(sampled))
    orders = step_orders(data, cfg['steps'])
    positions = sorted(set(data.labeled) | set(data.valid))
    for mode in pending:
        match = match_batches(data, start) if mode == 'matched_pnu' else dict.fromkeys(FOLDS)
        features = []
        for fold, labels in zip(FOLDS, (data.a, data.b), strict=True):
            checkpoint = train_fold(data, mode, fold, labels, start, match[fold])
            features.append(cached_cls(checkpoint.parent / 'labeled_valid_cls.npz', checkpoint, data.tokenizer,
                                       data.inputs, positions, data.cfg, data.device))
        student = stage_config(data, cfg, 'teacher_to_student', True, unlabeled=False)
        for scheme in HEADS:
            out = data.output / mode / scheme
            if (out / 'student/final.json').is_file():
                continue
            head, targets = shared_teacher(data, mode, scheme, features)
            print(data.dataset, data.cfg['seed'], mode, scheme, 'distilling student', flush=True)
            train(data, 'student', student, orders, targets, head, out, False, None)
            del head, targets


def evaluate(data, modes):
    ids = data.splits['test']
    tokenizer, tokens = tokenize([data.rows[i] for i in ids], data.cfg['model'], data.cfg['max_length'])
    inputs = dict(zip(ids, tokens, strict=True))
    truth = np.asarray([data.rows[i].label for i in ids])
    for mode in modes:
        root = data.output / mode
        if all((root / scheme / 'test.json').is_file() for scheme in HEADS):
            continue
        features = []
        for fold in FOLDS:
            out = root / 'encoders' / fold
            vectors = cached_cls(out / 'test_cls.npz', out/'selected', tokenizer, inputs, ids, data.cfg, data.device)
            features.append(torch.stack([vectors[i] for i in ids]))
        for scheme in HEADS:
            out = root / scheme
            if (out / 'test.json').is_file():
                continue
            teacher = read(out / 'teacher.json')
            student = read(out / 'student/final.json')
            head = load_model(data.cfg['model'], data.device).classifier.eval().requires_grad_(False)
            head.load_state_dict(torch.load(teacher['checkpoint'], map_location='cpu', weights_only=True))
            p, _, _ = pooled_targets(data, head, *features, need_repr=False)
            del head
            checkpoint = Path(student['checkpoint'])
            if read(checkpoint / 'decision.json')['threshold'] != student['selected']['threshold']:
                raise ValueError(f'Mismatched threshold in {checkpoint}')
            model = load_model(checkpoint, data.device)
            q = predict(model, tokenizer, inputs, ids, data.cfg['eval_batch_size'], data.device, data.cfg['bf16'])
            del model
            scores = dict(teacher=metrics(truth, p, teacher['selected']['threshold']),
                          student=metrics(truth, q, student['selected']['threshold']))
            write_json(out / 'test.json', dict(**scores, n=len(ids), positives=int(truth.sum())))
            print(data.dataset, data.cfg['seed'], mode, scheme, 'teacher/student test PR-AUC',
                  scores['teacher']['pr_auc'], scores['student']['pr_auc'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--encoders', nargs='+', choices=MODES, default=MODES)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--evaluate', action='store_true')
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_bf16_supported():
        parser.error('The archived training protocol uses BF16 CUDA')
    data, cfg, start = load_inputs(args.dataset, args.seed, device)
    if args.evaluate:
        evaluate(data, args.encoders)
    else:
        run(data, cfg, start, args.encoders)
