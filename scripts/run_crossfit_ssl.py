"""Train and evaluate standalone cross-fitted distillation and prediction-powered CodeBERT models."""

import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from scripts.crossfit_ssl_data import CrossFitData, auxiliary_predictions, metrics, pooled_teacher
from scripts.run_baseline_benchmarks import load_model, protocol, save
from scripts.run_crossfit_risk import shuffled_indices
from scripts.run_icvul import write_csv, write_json
from scripts.run_pnu import DATASETS
from scripts.run_pnu_representation import read
from src.crossfit_ssl import (STATE_ADAPTIVE, PowerEMA, conditional_distillation, distillation, head_outputs,
                              prediction_risk, probability_distillation)
from src.model import adamw_schedule, batches, length_groups, pad_inputs, predict, tokenize
from src.pnu import sample_schedule

ROOT = Path('results/crossfit_ssl')
DISTILL = ('A5', 'A6', 'A7', 'A8')
RISK = tuple(f'B{i}' for i in range(14))
BOUNDED = RISK[7:10]
STATE_EXPERIMENT = (*STATE_ADAPTIVE, 'B13')
CORRECTION_ARMS = ('C1', 'C2_TA', 'C2_TB', 'C3', 'C4', 'C5', 'C6')
NO_U = ('A8', 'B0', 'B11')
BATCH = 32


def atomic_torch(path, value):
    temp = path.with_suffix('.tmp')
    torch.save(value, temp)
    temp.replace(path)


def forward(model, batch, micro_batch):
    def encode(input_ids, attention_mask):
        cls = model.roberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return cls, *head_outputs(model.classifier, cls)

    ids, mask = batch['input_ids'], batch['attention_mask']
    if 0 < micro_batch < len(ids):
        outputs = [checkpoint(encode, x, m, use_reentrant=False) for x, m in
                   zip(ids.split(micro_batch), mask.split(micro_batch), strict=True)]
        return tuple(torch.cat(parts) for parts in zip(*outputs, strict=True))
    return encode(ids, mask)


def distill_loss(arm, cls, logits, representation, probability, target, *, feature=True):
    if not feature:
        loss = probability_distillation(logits, probability)
        return loss, dict(kl=loss.detach())
    kl, mse = distillation(logits, representation, probability, target)
    norms = [torch.autograd.grad(loss, cls, retain_graph=True)[0].detach().float().norm() for loss in (kl, mse)]
    loss = kl if arm == 'A5' else mse if arm == 'A6' else kl + mse
    return loss, dict(kl=kl.detach(), mse=mse.detach(), cls_kl_gradient=norms[0], cls_mse_gradient=norms[1])


def semi_supervised_distill_step(model, data, cfg, targets, labeled, unlabeled):
    model.classifier.eval()
    info, tokens, padded = {}, 0, 0
    second = ('repeat', unlabeled, data.pos_l) if cfg.get('repeat_labeled') else ('unlabeled', unlabeled, data.pos_u)
    for part, ids, positions in (('labeled', labeled, data.pos_l), second):
        if ids is None:
            continue
        batch = pad_inputs(data.tokenizer, data.inputs, ids).to(data.device)
        idx = [positions[i] for i in ids]
        key = 'u_p' if part == 'unlabeled' else 'l_p'
        if part == 'repeat' and 'repeat_p' in targets:
            key = 'repeat_p'
        p = torch.from_numpy(targets[key][idx]).to(data.device)
        feature = part == 'labeled' and cfg.get('feature_distillation', True)
        with torch.autocast(data.device.type, dtype=torch.bfloat16, enabled=cfg['bf16']):
            if feature:
                _, logits, representation, _ = forward(model, batch, cfg['micro_batch'])
            else:
                logits = model(**batch).logits.float()
        if cfg.get('conditional'):
            if (labeled is None) == (unlabeled is None) or feature:
                raise ValueError('Conditional transfer needs exactly one input source and soft targets')
            loss, stats = conditional_distillation(logits, p, cfg['conditional'])
            loss.backward()
            return loss.detach(), stats, int(batch['attention_mask'].sum()), batch['input_ids'].numel()
        if feature:
            r = torch.from_numpy(targets['l_r'][idx]).to(data.device)
            kl, mse = distillation(logits, representation, p, r)
            (kl + mse).backward()
            info['labeled_kl'] = kl.detach()
            info['labeled_mse'] = mse.detach()
        else:
            kl = probability_distillation(logits, p)
            kl.backward()
            info[f'{part}_kl'] = kl.detach()
        tokens += int(batch['attention_mask'].sum())
        padded += batch['input_ids'].numel()
    return sum(info.values()), info, tokens, padded


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def benchmark(models, data):
    ids = data.valid[:128]
    args = (data.tokenizer, data.inputs, ids, data.cfg['eval_batch_size'], data.device, data.cfg['bf16'])
    for model in models:
        predict(model, *args)
    sync(data.device)
    start = perf_counter()
    for _ in range(3):
        for model in models:
            predict(model, *args)
    sync(data.device)
    return dict(parameters=sum(p.numel() for m in models for p in m.parameters()),
                latency_ms_per_function=1000 * (perf_counter() - start) / (3 * len(ids)), benchmark_count=len(ids))


@torch.inference_mode()
def validate(model, data, ids, teacher):
    if teacher is None:
        p = predict(model, data.tokenizer, data.inputs, ids, data.cfg['eval_batch_size'], data.device, data.cfg['bf16'])
        return p, {}
    model.eval()
    positions = {i: j for j, i in enumerate(data.valid)}
    predicted = {}
    sums = np.zeros(2)
    for group, batch in batches(data.tokenizer, data.inputs, ids, data.cfg['eval_batch_size'], data.device):
        with torch.autocast(data.device.type, dtype=torch.bfloat16, enabled=data.cfg['bf16']):
            _, logits, r, _ = forward(model, batch, 0)
        index = [positions[i] for i in group]
        q = torch.from_numpy(teacher['v_p'][index]).to(data.device)
        t = torch.from_numpy(teacher['v_r'][index]).to(data.device)
        kl, mse = distillation(logits, r, q, t)
        sums += len(group) * np.asarray([kl.item(), mse.item()])
        predicted.update(zip(group, logits.softmax(1)[:, 1].cpu().tolist(), strict=True))
    p = np.asarray([predicted[i] for i in ids])
    q = teacher['v_p'][[positions[i] for i in ids]]
    correlation = float(np.corrcoef(p, q)[0, 1]) if p.std() and q.std() else None
    return p, dict(teacher_kl=float(sums[0] / len(ids)), teacher_repr_mse=float(sums[1] / len(ids)),
                   teacher_correlation=correlation)


def saved_model(model, data, path):
    save(model, path)
    data.tokenizer.save_pretrained(path)


def verify_saved(path, data, ids, expected):
    reloaded = load_model(path, data.device)
    p = predict(reloaded, data.tokenizer, data.inputs, ids, data.cfg['eval_batch_size'], data.device, data.cfg['bf16'])
    np.testing.assert_array_equal(p, expected)
    return reloaded


def step_orders(data, steps):
    seed = data.cfg['seed']
    p, n = (sorted(i for i, y in data.labels.items() if y == value) for value in (1, 0))
    l = np.concatenate((sample_schedule(p, 8, steps, seed), sample_schedule(n, 8, steps, seed + 1)), axis=1)
    u = np.random.default_rng(seed + 2).permutation(data.pool)
    total = steps * BATCH
    if total > len(u):
        u = np.concatenate((u, u[:total - len(u)]))
    return l, u[:total].reshape(steps, BATCH), sample_schedule(data.labeled, BATCH, steps, seed + 2)


def bucketed_distillation_orders(data, steps):
    labeled, unlabeled, labeled_only = step_orders(data, steps)
    order = []
    for seed, batches in enumerate((unlabeled, labeled_only), data.cfg['seed'] + 4):
        groups = length_groups(batches.ravel(), lambda i: len(data.inputs[i]), BATCH)
        order.append(np.asarray(groups)[np.random.default_rng(seed).permutation(len(groups))])
    return labeled, *order


def compact_history(history):
    rows = []
    for phase, block in enumerate(np.array_split(np.arange(len(history)), 4), 1):
        entries = [history[j] for j in block]
        if not entries:
            continue
        row = dict(quarter=phase, updates=len(entries))
        for key in entries[0]:
            if key == 'step':
                continue
            values = np.asarray([r[key] for r in entries])
            row[key] = float(values.max() if key == 'max_abs_logit' else values.mean())
        rows.append(row)
    return rows


def train(data, arm, cfg, orders, targets, head, output, smoke, stop_after, *, continuation=None, usage=None):
    directory = output / arm
    directory.mkdir(exist_ok=True)
    decision = directory / 'final.json'
    class_error = None
    if arm in BOUNDED:
        cfg = dict(cfg, auxiliary_loss='twice_expected_bernoulli_squared_error',
                   correction='none' if arm == 'B8' else 'out_of_fold',
                   unlabeled_pairing='within_batch_derangement' if arm == 'B9' else 'same_function')
    if arm in STATE_EXPERIMENT:
        cfg = dict(cfg, auxiliary_loss='none' if arm == 'B11' else 'soft_bce',
                   correction={'B12': 'state_adaptive_class_mean', 'B13': 'out_of_fold'}.get(arm, 'state_adaptive'),
                   unlabeled_pairing={'B11': 'none', 'B13': 'within_batch_derangement'}.get(arm, 'same_function'))
        if arm == 'B12':
            errors = np.abs(targets['l_fold'] - data.y_labeled)
            means = [float(errors[data.y_labeled == y].mean()) for y in (0, 1)]
            cfg['class_mean_oof_error'] = dict(negative=means[0], positive=means[1])
            class_error = torch.tensor(means, dtype=torch.float32, device=data.device)
    if arm in ('B9', 'B13'):
        cfg['pairing_seed_start'] = cfg['seed'] + 3
    protocol(directory, cfg)
    if decision.is_file():
        return read(decision)
    phase = cfg.get('distillation_phase')
    is_distill = arm.startswith('A') or phase == 'teacher_to_student'
    is_correction = arm in CORRECTION_ARMS or phase == 'semi_supervised'
    labeled_distillation = arm == 'A8' or phase == 'teacher_to_student' or (
        is_correction and cfg.get('labeled_retention', True))
    uses_u = arm not in NO_U and phase != 'teacher_to_student' and cfg.get('unlabeled_distillation', True)
    torch.manual_seed(cfg['seed'])
    model = load_model(cfg['model'], data.device)
    if is_distill or (is_correction and head is not None):
        model.classifier.load_state_dict(head.state_dict())
    if is_distill or is_correction or continuation:
        model.classifier.requires_grad_(False)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer, scheduler = adamw_schedule(parameters, cfg)
    ema = PowerEMA()
    history, phases, initial_step, elapsed = [], [], 0, 0.
    path = directory / 'resume.pt'
    if path.is_file():
        state = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        ema.state = {k: v.to(data.device) if torch.is_tensor(v) else v for k, v in state['ema'].items()}
        history, phases, initial_step, elapsed = state['history'], state['phases'], state['step'], state['seconds']
        torch.set_rng_state(state['cpu_rng'])
        if data.device.type == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'], data.device)
        del state
        print(data.dataset, arm, 'resuming from update', initial_step, flush=True)
    stage_steps = {math.ceil(cfg['steps'] * k / 4): k * 25 for k in range(1, 5)}
    ids = data.valid[:256] if smoke else data.valid
    ty = data.y_valid[:len(ids)]
    labeled, unlabeled, labeled_only = orders
    prior = float(data.y_labeled.mean())
    start = perf_counter()
    for s in range(initial_step, cfg['steps']):
        step = s + 1
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if continuation:
            loss, info, tokens, padded_tokens = continuation(
                model, data, arm, np.r_[labeled[s], unlabeled[s]], targets, s)
        elif is_correction:
            loss, info, tokens, padded_tokens = semi_supervised_distill_step(
                model, data, cfg, targets, labeled_only[s] if labeled_distillation else None,
                unlabeled[s] if uses_u or cfg.get('repeat_labeled') else None)
        elif is_distill:
            model.classifier.eval()
            batch_ids = labeled_only[s] if labeled_distillation else unlabeled[s]
            lookup = data.pos_l if labeled_distillation else data.pos_u
            prefix = 'l' if labeled_distillation else 'u'
            target_index = [lookup[i] for i in batch_ids]
            p, r = (torch.from_numpy(targets[f'{prefix}_{k}'][target_index]).to(data.device) for k in ('p', 'r'))
        else:
            batch_ids = labeled[s] if arm in NO_U else np.r_[labeled[s], unlabeled[s]]
            y = torch.tensor([data.labels[i] for i in labeled[s]], dtype=torch.float32, device=data.device)
            q_l = q_u = None
            if arm not in ('B0', 'B1', 'B2', 'B8', 'B12'):
                key = {'B3': 'in', 'B6': 'enhanced'}.get(arm, 'fold')
                q_l = torch.from_numpy(targets[f'l_{key}'][[data.pos_l[i] for i in labeled[s]]]).to(data.device)
            if arm not in NO_U and arm != 'B1':
                key = 'enhanced' if arm == 'B6' else 'native'
                u_targets = targets[f'u_{key}'][[data.pos_u[i] for i in unlabeled[s]]]
                if arm in ('B9', 'B13'):
                    u_targets = u_targets[shuffled_indices(len(u_targets), cfg['pairing_seed_start'] + s)]
                q_u = torch.from_numpy(u_targets).to(data.device)
        if not is_correction and not continuation:
            batch = pad_inputs(data.tokenizer, data.inputs, batch_ids).to(data.device)
            with torch.autocast(data.device.type, dtype=torch.bfloat16, enabled=cfg['bf16']):
                cls, logits, representation, h = forward(model, batch, cfg['micro_batch'])
            if is_distill:
                loss, info = distill_loss(arm, cls, logits, representation, p, r,
                                          feature=cfg.get('feature_distillation', True))
            else:
                loss, info = prediction_risk(arm, logits, h, y, prior, q_l, q_u, data.pnu_mode, ema, class_error)
            loss.backward()
            tokens = int(batch['attention_mask'].sum())
            padded_tokens = batch['input_ids'].numel()
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.)
        log = dict(step=step, loss=loss.detach(), gradient_norm=grad_norm.detach(), negative_objective=(loss.detach() < 0).float(),
                   tokens=tokens, padded_tokens=padded_tokens, **info)
        values = torch.stack([torch.as_tensor(v, device=data.device, dtype=torch.float64) for v in log.values()]).cpu().tolist()
        if not np.isfinite(values).all():
            write_json(directory / 'failure.json', dict(step=step, reason='nonfinite loss, gradients or diagnostics'))
            raise FloatingPointError(f'{data.dataset}/{arm}: nonfinite training values at {step}')
        history.append(dict(zip(log, values, strict=True)))
        optimizer.step()
        scheduler.step()
        if step % 50 == 0 or step in stage_steps:
            recent = history[-min(50, len(history)):]
            print(data.dataset, arm, step, '/', cfg['steps'], 'mean loss', np.mean([r['loss'] for r in recent]), flush=True)
        if step in stage_steps:
            score, extra = validate(model, data, ids, targets if is_distill else None)
            phase_path = directory / f'update_{step}'
            saved_model(model, data, phase_path)
            np.save(phase_path / 'validation.npy', score)
            measured = metrics(ty, score)
            write_json(phase_path / 'decision.json', dict(threshold=measured['threshold']))
            phases.append(dict(step=step, training_percent=stage_steps[step], **measured, **extra))
            write_json(directory / 'validation.json', phases)
            print(data.dataset, arm, f"validation PR-AUC {phases[-1]['pr_auc']:.6f}", flush=True)
        if step % 1000 == 0 or step in stage_steps or step == stop_after:
            sync(data.device)
            atomic_torch(path, dict(step=step, model=model.state_dict(), optimizer=optimizer.state_dict(),
                                    scheduler=scheduler.state_dict(), ema=ema.state, history=history, phases=phases,
                                    seconds=elapsed + perf_counter()-start, cpu_rng=torch.get_rng_state(),
                                    cuda_rng=torch.cuda.get_rng_state(data.device) if data.device.type == 'cuda' else None))
            write_csv(directory / 'updates.csv', tuple(history[0]), (r.values() for r in history), lineterminator='\n')
        if stop_after is not None and step == stop_after and step < cfg['steps']:
            return None

    best = max(phases, key=lambda r: r['pr_auc'])
    selected = directory / f"update_{best['step']}"
    expected = np.load(selected / 'validation.npy')
    del model, optimizer, scheduler
    reloaded = verify_saved(selected, data, ids, expected)
    inference = benchmark([reloaded], data)
    result = dict(dataset=data.dataset, arm=arm, selected=best, last=phases[-1], validation=phases,
                  checkpoint=str(selected), reload_exact=True, usage=dict(seconds=elapsed + perf_counter()-start,
                  steps=cfg['steps'], labeled_draws=0 if is_distill or is_correction else cfg['steps']*16,
                  unlabeled_draws=cfg['steps']*32 if uses_u else 0,
                  unlabeled_distinct=int(np.unique(unlabeled).size) if uses_u else 0,
                  label_ignored_draws=cfg['steps']*32 if labeled_distillation else 0,
                  unpadded_tokens=int(sum(r['tokens'] for r in history)), quarter_means=compact_history(history)),
                  inference=inference)
    if cfg.get('repeat_labeled'):
        result['usage'].update(label_ignored_draws=2*BATCH*cfg['steps'], unlabeled_draws=0, unlabeled_distinct=0)
    if usage is not None:
        result['usage'].update(usage, peak_mib=torch.cuda.max_memory_allocated(data.device)/2**20)
    write_json(decision, result)
    path.unlink(missing_ok=True)
    return result


def distill_controls(data, head, output):
    for arm, key in [('A0', 'supervised_10'), ('A1', 'frozen_10'), ('A2', 'cross_ensemble'), ('A3', 'pooled_cls')]:
        directory = output / arm
        directory.mkdir(exist_ok=True)
        path = directory / 'final.json'
        if path.is_file():
            continue
        if arm == 'A3':
            models = [load_model(p, data.device) for p in data.encoders]
            for model in models:
                model.classifier.load_state_dict(head.state_dict())
            inference = benchmark(models, data)
            del models, model
        else:
            inference = None
        score = np.asarray([float(r[key + '_overall']) for r in data.previous])
        measured = metrics(data.y_valid, score)
        write_json(path, dict(dataset=data.dataset, arm=arm, selected=measured, last=measured,
                              inference=inference, source=str(data.archive / 'validation_predictions.csv')))
    directory = output / 'A4'
    directory.mkdir(exist_ok=True)
    path = directory / 'final.json'
    if not path.is_file():
        model, other = (load_model(p, data.device) for p in data.encoders)
        with torch.no_grad():
            parameters = dict(other.roberta.named_parameters())
            for name, p in model.roberta.named_parameters():
                p.copy_((p + parameters[name]) / 2)
        del other, parameters, p
        model.classifier.load_state_dict(head.state_dict())
        score, _ = validate(model, data, data.valid, None)
        checkpoint_path = directory / 'model'
        saved_model(model, data, checkpoint_path)
        del model
        model = verify_saved(checkpoint_path, data, data.valid, score)
        measured = metrics(data.y_valid, score)
        write_json(checkpoint_path / 'decision.json', dict(threshold=measured['threshold']))
        write_json(path, dict(dataset=data.dataset, arm='A4', selected=measured, last=measured,
                              checkpoint=str(checkpoint_path), reload_exact=True, inference=benchmark([model], data)))


def run(dataset, idea, args):
    choice = DISTILL if idea == 'distill' else RISK
    arms = choice if args.arms is None else args.arms
    if not set(arms) <= set(choice):
        raise ValueError(f'Invalid arms for {idea}: {arms}')
    root = ROOT / dataset / idea
    root.mkdir(parents=True, exist_ok=True)
    output = root / 'smoke' if args.smoke else root
    output.mkdir(exist_ok=True)
    if all((output / arm / 'final.json').is_file() for arm in arms) and (idea == 'risk' or args.smoke
            or all((output / f'A{i}' / 'final.json').is_file() for i in range(5))):
        print(dataset, idea, 'requested runs already complete', flush=True)
        return
    data = CrossFitData(dataset, root, torch.device(args.device))
    steps = 4 if args.smoke else math.ceil(len(data.pool) / BATCH)
    cfg = dict(data.cfg, steps=steps, warmup_steps=round(.1 * steps), micro_batch=args.micro_batch,
               positive_batch=8, negative_batch=8, unlabeled_batch=32, train_pool=len(data.pool),
               pnu_mode=data.pnu_mode, fold_sizes=[len(data.a), len(data.b)], encoder_checkpoints=list(map(str, data.encoders)),
               selection='validation PR-AUC, earliest tie; threshold from validation max MCC',
               temperature=1., fixed_weight=.5, ema_decay=.95, ema_epsilon=1e-12, smoke=args.smoke)
    orders = step_orders(data, steps)
    if idea == 'distill':
        head, targets = pooled_teacher(data)
        if not args.smoke:
            distill_controls(data, head, output)
    else:
        head, targets = None, auxiliary_predictions(data) if any(a not in ('B0', 'B1') for a in arms) else None
    failures = []
    for arm in arms:
        try:
            train(data, arm, cfg, orders, targets, head, output, args.smoke, args.stop_after)
        except FloatingPointError as exc:
            print(str(exc), flush=True)
            failures.append(arm)
    if failures:
        raise FloatingPointError(f'{dataset}/{idea}: failed objectives {failures}')


def inference(checkpoint_path, code_path, device):
    from types import SimpleNamespace

    tokenizer, inputs = tokenize([SimpleNamespace(code=Path(code_path).read_text())], checkpoint_path, 512)
    model = load_model(checkpoint_path, device)
    score = predict(model, tokenizer, inputs, [0], 1, device, device.type == 'cuda' and torch.cuda.is_bf16_supported())
    checkpoint_path = Path(checkpoint_path)
    final = checkpoint_path.parent / 'final.json'
    output = dict(probability=float(score[0]))
    if (checkpoint_path / 'decision.json').is_file():
        threshold = read(checkpoint_path / 'decision.json')['threshold']
        output.update(threshold=threshold, prediction=int(score[0] >= threshold))
    elif final.is_file():
        report = read(final)
        chosen = report.get('validation', [report['selected']])
        phase = next((r for r in chosen if Path(checkpoint_path).name == f"update_{r.get('step')}"), report['selected'])
        output.update(threshold=phase['threshold'], prediction=int(score[0] >= phase['threshold']))
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('idea', choices=('distill', 'risk', 'predict'))
    parser.add_argument('datasets', metavar='dataset', nargs='*')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--arms', nargs='+')
    parser.add_argument('--micro-batch', type=int, default=0, help='Checkpoint each chunk; loss uses the full effective batch.')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--checkpoint')
    parser.add_argument('--code-file')
    args = parser.parse_args()
    if args.idea == 'predict':
        if not args.checkpoint or not args.code_file:
            parser.error('predict requires --checkpoint and --code-file')
        inference(args.checkpoint, args.code_file, torch.device(args.device))
    elif not args.datasets or not set(args.datasets) <= set(DATASETS):
        parser.error(f"provide at least one dataset from {', '.join(DATASETS)}")
    else:
        for dataset in args.datasets:
            run(dataset, args.idea, args)
