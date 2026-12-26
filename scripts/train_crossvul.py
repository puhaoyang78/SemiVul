"""Train from two labeled JSONL files and a local pretrained CodeBERT."""
import argparse
from contextlib import contextmanager
from fcntl import LOCK_EX, LOCK_NB, flock
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

from src.crossvul import configuration, distillation_step, fit_supervised, folds, head_inputs
from src.crossvul import student_batches, student_from_head, targets
from src.data import CODEBERT, DATASETS, RATES, SEEDS, read_functions
from src.evaluation import measures, validation_threshold
from src.io_utils import protocol, read_csv, read_json, write_csv, write_json
from src.model import encode, initialize, pad, predict, schedule, tokenize, update

ROOT = Path('results/vulfold')
METHODS = ('crossvul', 'within', 'ensemble', 'direct', 'unfrozen')


@contextmanager
def exclusive(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        yield


def save_checkpoint(model, path):
    temporary = path.with_name('.'+path.name)
    model.save_pretrained(temporary)
    path.mkdir(exist_ok=True)
    for item in temporary.iterdir():
        item.replace(path/item.name)
    temporary.rmdir()


def predictions(path, rows, scores):
    write_csv(path, ('source_row', 'label', 'probability'),
              ((r.source_row, r.label, float(p)) for r, p in zip(rows, scores, strict=True)))


def train_encoders(out, config, y, in_a, tokenizer, tokens, device):
    for name, mask in [('EA', in_a), ('EB', ~in_a)]:
        folder = out/name
        ids = np.flatnonzero(mask)
        if (folder/'usage.json').exists():
            if not (folder/'model.safetensors').exists():
                raise FileNotFoundError(folder)
            continue
        print('training', name, len(ids), flush=True)
        start = perf_counter()
        net, epochs = fit_supervised(config, name, y, ids, tokenizer, tokens, device)
        torch.cuda.synchronize(device)
        save_checkpoint(net, folder)
        usage = dict(seconds=perf_counter()-start, steps=config[name]['steps'], epochs=epochs, labeled=len(ids),
                     positives=int(y[ids].sum()), prior=float(y[ids].mean()),
                     peak_mib=torch.cuda.max_memory_allocated(device)/2**20)
        write_json(folder/'usage.json', usage)
        del net


def representations(out, config, tokenizer, tokens, device):
    path = out/'representations.pt'
    if path.exists():
        return (*torch.load(path,map_location='cpu',weights_only=True), read_json(out/'features.json')['seconds'])
    start = perf_counter()
    matrices = []
    for name in ('EA', 'EB'):
        net = initialize(out/name, config['seed'], device).eval().requires_grad_(False)
        matrices.append(encode(net, tokenizer, tokens, range(len(tokens)), config['eval_batch_size'],
                               device, config['bf16'], cls=True))
        del net
    torch.save(matrices, out/'representations.tmp')
    result = (*matrices, perf_counter()-start)
    # The timing includes writing both matrices. Keep the cost with the cached data.
    write_json(out/'features.json',dict(seconds=result[-1]))
    (out/'representations.tmp').replace(path)
    return result


@torch.inference_mode()
def direct_targets(out, config, features, in_a, device):
    # Keep the original branch classifiers. Neither teacher predicts its own training fold.
    q = torch.full((len(in_a),), float('nan'))
    for branch, mask, x in [('EA', ~in_a, features[0]), ('EB', in_a, features[1])]:
        ids = np.flatnonzero(mask)
        model = initialize(out/branch, config['seed'], device).eval().requires_grad_(False)
        for batch in torch.as_tensor(ids).split(config['eval_batch_size']):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config['bf16']):
                logits = model.classifier(x[batch].to(device).unsqueeze(1)).float()
            q[batch] = logits.softmax(1)[:,1].cpu()
        del model
    if not torch.isfinite(q).all():
        raise ValueError('Incomplete out-of-fold targets')
    return q


def distill(out, config, head, q, hidden, tokenizer, tokens, valid, validation, device, *, train_head=False):
    start = perf_counter()
    cfg = config['student']
    net = student_from_head(config, head, device, train_head=train_head)
    initial = [p.detach().cpu().clone() for p in net.classifier.parameters()]
    optimized = net if train_head else net.roberta
    optimizer, scheduler = schedule(optimized, cfg)
    checkpoints = {ceil(cfg['steps']*k/4) for k in range(1, 5)}
    order = student_batches(len(tokens), config['seed'])
    if len(order) != cfg['steps'] or any(p.requires_grad != train_head for p in net.classifier.parameters()):
        raise ValueError('Invalid student budget or head update policy')
    history, start_step, elapsed = [], 0, 0.
    resume = out/'resume.pt'
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        net.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['cpu_rng'])
        torch.cuda.set_rng_state(state['cuda_rng'], device)
        history, start_step, elapsed = state['history'], state['step'], state['elapsed']
        del state
    y = np.array([r.label for r in valid])
    for step, ids in enumerate(order[start_step:], start_step+1):
        batch = pad(tokenizer, tokens, ids, device)
        target = hidden[ids].to(device) if hidden is not None else None
        kl, mse = distillation_step(net, batch, q[ids].to(device), target, config['bf16'])
        update(optimized, kl if mse is None else kl+mse, optimizer, scheduler)
        if step % 100 == 0 or step in checkpoints:
            print('student', step, '/', cfg['steps'], 'KL', kl.item(),
                  *(() if mse is None else ('MSE', mse.item())), flush=True)
        if step not in checkpoints:
            continue
        scores = predict(net, tokenizer, validation, range(len(valid)), config['eval_batch_size'], device, config['bf16'])
        record = dict(step=step, **measures(y, scores, validation_threshold(y, scores)))
        if not history or record['pr_auc'] > max(r['pr_auc'] for r in history):
            save_checkpoint(net, out/'student')
            tokenizer.save_pretrained(out/"student")
            predictions(out/'valid.csv', valid, scores)
        history.append(record)
        print('validation', step, record['pr_auc'], flush=True)
        if step < cfg['steps']:
            torch.save(dict(model=net.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                            step=step, elapsed=elapsed+perf_counter()-start, history=history,
                            cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(device)), out/'resume.tmp')
            (out/'resume.tmp').replace(resume)
    best = max(history, key=lambda r: r['pr_auc'])
    del net, optimized, optimizer, scheduler
    net = initialize(out/'student', config['seed'], device).eval()
    changed = any(not torch.equal(p.detach().cpu(), orig)
                  for p, orig in zip(net.classifier.parameters(), initial, strict=True))
    if changed != train_head:
        raise ValueError('Selected classifier does not match the head update policy')
    scores = predict(net, tokenizer, validation, range(len(valid)), config['eval_batch_size'], device, config['bf16'])
    np.testing.assert_array_equal(scores, [float(r['probability']) for r in read_csv(out/'valid.csv')])
    record = dict(selected=best, validation=history, reload_exact=True, seconds=elapsed+perf_counter()-start,
                  steps=len(order), draws=sum(map(len, order)))
    if train_head:
        record.update(student=dict(cfg, mse=float(hidden is not None)), head_updated=changed, head_dropout=False,
                      head_initialization='fresh' if head is None else 'shared')
    return record


def fit(out, dataset, rate, seed, source, train_file, valid_file, method, device):
    if method != 'crossvul' and rate != 10:
        raise ValueError('Ablations use 10% labels')
    train, valid = read_functions(train_file), read_functions(valid_file)
    if {r.source_row for r in train} & {r.source_row for r in valid}:
        raise ValueError('Overlapping train and validation rows')
    y = np.array([r.label for r in train])
    config = configuration(dataset, rate, y, seed, source)
    config.update(torch=str(torch.__version__), transformers=transformers.__version__)
    protocol(out, config)
    in_a = folds(y, seed)
    assigned = [(r.source_row, r.label, 'A' if flag else 'B') for r, flag in zip(train, in_a, strict=True)]
    if (out/'folds.csv').exists():
        if assigned != [(int(r['source_row']), int(r['label']), r['fold']) for r in read_csv(out/'folds.csv')]:
            raise ValueError('Different labels or folds for existing run')
    else:
        write_csv(out/'folds.csv', ('source_row', 'label', 'fold'), assigned)
    folder = out/method
    folder.mkdir(exist_ok=True)
    if (folder/'training.json').exists():
        return
    if method in ('ensemble','within','unfrozen') and not (out/'crossvul/training.json').exists():
        raise ValueError('Run CrossVul for the same budget before its matched ablations')
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    run_start = start = perf_counter()
    tokenizer, tokens = tokenize(train, source)
    _, validation = tokenize(valid, source)
    preparation = perf_counter()-start
    train_encoders(out, config, y, in_a, tokenizer, tokens, device)
    encoder_usage = [read_json(out/name/'usage.json') for name in ('EA','EB')]
    encoder_seconds = sum(r['seconds'] for r in encoder_usage)
    if method == 'ensemble':
        teacher = read_json(out/'crossvul/training.json')
        start = perf_counter()
        scores, _ = ensemble(out, config, tokenizer, validation, device)
        truth = np.array([r.label for r in valid])
        best = measures(truth, scores, validation_threshold(truth, scores))
        predictions(folder/'valid.csv', valid, scores)
        record = dict(selected=best, steps=0, draws=0, seconds=perf_counter()-start,
                      head_seconds=teacher['head_seconds'], head_epochs=teacher['head_epochs'],
                      features_seconds=teacher['features_seconds'])
    else:
        if method == 'direct':
            left, right, features_seconds = representations(out, config, tokenizer, tokens, device)
            start = perf_counter()
            q = direct_targets(out, config, (left,right), in_a, device)
            del left, right
            write_csv(folder/'targets.csv', ('source_row','teacher','probability'),
                      ((r.source_row, 'EB' if flag else 'EA', float(p))
                       for r,flag,p in zip(train,in_a,q,strict=True)))
            head, hidden = None, None
            cost = dict(features_seconds=features_seconds, head_seconds=0., target_seconds=perf_counter()-start,
                        teacher='original opposite-fold encoder and classifier')
        else:
            source_folder = out/'crossvul' if method=='unfrozen' else folder
            if not (source_folder/'targets.json').exists():
                if method=='unfrozen':
                    raise ValueError('Missing shared targets')
                left, right, features_seconds = representations(out, config, tokenizer, tokens, device)
                start = perf_counter()
                features = head_inputs(left, right, in_a, within=method == 'within')
                head, epochs = fit_supervised(config, 'head', y, np.arange(len(train)), tokenizer,
                                              tokens, device, features=features)
                torch.cuda.synchronize(device)
                torch.save(head.state_dict(), folder/'head.pt')
                head_seconds = perf_counter()-start
                del features
                start = perf_counter()
                q, hidden = targets(head, left, right, config, device)
                torch.save((q, hidden), folder/'targets.pt')
                cost = dict(features_seconds=features_seconds, head_seconds=head_seconds,
                            head_epochs=epochs, target_seconds=perf_counter()-start)
                write_json(folder/'targets.json', cost)
                del left, right
            else:
                cost = read_json(source_folder/'targets.json')
                head = initialize(config['model'], seed, device).classifier.eval().requires_grad_(False)
                head.load_state_dict(torch.load(source_folder/'head.pt', map_location='cpu', weights_only=True))
                q, hidden = torch.load(source_folder/'targets.pt', map_location='cpu', weights_only=True)
        record = distill(folder, config, head, q, hidden, tokenizer, tokens, valid, validation, device,
                         train_head=method in ('direct','unfrozen'))
        record.update(cost)
    record.update(method=method, encoder_seconds=encoder_seconds, preparation_seconds=preparation,
                  head_prior=float(y.mean()), execution_seconds=perf_counter()-run_start,
                  peak_mib=max(torch.cuda.max_memory_allocated(device)/2**20, *(r['peak_mib'] for r in encoder_usage)),
                  gpu=torch.cuda.get_device_name(device))
    record['total_seconds'] = sum(record[k] for k in ('encoder_seconds', 'head_seconds', 'features_seconds',
                                 'seconds', 'preparation_seconds')) + record.get('target_seconds', 0.)
    write_json(folder/'training.json', record)
    (folder/'resume.pt').unlink(missing_ok=True)


def ensemble(out, config, tokenizer, tokens, device):
    shared = torch.load(out/'crossvul/head.pt', map_location='cpu', weights_only=True)
    scores = []
    for name in ('EA', 'EB'):
        model = initialize(out/name, config['seed'], device).eval().requires_grad_(False)
        model.classifier.load_state_dict(shared)
        scores.append(encode(model, tokenizer, tokens, range(len(tokens)), config['eval_batch_size'],
                             device, config['bf16']))
        parameters = 2*sum(p.numel() for p in model.roberta.parameters())+sum(p.numel() for p in model.classifier.parameters())
        del model
    return ((scores[0]+scores[1])/2).double().numpy(), parameters


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--seed', type=int, required=True, choices=SEEDS)
    parser.add_argument('--percent', type=int, required=True, choices=RATES)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--valid', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=CODEBERT)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--method', choices=METHODS, default='crossvul')
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Select one BF16 GPU')
    with exclusive(args.output):
        fit(args.output, args.dataset, args.percent, args.seed, args.model, args.train, args.valid,
            args.method, torch.device('cuda:0'))
