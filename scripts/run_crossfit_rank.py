"""Matched 10% continuation of the selected CFKD Before SSL student."""

import argparse
from contextlib import contextmanager
from fcntl import LOCK_EX, LOCK_UN, flock
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from scripts.crossfit_ssl_data import CrossFitInputs, head_scores, metrics
from scripts.run_baseline_benchmarks import DATASETS, SEEDS, load_model, protocol
from scripts.run_cfkd import BEFORE, FOLD_ARCHIVE, PREVIOUS_KD, PREVIOUS_SSL, ROOT as CFKD
from scripts.run_cfkd import experiment_config, stage_config
from scripts.run_crossfit_risk import ROOT as RISK
from scripts.run_crossfit_ssl import BATCH, step_orders, train
from scripts.run_icvul import CODEBERT, write_json
from scripts.run_label_reuse_probe import ROOT as REUSE
from scripts.run_pnu_representation import read
from src.crossfit_rank import LOCAL, RELATIVE, objective, rank_weights, regions, relative_pairs
from src.crossfit_ssl import logit_gap
from src.model import embed, pad_inputs, predict, tokenize
from src.pnu import sample_schedule

ROOT = Path('results/crossfit_rank')
MAIN = ('cflr', 'cfrst')
CONTROLS = ('pn', 'pnu', 'ssl', 'global_pu', 'local_pn', 'local_pu', 'cfrst_shuffled')
ARMS = MAIN + CONTROLS


@contextmanager
def exclusive(path):
    with path.open('a') as lock:
        flock(lock, LOCK_EX)
        try:
            yield
        finally:
            # Explicit release is needed after a competing open on the shared mount.
            flock(lock, LOCK_UN)


def inputs(dataset, seed, device):
    suffix = Path(dataset) / f'seed{seed}'
    base, out = CFKD/suffix, ROOT/suffix
    data = CrossFitInputs(dataset, out, device, seed)
    cfg = read(base/'config.json')
    data.cfg = cfg['fold_training']
    init = read(base/BEFORE/'config.json')
    before = read(base/BEFORE/'final.json')
    selected = max(before['validation'], key=lambda v: v['pr_auc'])
    checkpoint = Path(before['checkpoint'])
    if (cfg != experiment_config(data) or init != stage_config(data, cfg, 'teacher_to_student', True, unlabeled=False)
            or init['model'] != str(CODEBERT) or init['max_length'] != 512 or seed != init['seed']
            or not init['bf16'] or selected != before['selected'] or not before['reload_exact']
            or before['usage']['label_ignored_draws'] != BATCH*cfg['steps'] or before['usage']['unlabeled_draws']
            or checkpoint.name != f"update_{selected['step']}"
            or read(checkpoint/'decision.json')['threshold'] != selected['threshold']
            or not (checkpoint/'model.safetensors').is_file()):
        raise ValueError(f'Incompatible Before SSL archive in {base}')
    return data, base, checkpoint, cfg


def native(data, base, k, held):
    seed = data.cfg['seed']
    dataset = data.dataset
    if seed == 42:
        fold = read(FOLD_ARCHIVE/dataset/'config.json')
        risk = read(RISK/dataset/'config.json')
        key = ('EA','EB')[k]
        path = Path(fold['encoders'][key])
        if (fold['fold_training'] != data.cfg or risk['encoders'][key] != str(path)
                or risk['unlabeled_count'] != len(data.pool) or risk['fold_training'] != data.cfg):
            raise ValueError('Mismatched branch cache')
        features = (REUSE/dataset/'EA_missing_cls.npz', FOLD_ARCHIVE/dataset/'eb_cls.npz')[k]
    else:
        path = base/'folds'/('A','B')[k]
        features = path.with_name(path.name+'_cls.npz')
        if read(base/'folds/config.json')[('fold_a','fold_b')[k]] != dict(data.cfg, batch_size=(32,16)[k]):
            raise ValueError(f'Wrong fold config in {base}')
    seen = (data.a, data.b)[k]
    usage = read(path.with_name(path.name+'_usage.json'))
    if (set(held) & seen.keys() or set(held) | seen.keys() != data.labels.keys()
            or usage['updates'] != data.cfg['steps'] or usage['prior'] != sum(seen.values())/len(seen)
            or usage['unique_samples']['positive'] != sum(seen.values())
            or usage['unique_samples']['negative'] != len(seen)-sum(seen.values())):
        raise ValueError(f'Wrong training fold for {path}')
    with np.load(features) as cache:
        positions = cache['positions']
        idx = np.searchsorted(positions, held)
        np.testing.assert_array_equal(positions[idx], held)
        left = torch.from_numpy(cache['vectors'][idx])
    model = load_model(path, data.device).eval().requires_grad_(False)
    if seed == 42:
        pool = np.load(RISK/dataset/('ea_u_cls.npy','eb_u_cls.npy')[k], mmap_mode='c')
    else:
        pool = embed(model.roberta, data.tokenizer, data.inputs, data.pool, data.cfg['eval_batch_size'],
                     data.device, data.cfg['bf16'])
    if pool.shape != (len(data.pool), 768) or not np.isfinite(pool).all() or not torch.isfinite(left).all():
        raise ValueError(f'Invalid CLS for {path}')
    pool = torch.from_numpy(pool)
    q_l, q_u = (head_scores(data, model.classifier, x) for x in (left, pool))
    if seed == 42:
        archived = data.checked_targets(PREVIOUS_KD/dataset/'risk/prediction_targets.npz', ['l_fold'])
        np.testing.assert_array_equal(q_l, archived['l_fold'][[data.pos_l[i] for i in held]])
        key = ('u_ta', 'u_tb')[k]
        np.testing.assert_array_equal(q_u, data.checked_targets(PREVIOUS_SSL/dataset/'inputs.npz', [key])[key])
    return regions(q_l, q_u, np.array([data.labels[i] for i in held]), left, pool)


def prepare(data, base, checkpoint):
    start = perf_counter()
    seed = data.cfg['seed']
    origin = PREVIOUS_KD/data.dataset/'distill/pooled_teacher' if seed == 42 else base/'teachers/cross_fitted'
    head = torch.load(origin/'head.pt', map_location='cpu', weights_only=True)
    with safe_open(checkpoint/'model.safetensors', framework='pt') as saved:
        for key, value in head.items():
            torch.testing.assert_close(saved.get_tensor('classifier.'+key), value, atol=0, rtol=0)
    if seed == 42:
        path = PREVIOUS_SSL/data.dataset
        if read(path/'preparation.json')['a8_checkpoint'] != str(checkpoint):
            raise ValueError('Wrong archived teacher')
        teacher = data.checked_targets(path/'calibration_targets.npz', ['u_C6'])['u_C6']
    else:
        if read(base/'initial_students/before_ssl/final.json')['checkpoint'] != str(checkpoint):
            raise ValueError('Wrong initial student')
        teacher = data.checked_targets(base/'initial_students/before_ssl_probabilities.npz', ['u_p'])['u_p']
    gl = np.full((2, len(data.labeled)), -1, dtype=int)
    gu = np.empty((2, len(data.pool)), dtype=int)
    scores = np.empty_like(gu, dtype=float)
    info = {}
    for k, fold in enumerate((data.b, data.a)):
        held = sorted(fold)
        name = ('TA', 'TB')[k]
        print(data.dataset, seed, name, 'held out', len(held), flush=True)
        left, gu[k], scores[k], info[name] = native(data, base, k, held)
        gl[k, [data.pos_l[i] for i in held]] = left
    if not ((gl >= 0).sum(0) == 1).all():
        raise ValueError('Incomplete OOF assignment')
    pairs = {}
    for arm, shuffle in zip(RELATIVE, (None, seed+3)):
        pairs[arm], info[arm] = relative_pairs(gu, scores, teacher, shuffle)
        print(arm, info[arm], flush=True)
    data.combine(data.output/'relations.npz', dict(**data.target_ids(), gl=gl, gu=gu, teacher=teacher, **pairs))
    write_json(data.output/'preparation.json', dict(**info, seconds=perf_counter()-start,
               peak_mib=torch.cuda.max_memory_allocated()/2**20, checkpoint=str(checkpoint)))


def tokens(data):
    # The fixed split and CodeBERT tokenizer are shared by all seeds and both GPUs.
    root = data.output.parent
    path = root/'tokens.npz'
    ids = sorted(data.splits['train']+data.valid+data.splits['test'])
    source = [data.rows[i].source_row for i in ids]
    if not path.exists():
        with exclusive(root/'tokens.lock'):
            if not path.exists():
                _, values = tokenize([data.rows[i] for i in ids], data.cfg['model'], 512)
                data.combine(path, dict(source=source, lengths=np.array(list(map(len,values))),
                                        tokens=np.concatenate(values, dtype=np.int32)))
    with np.load(path) as f:
        np.testing.assert_array_equal(f['source'], source)
        data.inputs = dict(zip(ids, (a.tolist() for a in np.split(f['tokens'], f['lengths'].cumsum()[:-1])), strict=True))
    data.tokenizer = AutoTokenizer.from_pretrained(data.cfg['model'], local_files_only=True)


def schedule(data, arm, steps, cache):
    seed = data.cfg['seed']
    labeled, pool, _ = step_orders(data, steps)
    li = np.searchsorted(data.labeled, labeled)
    ui = np.searchsorted(data.pool, pool)
    w = offset = None
    usage = dict(labeled_distinct=int(np.unique(labeled).size))
    if arm in LOCAL:
        w, offset, coverage = rank_weights(arm, li, ui, cache['gl'], cache['gu'], data.y_labeled)
        usage.update(coverage=coverage, comparisons=int(np.count_nonzero(w)))
    if arm in ('pn','local_pn'):
        pool = pool[:, :0]
    elif arm in RELATIVE:
        pairs = cache[arm]
        if not len(pairs):
            raise ValueError(f'No valid {arm} relations')
        if arm == 'cfrst_shuffled' and len(pairs)>len(cache['cfrst']):
            pairs = pairs[np.random.default_rng(seed+4).permutation(len(pairs))[:len(cache['cfrst'])]]
        order = sample_schedule(np.arange(len(pairs)), BATCH//2, steps, seed+2)
        pool = np.asarray(data.pool)[pairs[order].reshape(steps,BATCH)]
        usage.update(relations=len(pairs), relation_draws=order.size, trained_relations=int(np.unique(order).size))
    elif arm == 'ssl':
        q = cache['teacher']
        eligible = np.flatnonzero(np.maximum(q,1-q) >= .70)
        if not len(eligible):
            raise ValueError('No confident teacher predictions')
        picks = sample_schedule(eligible, BATCH, steps, seed+2)
        pool = np.asarray(data.pool)[picks]
        w = (q[picks] >= .5).astype(np.float32)
        usage.update(eligible=len(eligible), pseudo_positive=int(w.sum()))
    usage.update(unlabeled_draws=pool.size, unlabeled_distinct=int(np.unique(pool).size))
    return (labeled, pool, None), (w, offset), usage


def continuation(model, data, arm, ids, weights, s):
    model.classifier.eval()
    batch = pad_inputs(data.tokenizer, data.inputs, ids).to(data.device)
    with torch.autocast(data.device.type, dtype=torch.bfloat16):
        logits = model(**batch).logits.float()
    w, offset = (torch.as_tensor(a[s], device=data.device) if a is not None else None for a in weights)
    loss, aux = objective(arm, logit_gap(logits), float(data.y_labeled.mean()), w, offset)
    loss.backward()
    return loss, dict(aux=aux.detach()), int(batch['attention_mask'].sum()), batch['input_ids'].numel()


def run(dataset, seed, arms, device):
    out = ROOT/dataset/f'seed{seed}'
    out.mkdir(parents=True, exist_ok=True)
    if all((out/arm/'test.json').exists() for arm in arms):
        return
    data, base, checkpoint, config = inputs(dataset, seed, device)
    tokens(data)
    if not (out/'preparation.json').exists():
        with exclusive(out/'prepare.lock'):
            if not (out/'preparation.json').exists():
                torch.cuda.reset_peak_memory_stats()
                prepare(data, base, checkpoint)
    if read(out/'preparation.json')['checkpoint'] != str(checkpoint):
        raise ValueError('Incompatible preparation')
    with np.load(out/'relations.npz') as cache:
        for key, ids in data.target_ids().items():
            np.testing.assert_array_equal(cache[key], ids)
        for arm in arms:
            with exclusive(out/f'{arm}.lock'):
                folder = out/arm
                if (folder/'test.json').exists():
                    continue
                steps = config['steps']
                orders, weights, usage = schedule(data, arm, steps, cache)
                cfg = dict(data.cfg, model=str(checkpoint), steps=steps, warmup_steps=round(.1*steps),
                           optimizer='AdamW', frozen_head=True, positive_batch=8, negative_batch=8,
                           unlabeled_batch=orders[1].shape[1], arm=arm, validation_selection=config['validation_selection'],
                           threshold_selection=config['threshold_selection'], auxiliary_weight=0 if arm=='pn' else .5,
                           confidence=.70 if arm=='ssl' else None, pn_weight=.5 if arm=='pnu' else 1.)
                if arm == 'local_pu' and (out/'cflr/test.json').is_file():
                    source = out/'cflr'
                    other, coefficients, stats = schedule(data, 'cflr', steps, cache)
                    identical = all(np.array_equal(a,b) for a,b in zip(
                        (*orders[:2],*weights), (*other[:2],*coefficients), strict=True))
                    if identical:
                        saved = read(source/'final.json')
                        if (dict(cfg,arm='cflr') != read(source/'config.json') or stats != usage
                                or any(saved['usage'][k]!=v for k,v in stats.items()) or not saved['reload_exact']):
                            raise ValueError('Incompatible CFLR control')
                        folder.mkdir(exist_ok=True)
                        protocol(folder, cfg)
                        write_json(folder/'final.json',dict(saved,arm=arm,reused_from=str(source)))
                        write_json(folder/'test.json',dict(read(source/'test.json'),method=arm))
                        print(dataset, seed, arm, 'identical batches and coefficients, reusing', source, flush=True)
                        continue
                torch.cuda.reset_peak_memory_stats()
                result = train(data, arm, cfg, orders, weights, None, out, False, None,
                               continuation=continuation, usage=usage)
                selected = result['selected']
                ids = data.splits['test']
                model = load_model(result['checkpoint'], data.device)
                p = predict(model, data.tokenizer, data.inputs, ids, cfg['eval_batch_size'], device, cfg['bf16'])
                del model
                truth = np.array([data.rows[i].label for i in ids])
                np.save(folder/'test.npy', p)
                test = metrics(truth, p, selected['threshold'])
                write_json(folder/'test.json', dict(dataset=dataset, seed=seed, method=arm, n=len(ids),
                           positives=int(truth.sum()), **test))
                print(dataset, seed, arm, test, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', choices=DATASETS, nargs='+')
    parser.add_argument('--seed', type=int, nargs='+', choices=SEEDS, default=SEEDS)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Select one BF16 GPU with CUDA_VISIBLE_DEVICES')
    for seed in args.seed:
        for dataset in args.datasets:
            run(dataset, seed, args.arms, torch.device('cuda:0'))
