"""Validate four checkpoints (five for full supervision) before a single independent test."""
import argparse
import os
import random
from fcntl import LOCK_EX, LOCK_NB, flock
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import torch
import transformers
from torch.nn import functional as F

from scripts.formal_data import ARCHIVE, ROOT, finish, read_data
from src.data import CODEBERT, DATASETS, RATES, SEEDS
from src.evaluation import measures, validation_threshold
from src.io_utils import protocol, read_json, write_csv, write_json
from src.model import encode, initialize, pad, predict, schedule, tokenize, update
from src.semisupervised import knn_graph, pnu_batches, pnu_risk, propagate, sample_schedule

REPLAY = ('supervised','standard')
ARMS = (*REPLAY,'pnu','lp','full')
POLICY = 'max_valid_pr_auc_earliest'


def output(dataset, seed, rate, arm):
    root = ROOT/dataset/f'seed{seed}'
    return root/arm if rate == 100 else root/f'label{rate}'/arm


def configuration(dataset, seed, rate, arm, n, labels, source=None):
    large = dataset=='diversevul'
    batch = 32 if large or arm=='pnu' else 16
    cfg = dict(dataset=dataset, seed=seed, percent=rate, arm=arm, model=str(CODEBERT),
               max_length=512, batch_size=batch, eval_batch_size=batch*4, bf16=True,
               learning_rate=2e-5, weight_decay=.01, clip_grad=1., train_size=n,
               labeled=len(labels), positive=sum(labels.values()), torch=str(torch.__version__),
               transformers=transformers.__version__, selection=POLICY)
    if arm=='full':
        cfg.update(epochs=5, epoch_steps=ceil(n/batch), steps=5*ceil(n/batch), length_buckets=True)
    elif arm=='pnu':
        cfg.update(steps=2443 if large else 359, prior=sum(labels.values())/len(labels),
                   pnu_weight=.5, composition=[8,8,16])
    else:
        cfg.update(steps=256, rounds=3, teacher=source['teacher'], teacher_updates=source['teacher_updates'])
        if arm=='lp':
            cfg.update(labeled_per_batch=batch//2, k=50, gamma=3, alpha=.99,
                       cg_iterations=20, scipy=scipy.__version__)
    cfg['warmup_steps'] = round(.1*cfg['steps'])
    return cfg


def candidate_steps(cfg):
    if cfg['arm']=='full':
        return [cfg['epoch_steps']*i for i in range(1,cfg['epochs']+1)]
    if cfg['arm']=='pnu':
        return [ceil(cfg['steps']*i/4) for i in range(1,5)]
    return [cfg['teacher_updates']+i*cfg['steps'] for i in range(cfg['rounds']+1)]


def replay_paths(cfg):
    root = ARCHIVE/cfg['dataset']/f"seed{cfg['seed']}"/f"label{cfg['percent']}"
    name = cfg['arm']
    return [Path(cfg['teacher']), root/f'{name}_round01', root/f'{name}_round02',
            root/('supervised' if name=='supervised' else 'standard_round03')]


def full_epoch(ids, inputs, batch, rng):
    order = rng.permutation(ids).tolist()
    groups = []
    for start in range(0, len(order), 32*batch):
        block = sorted(order[start:start+32*batch], key=lambda i:len(inputs[i]))
        groups.extend(block[i:i+batch] for i in range(0, len(block), batch))
    rng.shuffle(groups)
    return groups


def optimize(model, tokens, batches, device, cfg, optim, *, labels=None, weights=None):
    tokenizer, inputs = tokens
    model.train()
    risks = []
    for step, ids in enumerate(batches, 1):
        batch = pad(tokenizer, inputs, ids, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg['bf16']):
            logits = model(**batch).logits.float()
        margin = logits[:, 1]-logits[:, 0]
        if cfg['arm']=='pnu':
            values = pnu_risk(margin, cfg['prior'])
            loss = values[0]
            risks.append(torch.stack([v.detach() for v in values]))
        else:
            y = torch.tensor([labels[i] for i in ids], device=device, dtype=torch.float32)
            w = None if weights is None else torch.as_tensor(weights[ids], dtype=torch.float32, device=device)
            loss = F.binary_cross_entropy_with_logits(margin, y, weight=w)
        update(model, loss, *optim)
        if step%250==0 or step==len(batches):
            print(cfg['arm'], step, len(batches), 'loss', loss.item(), flush=True)
    if risks:
        return torch.stack(risks).cpu().tolist()


def validate(model, tokens, valid, truth, cfg, device, save=None):
    """Preserve dropout mode and all RNG streams across inference and optional checkpoint I/O."""
    mode, py_state, np_state = model.training, random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[device] if device.type=='cuda' else []):
            if save is not None:
                model.save_pretrained(save)
            p = predict(model, *tokens, valid, cfg['eval_batch_size'], device, cfg['bf16'])
            return p, measures(truth, p, validation_threshold(truth,p))
    finally:
        model.train(mode)
        random.setstate(py_state)
        np.random.set_state(np_state)


def train(cfg, out, labels, train_ids, tokens, valid, truth, device):
    arm, seed, steps = cfg['arm'], cfg['seed'], cfg['steps']
    n = len(train_ids)
    if len(set(train_ids))!=n or not labels.keys() <= set(train_ids) or set(train_ids) & set(valid):
        raise ValueError('Training membership or split overlap')
    expected = candidate_steps(cfg)
    history, predictions = [], []
    def candidate(model, step, path=None, **detail):
        if step!=expected[len(history)]:
            raise ValueError('Unexpected candidate progress')
        start = perf_counter()
        folder = path or out/f'step{step}'
        p, metrics = validate(model, tokens, valid, truth, cfg, device, None if path else folder)
        record = dict(step=step, checkpoint=str(folder), **detail, **metrics, validation_seconds=perf_counter()-start)
        history.append(record)
        predictions.append(p)
        write_json(out/'validation.json', history)
        print('validation', step, metrics['pr_auc'], flush=True)

    usage = {}
    if arm in REPLAY:
        for r,(step,path) in enumerate(zip(expected,replay_paths(cfg),strict=True)):
            model = initialize(path,seed,device)
            candidate(model,step,path,round=r)
            del model
    else:
        model = initialize(cfg.get('teacher',cfg['model']),seed,device)
    if arm=='full':
        if len(labels)!=n:
            raise ValueError('Full supervision requires all training rows')
        rng = np.random.default_rng(seed)
        optim = schedule(model, cfg)
        for epoch in range(1, cfg['epochs']+1):
            start = perf_counter()
            batches = full_epoch(train_ids, tokens[1], cfg['batch_size'], rng)
            optimize(model, tokens, batches, device, cfg, optim, labels=labels)
            candidate(model, optim[1].last_epoch, epoch=epoch, lr=optim[1].get_last_lr()[0],
                      optimization_seconds=perf_counter()-start)
        usage.update(draws=n*cfg['epochs'])
    elif arm=='pnu':
        batches = pnu_batches(labels, set(train_ids)-labels.keys(), steps, seed)
        optim = schedule(model,cfg)
        risks = []
        for end in expected:
            risks.extend(optimize(model,tokens,batches[len(risks):end],device,cfg,optim))
            candidate(model,optim[1].last_epoch)
        write_csv(out/'risks.csv', ('update','loss','pn','nnnu','nu_correction'),
                  ((i,*v) for i,v in enumerate(risks,1)))
        usage.update(sample_draws=dict(positive=8*steps,negative=8*steps,unlabeled=16*steps),
                     unique_samples=dict(positive=len(np.unique(batches[:,:8])),negative=len(np.unique(batches[:,8:16])),
                                         unlabeled=len(np.unique(batches[:,16:]))),
                     nu_clipped_fraction=sum(r[-1]<0 for r in risks)/steps)
    elif arm=='lp':
        candidate(model,expected[0],Path(cfg['teacher']),round=0)
        # Graph indices are local to train_ids. No validation or test rows enter the graph.
        visible = np.array([labels.get(i,-1) for i in train_ids])
        local = np.array(train_ids)
        labeled, pool = np.flatnonzero(visible>=0), np.flatnonzero(visible<0)
        rounds = []
        for r in range(1,cfg['rounds']+1):
            start = perf_counter()
            cls = encode(model, *tokens, train_ids, cfg['eval_batch_size'], device, cfg['bf16'], cls=True)
            graph = knn_graph(cls, device, cfg['k'], cfg['gamma'])
            target, weight, stats = propagate(graph, visible, cfg['alpha'], cfg['cg_iterations'])
            del graph, cls
            count = cfg['labeled_per_batch']
            order = np.column_stack((sample_schedule(labeled,count,steps,seed+r),
                                     sample_schedule(pool,cfg['batch_size']-count,steps,seed+cfg['rounds']+r)))
            stats.update(round=r, propagation_seconds=perf_counter()-start, updates=steps,
                         unique_sampled_u=len(np.unique(order[:,count:])))
            y = dict(zip(train_ids, target.tolist(), strict=True))
            w = np.zeros(max(train_ids)+1)
            w[local] = weight
            torch.manual_seed(seed+r)
            optim = schedule(model,cfg)
            optimize(model, tokens, local[order], device, cfg, optim, labels=y, weights=w)
            stats['seconds'] = perf_counter()-start
            rounds.append(stats)
            print(stats, flush=True)
            candidate(model,expected[r-1]+optim[1].last_epoch,round=r)
        usage.update(rounds=rounds, labeled_draws=steps*cfg['rounds']*count,
                     unlabeled_draws=steps*cfg['rounds']*(cfg['batch_size']-count))
    if [v['step'] for v in history]!=expected:
        raise RuntimeError('Incomplete validation history')
    usage.update(updates=expected[-1], selected=max(history,key=lambda r:r['pr_auc']),
                 validation_seconds=sum(r['validation_seconds'] for r in history))
    return usage, predictions


def run(dataset, seed, rate, arm, out, device):
    if (out/'usage.json').exists():
        print('Already complete', out, flush=True)
        return
    rows, parts, budgets = read_data(dataset, seed)
    train_ids = sorted(parts['train'])
    labels = {i:rows[i].label for i in train_ids} if arm=='full' else budgets[rate]
    source = None
    if arm in (*REPLAY,'lp'):
        from scripts.analyze_formal import archived
        sources = {key:stats for key,_,_,stats in archived(dataset,rate,rows,parts,labels,seed)}
        source = sources['standard' if arm=='lp' else arm]
        if source['status']!='complete':
            raise ValueError('Missing original Standard SSL or supervised checkpoints')
    cfg = configuration(dataset,seed,rate,arm,len(train_ids),labels,source)
    protocol(out,cfg)
    valid, test = parts['valid'], parts['test']
    truth = [rows[i].label for i in valid]
    needed = set(valid)
    if arm not in REPLAY and not (out/'training.json').exists():
        if arm=='pnu':
            needed.update(np.unique(pnu_batches(labels, set(train_ids)-labels.keys(), cfg['steps'], seed)).tolist())
        else:
            needed.update(train_ids)
    def inputs_for(indices):
        tokenizer, values = tokenize([rows[i] for i in indices], CODEBERT)
        return tokenizer, dict(zip(indices, values, strict=True))
    tokens = inputs_for(sorted(needed))
    if (out/'training.json').exists():
        usage = read_json(out/'training.json')
    else:
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        usage, predictions = train(cfg,out,labels,train_ids,tokens,valid,truth,device)
        seconds = perf_counter()-start
        usage.update(seconds=seconds, time_source='stage_timer', peak_mib=torch.cuda.max_memory_allocated()/2**20)
        if arm in REPLAY:
            usage.update({k:source[k] for k in ('seconds','time_source','peak_mib','teacher_seconds','continuation_seconds')})
            usage['replay_seconds'] = seconds
        if arm=='lp':
            timer = Path(cfg['teacher']).parent/'teacher_usage.json'
            shared = read_json(timer)['seconds'] if timer.exists() else source['teacher_seconds']
            usage.update(teacher_seconds=shared, continuation_seconds=seconds, seconds=seconds+shared,
                         time_source='stage_timer' if timer.exists() else 'stage_timer+'+source['time_source'])
        write_csv(out/'candidates.csv', ('source_row','label',*map(str,candidate_steps(cfg))),
                  ((rows[i].source_row,truth[j],*(p[j] for p in predictions)) for j,i in enumerate(valid)))
        write_json(out/'training.json',usage)
    selected = usage['selected']
    ckpt = Path(selected['checkpoint'])
    model = initialize(ckpt,seed,device).eval().requires_grad_(False)
    batch = cfg['eval_batch_size']
    v, metrics = validate(model,tokens,valid,truth,cfg,device)
    if any(selected[k]!=value for k,value in metrics.items()):
        raise ValueError(f'Selected checkpoint did not reproduce validation for {out}')
    del tokens
    test_tokens = inputs_for(test)
    predict(model,*test_tokens,test[:batch],batch,device,cfg['bf16'])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = perf_counter()
    p = predict(model,*test_tokens,test,batch,device,cfg['bf16'])
    torch.cuda.synchronize()
    elapsed = perf_counter()-begin
    usage['inference'] = dict(gpu=torch.cuda.get_device_name(), n=len(test), batch_size=batch,
                              parameters=sum(x.numel() for x in model.parameters()), encoders=1,
                              inference_seconds=elapsed, ms_per_function=1000*elapsed/len(test),
                              peak_inference_mib=torch.cuda.max_memory_allocated()/2**20)
    finish(out,rows,parts,v,p,ckpt/'model.safetensors',usage)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--seed', type=int, required=True, choices=SEEDS)
    parser.add_argument('--percent', type=int, required=True, choices=(*RATES,100))
    parser.add_argument('--method', required=True, choices=ARMS)
    args = parser.parse_args()
    if (args.percent==100)!=(args.method=='full'):
        parser.error('Only the full reference uses 100% of the training labels')
    if torch.cuda.device_count()!=1:
        parser.error('Choose exactly one available GPU')
    # This runner tokenizes in the main process, with no forked data loaders.
    os.environ.setdefault('RAYON_NUM_THREADS','8')
    os.environ['TOKENIZERS_PARALLELISM'] = 'true'
    torch.cuda.set_device(0)
    folder = output(args.dataset,args.seed,args.percent,args.method)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'run.lock').open('a') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        run(args.dataset,args.seed,args.percent,args.method,folder,torch.device('cuda:0'))
