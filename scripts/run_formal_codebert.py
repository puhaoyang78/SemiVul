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

from scripts.formal_data import ROOT, finish, read_data
from src.data import CODEBERT, DATASETS, RATES, SEEDS
from src.evaluation import measures, validation_threshold
from src.io_utils import protocol, read_json, write_csv, write_json
from src.model import encode, initialize, pad, predict, schedule, tokenize, update
from src.semisupervised import knn_graph, pnu_risk, propagate
from src.sampling import cycles, pnu_batches

SHARED = ('supervised','standard','lp')
ARMS = (*SHARED,'pnu','full')
POLICY = 'max_valid_pr_auc_earliest'


def output(dataset, seed, rate, arm):
    root = ROOT/dataset/f'seed{seed}'
    return root/arm if rate == 100 else root/f'label{rate}'/'epochs'/arm


def configuration(dataset, seed, rate, arm, n, labels):
    large = dataset=='diversevul'
    batch = 32 if large or arm=='pnu' else 16
    cfg = dict(dataset=dataset, seed=seed, percent=rate, arm=arm, model=str(CODEBERT),
               max_length=512, batch_size=batch, eval_batch_size=batch*4, bf16=True,
               learning_rate=2e-5, weight_decay=.01, clip_grad=1., train_size=n,
               labeled=len(labels), positive=sum(labels.values()), torch=str(torch.__version__),
               transformers=transformers.__version__, selection=POLICY)
    if arm in ('full','pnu'):
        if arm=='full':
            cfg.update(epochs=5, epoch_steps=ceil(n/batch), length_buckets=True)
        else:
            major = max(cfg['positive'],len(labels)-cfg['positive'])
            cfg.update(epochs=4, epoch_steps=ceil(major/8), prior=cfg['positive']/len(labels),
                       pnu_weight=.5, composition=[8,8,16])
        cfg['steps'] = cfg['epoch_steps']*cfg['epochs']
        cfg['warmup_steps'] = round(.1*cfg['steps'])
    else:
        cfg.update(rounds=3, epochs_per_round=3, teacher_epochs=3,
                   teacher_updates=3*ceil(len(labels)/batch), warmup_fraction=.1)
        if arm=='lp':
            cfg.update(labeled_per_batch=batch//2, k=50, gamma=3, alpha=.99,
                       cg_iterations=20, scipy=scipy.__version__)
        if arm=='standard':
            cfg.update(confidence=.70, cap=len(labels))
    return cfg


def candidate_steps(cfg, rounds=()):
    if cfg['arm'] not in SHARED:
        return [cfg['epoch_steps']*i for i in range(1,cfg['epochs']+1)]
    if len(rounds)!=cfg['rounds']:
        raise ValueError('Incomplete rounds')
    steps = [cfg['teacher_updates']]
    for stats in rounds:
        size = cfg['labeled']
        if cfg['arm']=='standard':
            size += stats['pseudo_positive']+stats['pseudo_negative']
        steps.append(steps[-1]+cfg['epochs_per_round']*ceil(size/cfg.get('labeled_per_batch',cfg['batch_size'])))
    return steps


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


def confidence_selection(scores, cfg):
    confidence = np.maximum(scores, 1-scores)
    eligible = np.flatnonzero(confidence >= cfg['confidence'])
    return eligible[np.argsort(-confidence[eligible],kind='stable')[:cfg['cap']]]


def stage(cfg, out, r, previous, labels, train_ids, tokens, valid, truth, device, draws):
    """One teacher or continuation stage. Each starts a fresh three-epoch schedule."""
    arm, seed, batch = cfg['arm'],cfg['seed']+r,cfg['batch_size']
    root = out.parent/'teacher' if r==0 else out
    saved = root/f'round{r}.json'
    if saved.exists():
        record = read_json(saved)
        if not (Path(record['checkpoint'])/'model.safetensors').is_file():
            raise FileNotFoundError(record['checkpoint'])
        return record, np.load(root/f'valid{r}.npy')
    start = perf_counter()
    model = initialize(previous['checkpoint'] if r else cfg['model'],seed,device)
    rng = np.random.default_rng(seed)
    ids, targets, weights = sorted(labels), labels, None
    stats = dict(round=r, labeled=len(labels))
    count = batch
    if r and arm=='standard':
        begin = perf_counter()
        pool = sorted(set(train_ids)-labels.keys())
        scores = predict(model,*tokens,pool,cfg['eval_batch_size'],device,cfg['bf16'])
        selected = confidence_selection(scores,cfg)
        pseudo = {pool[i]:int(scores[i]>=.5) for i in selected}
        np.save(root/f'pool{r}.npy',scores)
        ids += sorted(pseudo)
        targets = labels | pseudo
        stats.update(pool_size=len(pool),pseudo_positive=sum(pseudo.values()),
                     pseudo_negative=len(pseudo)-sum(pseudo.values()),pseudo_seconds=perf_counter()-begin)
    if r and arm=='lp':
        begin = perf_counter()
        visible = np.array([labels.get(i,-1) for i in train_ids])
        x = encode(model,*tokens,train_ids,cfg['eval_batch_size'],device,cfg['bf16'],cls=True)
        stats['feature_seconds'] = perf_counter()-begin
        begin = perf_counter()
        graph = knn_graph(x,device,cfg['k'],cfg['gamma'])
        stats['graph_seconds'] = perf_counter()-begin
        begin = perf_counter()
        target, weight, info = propagate(graph,visible,cfg['alpha'],cfg['cg_iterations'])
        del graph, x
        targets = dict(zip(train_ids,target.tolist(),strict=True))
        weights = np.zeros(max(train_ids)+1)
        weights[train_ids] = weight
        count = cfg['labeled_per_batch']
        stats.update(**info,propagation_seconds=perf_counter()-begin,unique_sampled_u=len(np.unique(draws)))
    epochs = cfg['epochs_per_round'] if r else cfg['teacher_epochs']
    steps = epochs*ceil(len(ids)/count)
    warmup = round(cfg['warmup_fraction']*steps)
    torch.manual_seed(seed)
    optim = schedule(model,dict(cfg,steps=steps,warmup_steps=warmup))
    begin = perf_counter()
    for epoch in range(epochs):
        if r and arm=='lp':
            order = rng.permutation(ids)
            u = draws[epoch]
            batches = [np.concatenate((order[i:i+count],u[i:i+count])) for i in range(0,len(ids),count)]
        else:
            batches = full_epoch(ids,tokens[1],batch,rng)
        optimize(model,tokens,batches,device,cfg,optim,labels=targets,weights=weights)
    if optim[1].last_epoch!=steps or optim[1].get_last_lr()[0]!=0:
        raise ValueError('Incorrect round duration')
    stats.update(updates=steps, epochs=epochs, warmup_steps=warmup, optimization_seconds=perf_counter()-begin,
                 labeled_draws=epochs*len(labels), total_draws=epochs*len(ids)*(2 if r and arm=='lp' else 1))
    step = steps+(previous['step'] if r else 0)
    checkpoint = root/f'step{step}'
    begin = perf_counter()
    p, metrics = validate(model,tokens,valid,truth,cfg,device,checkpoint)
    np.save(root/f'valid{r}.npy',p)
    record = dict(step=step,checkpoint=str(checkpoint),**metrics,**stats,validation_seconds=perf_counter()-begin,
                  seconds=perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else 0)
    write_json(saved,record)
    print('round',r,step,metrics['pr_auc'],flush=True)
    return record,p


def train(cfg, out, labels, train_ids, tokens, valid, truth, device):
    arm, seed = cfg['arm'], cfg['seed']
    n = len(train_ids)
    if len(set(train_ids))!=n or not labels.keys() <= set(train_ids) or set(train_ids) & set(valid):
        raise ValueError('Training membership or split overlap')
    history, predictions = [], []
    usage = {}
    if arm in SHARED:
        teacher = out.parent/'teacher'
        teacher.mkdir(exist_ok=True)
        with (teacher/'run.lock').open('a') as lock:
            flock(lock,LOCK_EX)
            common = {k:cfg[k] for k in ('dataset','seed','percent','model','max_length','batch_size','bf16',
                      'learning_rate','weight_decay','clip_grad','labeled','positive','teacher_epochs',
                      'teacher_updates','warmup_fraction','torch','transformers')}
            protocol(teacher,common)
            record,p = stage(cfg,out,0,None,labels,train_ids,tokens,valid,truth,device,None)
        history.append(record)
        predictions.append(p)
        draws = [None]*cfg['rounds']
        if arm=='lp':
            pool = sorted(set(train_ids)-labels.keys())
            draws = cycles(pool,len(labels)*cfg['rounds']*cfg['epochs_per_round'],seed+4).reshape(
                cfg['rounds'],cfg['epochs_per_round'],len(labels))
        for r,u in enumerate(draws,1):
            record,p = stage(cfg,out,r,history[-1],labels,train_ids,tokens,valid,truth,device,u)
            history.append(record)
            predictions.append(p)
        usage.update(teacher_seconds=history[0]['seconds'], continuation_seconds=sum(v['seconds'] for v in history[1:]),
                     seconds=sum(v['seconds'] for v in history),peak_mib=max(v['peak_mib'] for v in history),
                     rounds=history[1:])
    else:
        start = perf_counter()
        if arm=='full' and len(labels)!=n:
            raise ValueError('Full supervision requires all training rows')
        model = initialize(cfg['model'],seed,device)
        optim = schedule(model,cfg)
        rng = np.random.default_rng(seed)
        risks = []
        if arm=='pnu':
            plan,usage['sampling'] = pnu_batches(labels,set(train_ids)-labels.keys(),seed)
        resume = out/'resume.pt'
        elapsed = 0.
        if resume.exists():
            state = torch.load(resume,map_location='cpu',weights_only=True)
            history, risks, elapsed = state['history'],state['risks'],state['elapsed']
            saved = initialize(history[-1]['checkpoint'],seed,device)
            model.load_state_dict(saved.state_dict())
            del saved
            optim[0].load_state_dict(state['optimizer'])
            optim[1].load_state_dict(state['scheduler'])
            rng.bit_generator.state = state['order']
            torch.set_rng_state(state['cpu_rng'])
            if device.type=='cuda':
                torch.cuda.set_rng_state(state['cuda_rng'],device)
            predictions = [np.load(out/f'valid{i+1}.npy') for i in range(len(history))]
            del state
        for epoch in range(len(history)+1,cfg['epochs']+1):
            begin = perf_counter()
            if arm=='full':
                batches = full_epoch(train_ids,tokens[1],cfg['batch_size'],rng)
                optimize(model,tokens,batches,device,cfg,optim,labels=labels)
            else:
                risks.extend(optimize(model,tokens,plan[epoch-1],device,cfg,optim))
            step = optim[1].last_epoch
            duration = perf_counter()-begin
            checkpoint = out/f'step{step}'
            begin = perf_counter()
            p, metrics = validate(model,tokens,valid,truth,cfg,device,checkpoint)
            np.save(out/f'valid{epoch}.npy',p)
            history.append(dict(step=step,checkpoint=str(checkpoint),epoch=epoch,lr=optim[1].get_last_lr()[0],
                                optimization_seconds=duration,validation_seconds=perf_counter()-begin,**metrics))
            predictions.append(p)
            print('validation',step,metrics['pr_auc'],flush=True)
            if epoch<cfg['epochs']:
                torch.save(dict(history=history,risks=risks,elapsed=elapsed+perf_counter()-start,
                                optimizer=optim[0].state_dict(),scheduler=optim[1].state_dict(),
                                order=rng.bit_generator.state,cpu_rng=torch.get_rng_state(),
                                cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None),out/'resume.tmp')
                (out/'resume.tmp').replace(resume)
        if arm=='pnu':
            write_csv(out/'risks.csv', ('update','loss','pn','nnnu','nu_correction'),
                      ((i,*v) for i,v in enumerate(risks,1)))
            usage.update(sample_draws=dict(positive=8*step,negative=8*step,unlabeled=16*step),
                         unique_samples=dict(positive=len(np.unique(plan[:,:,:8])),negative=len(np.unique(plan[:,:,8:16])),
                                             unlabeled=len(np.unique(plan[:,:,16:]))),
                         nu_clipped_fraction=sum(r[-1]<0 for r in risks)/step)
        else:
            usage.update(draws=n*cfg['epochs'])
        usage.update(seconds=elapsed+perf_counter()-start)
    expected = candidate_steps(cfg,usage.get('rounds',()))
    if [v['step'] for v in history]!=expected:
        raise RuntimeError('Incomplete validation history')
    write_json(out/'validation.json',history)
    usage.update(updates=expected[-1], selected=max(history,key=lambda r:r['pr_auc']),
                 validation_seconds=sum(r['validation_seconds'] for r in history))
    return usage,predictions


def run(dataset, seed, rate, arm, out, device):
    if (out/'usage.json').exists():
        print('Already complete', out, flush=True)
        return
    rows, parts, budgets = read_data(dataset, seed)
    train_ids = sorted(parts['train'])
    labels = {i:rows[i].label for i in train_ids} if arm=='full' else budgets[rate]
    cfg = configuration(dataset,seed,rate,arm,len(train_ids),labels)
    protocol(out,cfg)
    valid, test = parts['valid'], parts['test']
    truth = [rows[i].label for i in valid]
    start = perf_counter()
    needed = set(valid)
    if not (out/'training.json').exists():
        if arm=='pnu':
            needed.update(np.unique(pnu_batches(labels, set(train_ids)-labels.keys(), seed)[0]).tolist())
        elif arm=='supervised':
            needed.update(labels)
        else:
            needed.update(train_ids)
    def inputs_for(indices):
        tokenizer, values = tokenize([rows[i] for i in indices], CODEBERT)
        return tokenizer, dict(zip(indices, values, strict=True))
    tokens = inputs_for(sorted(needed))
    if (out/'training.json').exists():
        usage = read_json(out/'training.json')
    else:
        preparation = perf_counter()-start
        torch.cuda.reset_peak_memory_stats()
        usage, predictions = train(cfg,out,labels,train_ids,tokens,valid,truth,device)
        usage.update(preparation_seconds=preparation, time_source='stage_timer',
                     peak_mib=max(usage.get('peak_mib',0),torch.cuda.max_memory_allocated()/2**20))
        if arm!='full':
            usage['seconds'] += preparation
        steps = candidate_steps(cfg,usage.get('rounds',()))
        write_csv(out/'candidates.csv', ('source_row','label',*map(str,steps)),
                  ((rows[i].source_row,truth[j],*(p[j] for p in predictions)) for j,i in enumerate(valid)))
        if arm=='standard':
            pool = sorted(set(train_ids)-labels.keys())
            for r in range(1,4):
                scores = np.load(out/f'pool{r}.npy')
                selected = confidence_selection(scores,cfg)
                write_csv(out/f'selected{r}.csv', ('source_row','probability','label'),
                          ((rows[pool[i]].source_row,float(scores[i]),int(scores[i]>=.5)) for i in selected))
        write_json(out/'training.json',usage)
    (out/'resume.pt').unlink(missing_ok=True)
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
