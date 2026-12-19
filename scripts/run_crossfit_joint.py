"""One-stage soft-target transfer from cross-fitted teachers on L and U."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts.crossfit_ssl_data import pooled_targets
from scripts.run_baseline_benchmarks import DATASETS, SEEDS, load_model, protocol
from scripts.run_cfkd import PREVIOUS_KD, get_teacher, stage_config
from scripts.run_crossfit_rank import RISK, exclusive, inputs, tokens
from scripts.run_crossfit_risk import shuffled_indices
from scripts.run_crossfit_ssl import BATCH, step_orders, train
from scripts.run_icvul import write_json
from src.model import embed
from src.pnu import sample_schedule

ROOT = Path('results/crossfit_joint')
ARMS = ('joint','shuffled','within','repeat_l')
CONDITIONAL = Path('results/crossfit_conditional')
CONDITIONAL_ARMS = ('balanced','no_u','prior','within','shuffled')
POINTWISE = Path('results/crossfit_pointwise')
POINTWISE_ARMS = ('within','shuffled')


def experiment(parser):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--conditional',action='store_true')
    mode.add_argument('--pointwise',action='store_true')
    args = parser.parse_args()
    if args.pointwise:
        return args,POINTWISE,POINTWISE_ARMS,'pointwise'
    if args.conditional:
        return args,CONDITIONAL,CONDITIONAL_ARMS,'balanced'
    return args,ROOT,ARMS,'joint'


def teachers(data,base,out):
    seed = data.cfg['seed']
    old = seed==42
    shared = PREVIOUS_KD/data.dataset/'distill/pooled_teacher' if old else base/'teachers/cross_fitted'
    for folder in [shared,base/'teachers/within_fold']:
        if not all((folder/name).is_file() for name in ['head.pt','targets.npz']):
            raise FileNotFoundError(folder)
    data.output = base
    teachers = {key:get_teacher(data,key=='cross') for key in ('cross','within')}
    data.output = out
    path = out/'targets.npz'
    if not path.exists():
        begin = perf_counter()
        if old:
            pool = [torch.from_numpy(np.load(RISK/data.dataset/f'{k}_u_cls.npy', mmap_mode='c')) for k in ('ea','eb')]
        else:
            pool = []
            for k in ('A','B'):
                encoder = load_model(base/'folds'/k,data.device).eval().requires_grad_(False)
                cls = embed(encoder.roberta,data.tokenizer,data.inputs,data.pool,data.cfg['eval_batch_size'],
                            data.device,data.cfg['bf16'])
                pool.append(torch.from_numpy(cls))
                del encoder
        archived = data.checked_targets(shared/'targets.npz',['u_p'])['u_p'] if old else None
        values = {}
        for name,(head,_) in teachers.items():
            p,_,branches = pooled_targets(data,head,*pool,need_repr=False)
            if name=='cross' and old:
                np.testing.assert_array_equal(p,archived)
            values['u_'+name] = p
            print(data.dataset,seed,name,'mean absolute branch gap',float(np.abs(branches[:,0]-branches[:,1]).mean()),flush=True)
        data.combine(path,dict(**data.target_ids(),**values))
        write_json(out/'preparation.json',dict(seconds=perf_counter()-begin, pool=len(data.pool),reused_cls=old))
    targets = data.checked_targets(path,('u_cross','u_within'))
    for name,(_,values) in teachers.items():
        values['u_p'] = targets['u_'+name]
    return teachers


def run(dataset,seed,methods,device,root):
    conditional = root==CONDITIONAL
    shared = ROOT/dataset/f'seed{seed}'
    out = root/dataset/f'seed{seed}'
    out.mkdir(parents=True,exist_ok=True)
    shared.mkdir(parents=True,exist_ok=True)
    with exclusive(shared/'run.lock'):
        if seed!=42 and not (shared/'no_l/final.json').exists():
            methods = (*methods, 'no_l')
        pending = [m for m in methods if not (out/m/'final.json').exists()]
        if not pending:
            return
        data,base,_,config = inputs(dataset,seed,device)
        tokens(data)
        protocol(shared,dict(cfkd=config,objective='KL on L plus KL on U from update 1',
                          shuffle_seed=seed+3,repeat_seed=seed+4))
        heads = teachers(data,base,shared)
        if root!=ROOT:
            protocol(out,dict(cfkd=config,targets=str(shared/'targets.npz'),shuffle_seed=seed+3,
                              objective='KL over examples conditional on class' if conditional else 'pointwise KL on U'))
        steps = config['steps']
        orders = step_orders(data,steps)
        for arm in pending:
            uses_l = arm=='no_u' or (root==ROOT and arm!='no_l')
            cfg = stage_config(data,config,'semi_supervised',False,retention=uses_l,unlabeled=arm!='no_u')
            head,targets = heads['within' if arm=='within' else 'cross']
            batches = orders
            if arm=='shuffled':
                targets = dict(targets,u_p=targets['u_p'][shuffled_indices(len(data.pool),seed+3)])
            if arm=='repeat_l':
                batches = (orders[0],sample_schedule(data.labeled,BATCH,steps,seed+4),orders[2])
            if conditional and arm!='no_l':
                cfg['conditional'] = 'prior' if arm=='prior' else 'balanced'
                values = targets['l_p' if uses_l else 'u_p']
                if not (values.min()>0 and values.max()<1):
                    raise ValueError('Expected strictly soft teacher probabilities')
            torch.cuda.reset_peak_memory_stats()
            folder = shared if arm=='no_l' else out
            result = train(data,arm,dict(cfg,arm=arm,repeat_labeled=arm=='repeat_l'),batches,targets,head,folder,
                           False,None,usage=dict(labeled_distinct=len(np.unique(orders[2])) if uses_l else 0))
            print(dataset,seed,arm,result['selected'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets',nargs='+',choices=DATASETS)
    parser.add_argument('--seed',type=int,nargs='+',choices=SEEDS,default=[42])
    parser.add_argument('--arms',nargs='+')
    args,root,available,_ = experiment(parser)
    if args.arms and not set(args.arms)<=set(available):
        parser.error(f'Choose methods from {available}')
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Select one BF16 GPU')
    for seed in args.seed:
        for dataset in args.datasets:
            run(dataset,seed,args.arms or available,torch.device('cuda:0'),root)
