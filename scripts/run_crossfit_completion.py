"""Learn the missing encoder view from paired unlabeled functions before fitting a shared head."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts.crossfit_ssl_data import CrossFitData, fit_head, metrics, pooled_targets
from scripts.run_baseline_benchmarks import DATASETS, SEEDS, load_model, protocol
from scripts.run_cfkd import BEFORE, ROOT as CFKD, experiment_config, stage_config
from scripts.run_crossfit_rank import exclusive, inputs, tokens
from scripts.run_crossfit_risk import shuffled_indices
from scripts.run_crossfit_ssl import atomic_torch, step_orders, train
from scripts.run_icvul import write_json
from scripts.run_pnu_representation import cached_cls, read
from src.model import embed

ROOT = Path('results/crossfit_completion')
ARMS = ('paired', 'shuffled', 'within')


def complete(x, y, query):
    """Centered ridge regression with penalty equal to the mean eigenvalue of X'X."""
    mx, my = x.mean(0), y.mean(0)
    a, b = x-mx, y-my
    gram = a.T @ a
    penalty = gram.diagonal().mean()
    if not torch.isfinite(penalty) or penalty <= 0:
        raise ValueError('Degenerate U design matrix')
    gram.diagonal().add_(penalty)
    weight = torch.linalg.solve(gram, a.T @ b)
    predicted = (query-mx) @ weight + my
    if not torch.isfinite(predicted).all():
        raise ValueError('Non-finite predicted features')
    return predicted, float(penalty)


def prepare(data, out):
    start = perf_counter()
    path = out/'completed.npz'
    ids = data.labeled + data.valid
    x = [data.matrix(i, ids).to(data.device,dtype=torch.float64) for i in range(2)]
    u = [torch.as_tensor(v,device=data.device,dtype=torch.float64) for v in data.u_features]
    perm = shuffled_indices(len(data.pool),data.cfg['seed']+3)
    arrays, stats = {}, {}
    for name, views in [('paired',u),('shuffled',[u[0],u[1][perm]])]:
        for k in (0,1):
            pred, penalty = complete(views[k],views[1-k],x[k])
            valid = slice(len(data.labeled),None)
            truth = x[1-k][valid]
            mse = (truth-pred[valid]).square().mean()
            base = (truth-u[1-k].mean(0)).square().mean()
            stats[f'{name}_{k}'] = dict(ridge=penalty, validation_mse=float(mse),
                                       validation_r2=float(1-mse/base))
            arrays[f'{name}_{k}'] = ((x[k]+pred)[:len(data.labeled)]/2).float().cpu().numpy()
    data.combine(path,dict(**data.target_ids(),**arrays))
    write_json(out/'completion.json', dict(**stats,seconds=perf_counter()-start,unlabeled=len(data.pool)))
    print(data.dataset,'view prediction',stats,flush=True)


def run(dataset, seed, device, methods):
    out = ROOT/dataset/f'seed{seed}'
    if all((out/a/'final.json').exists() for a in methods):
        return
    out.mkdir(parents=True,exist_ok=True)
    base = CFKD/dataset/f'seed{seed}'
    if seed==42:
        data = CrossFitData(dataset,out,device)
        config = experiment_config(data)
        if config != read(base/'config.json'):
            raise ValueError('Incompatible CFKD folds')
    else:
        data, base, _, config = inputs(dataset,seed,device)
        tokens(data)
        data.output = out
        positions = sorted(set(data.labeled) | set(data.valid))
        data.cls, data.u_features = [], []
        for k in ('A','B'):
            encoder = base/'folds'/k
            data.cls.append(cached_cls(base/'folds'/f'{k}_cls.npz', encoder, data.tokenizer, data.inputs,
                                       positions, data.cfg, device))
            if not (out/'completion.json').is_file():
                model = load_model(encoder,device).eval().requires_grad_(False)
                data.u_features.append(embed(model.roberta,data.tokenizer,data.inputs,data.pool,
                                             data.cfg['eval_batch_size'],device,data.cfg['bf16']))
                del model
    protocol(out,dict(cfkd=config,regression='centered ridge, trace(XtX)/d',fraction=.10,
                      student='CFKD labeled distillation',shuffle_seed=seed+3))
    if not (out/'completion.json').is_file():
        prepare(data,out)
    cfg = stage_config(data,config,'teacher_to_student',True,unlabeled=False)
    if read(base/BEFORE/'config.json')!=cfg:
        raise ValueError('Unmatched no-U student')
    orders = step_orders(data,config['steps'])
    with np.load(out/'completed.npz') as cache:
        for key, ids in data.target_ids().items():
            np.testing.assert_array_equal(cache[key],ids)
        for arm in methods:
            folder = out/arm
            if (folder/'final.json').exists():
                continue
            folder.mkdir(exist_ok=True)
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            source = 'shuffled' if arm=='shuffled' else 'paired'
            views = [torch.from_numpy(cache[f'{source}_{k}']) for k in (0,1)]
            # EA trained on A. For cross-fitted head training, EA supplies only B rows.
            joined = {i:views[int((i in data.a) != (arm=='within'))][j] for j,i in enumerate(data.labeled)}
            head = fit_head(data,data.labels,joined,arm,pooled=True)
            targets = {}
            for prefix, ids in [('l',data.labeled),('v',data.valid)]:
                p,r,_ = pooled_targets(data,head,data.matrix(0,ids),data.matrix(1,ids))
                targets.update({f'{prefix}_p':p, f'{prefix}_r':r})
            teacher = metrics(data.y_valid,targets['v_p'])
            atomic_torch(folder/'head.pt',{k:v.cpu() for k,v in head.state_dict().items()})
            seconds = perf_counter()-start
            result = train(data,arm,dict(cfg,completion=arm),orders,targets,head,out,False,None)
            write_json(folder/'teacher.json',dict(validation=teacher,head_seconds=seconds,
                       peak_mib=torch.cuda.max_memory_allocated()/2**20))
            print(dataset,seed,arm,'teacher',teacher['pr_auc'],'student',result['selected']['pr_auc'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets',nargs='+',choices=DATASETS)
    parser.add_argument('--seed',nargs='+',type=int,choices=SEEDS,default=[42])
    parser.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    args = parser.parse_args()
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Select one BF16 GPU')
    for seed in args.seed:
        for dataset in args.datasets:
            directory = ROOT/dataset/f'seed{seed}'
            directory.mkdir(parents=True,exist_ok=True)
            with exclusive(directory/'run.lock'):
                run(dataset,seed,torch.device('cuda:0'),args.arms)
