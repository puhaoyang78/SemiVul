"""Resume the paper experiments in order, with one worker per permitted GPU."""

import argparse
import fcntl
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import zip_longest
from pathlib import Path

RANK = Path('results/crossfit_rank')
FORMAL = Path('results/formal')
ARCHIVE = Path('results/baseline_reproduction/unified')
SMALL = ('reveal','devign')
LARGE = ('diversevul',)
SEEDS = (42,1234,123456)
MAIN = ('cflr','cfrst')
CONTROLS = ('pn','pnu','ssl','global_pu','local_pn','local_pu','cfrst_shuffled')
PILOT_RUNTIME = '/tmp/semivul-pilot-ase-runtime'


def invoke(module, args, gpu=None):
    command = [sys.executable,'-u','-m','scripts.'+module,*map(str,args)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu), OMP_NUM_THREADS='4')
    if module == 'run_formal_pilot':
        env['PYTHONPATH'] = PILOT_RUNTIME
    path = RANK/('summary.log' if gpu is None else f'gpu{gpu}.log')
    with path.open('a') as stream:
        print(datetime.now(timezone.utc), 'GPU',gpu,*command,file=stream,flush=True)
        subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)


def rank_jobs(datasets, methods):
    lanes = [[] for _ in datasets]
    for seed in SEEDS:
        for i,dataset in enumerate(datasets):
            for arm in methods:
                test = RANK/dataset/f'seed{seed}'/arm/'test.json'
                if test.exists():
                    continue
                lane = MAIN.index(arm) if methods==MAIN and datasets==SMALL else i
                lanes[lane].append(('run_crossfit_rank',[dataset,'--seed',seed,'--arms',arm],test))
    return lanes


def baseline_jobs(datasets, rate):
    lanes = [[] for _ in datasets]
    for i,dataset in enumerate(datasets):
        for seed in SEEDS:
            suffix = Path(dataset)/f'seed{seed}'/f'label{rate}'
            archive = ARCHIVE/suffix
            if not all((archive/f'{a}.json').exists() for a in ('supervised','standard')):
                lanes[i].append(('run_baseline_benchmarks',[dataset,'--percent',rate,'--seed',seed,
                                '--arm','supervised','standard','--no-full'], archive/'standard.json'))
            for arm in ('pilot','ssvd'):
                usage = FORMAL/suffix/arm/'usage.json'
                if not usage.exists():
                    lanes[i].append(('run_formal_'+arm,[dataset,'--percent',rate,'--seed',seed],usage))
    return lanes


def worker(gpu, jobs):
    for module,args,expected in jobs:
        if expected.exists() and module!='run_baseline_benchmarks':
            continue
        invoke(module,args,gpu)
        if not expected.is_file():
            raise RuntimeError(f'Missing result {expected}')


def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()


def publish(root, title):
    if git('branch','--show-current')!='main' or git('diff','--cached','--name-only'):
        raise RuntimeError('Publication requires main and an empty index')
    remote = git('ls-remote','origin','refs/heads/main').split()[0]
    if remote!=git('rev-parse','HEAD'):
        raise RuntimeError('Local and remote heads differ before publication')
    names = (['metrics','aggregate','paired','contrasts','groups','pairs','diagnostics'] if root==RANK
             else ['seed_runs','seed_metrics','aggregate'])
    paths = [root/'README.md',*(root/f'{name}.csv' for name in names)]
    for dataset in (*SMALL,*LARGE):
        for seed in SEEDS:
            folder = root/dataset/f'seed{seed}'
            if root==RANK:
                paths.append(folder/'preparation.json')
                paths.extend(folder/arm/f'{item}.json' for arm in (*MAIN,*CONTROLS)
                             for item in ('config','validation','final','test','failure'))
            else:
                paths.extend(folder/f'label{rate}'/arm/f'{item}.json' for rate in (5,10,30)
                             for arm in ('pilot','ssvd') for item in ('config','final','usage'))
    selected = [str(p) for p in paths if p.is_file() and not p.is_symlink()]
    if any(Path(p).stat().st_size > 2_000_000 for p in selected):
        raise ValueError('Unexpectedly large report')
    git('add','-f','--',*selected)
    git('diff','--cached','--check')
    changed = git('diff','--cached','--name-only').splitlines()
    if not changed:
        return
    if not set(changed)<=set(selected):
        raise RuntimeError('Unrelated staged paths')
    git('commit','-m',title,'--only','--',*changed)
    commit = git('rev-parse','HEAD')
    git('push','origin',commit+':refs/heads/main')
    if git('ls-remote','origin','refs/heads/main').split()[0]!=commit:
        raise RuntimeError('Remote verification failed')
    print('Verified',commit,title,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish',action='store_true',help='Commit and push only completed stage reports')
    parser.add_argument('--gpu',type=int,choices=(0,1),help='Serialize the whole comparison queue on this GPU')
    args = parser.parse_args()
    RANK.mkdir(exist_ok=True)
    with (RANK/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for datasets in (SMALL,LARGE):
            for phase in (MAIN,CONTROLS,10,5,30):
                formal = isinstance(phase,int)
                root = FORMAL if formal else RANK
                lanes = baseline_jobs(datasets,phase) if formal else rank_jobs(datasets,phase)
                if not any(lanes) and not formal and (RANK/'metrics.csv').exists():
                    import csv
                    with (RANK/'metrics.csv').open() as stream:
                        reported = {(r['dataset'], int(r['seed']), r['method']) for r in csv.DictReader(stream)}
                    if all((d,s,a) in reported for d in datasets for s in SEEDS for a in phase):
                        continue
                name = f'formal {phase}%' if formal else 'CFLR and CFRST' if phase==MAIN else 'matched controls'
                title = 'Report '+name+' on '+' and '.join(datasets)
                if args.gpu is not None:
                    jobs = [job for step in zip_longest(*lanes) for job in step if job is not None]
                    print(datetime.now(timezone.utc),title,'GPU',args.gpu,'pending',len(jobs),flush=True)
                    worker(args.gpu,jobs)
                else:
                    print(datetime.now(timezone.utc),title,'pending per GPU',list(map(len,lanes)),flush=True)
                    with ThreadPoolExecutor(max_workers=len(lanes)) as workers:
                        tasks = [workers.submit(worker,gpu,jobs) for gpu,jobs in enumerate(lanes)]
                        for task in tasks:
                            task.result()
                final = datasets==LARGE and (phase==30 or phase==CONTROLS)
                invoke('analyze_formal' if formal else 'summarize_crossfit_rank', [] if final else ['--partial'])
                if args.publish:
                    publish(root,title)
        print('Finished all stages',datetime.now(timezone.utc),flush=True)


if __name__=='__main__':
    main()
