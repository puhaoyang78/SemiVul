"""Two GPU workers for the epoch protocol. Existing official baselines are read-only."""
import argparse
import os
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from threading import Event, Lock
from time import sleep

from src.data import DATASETS, PREPARED, RATES, SEEDS
from src.io_utils import read_csv

RESULTS = Path('results')
ROOT = RESULTS/'vulfold'
FORMAL = RESULTS/'formal'
SERIAL = Lock()
CODEBERT_ARMS = {'Supervised':'supervised','Standard SSL':'standard','PNU':'pnu','LP':'lp',
                 'Full Supervised':'full'}


def invoke(module, args=(), gpu=None):
    cmd = [sys.executable, '-u', '-m', 'scripts.'+module, *map(str, args)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu), OMP_NUM_THREADS='4')
    path = ROOT/('summary.log' if gpu is None else f'gpu{gpu}.log')
    with path.open('a') as stream:
        print(datetime.now(timezone.utc), 'GPU', gpu, *cmd, file=stream, flush=True)
        subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def git(*args):
    return subprocess.check_output(['git', *args], text=True).strip()


def publish(title, paths):
    if git('branch', '--show-current') != 'main' or git('diff', '--cached', '--name-only'):
        raise RuntimeError('Publication requires main and an empty index')
    files = sorted({str(p) for p in paths if p.is_file() and not p.is_symlink()})
    if any(Path(p).stat().st_size > 6_000_000 or Path(p).suffix not in ('.csv','.json','.md','.svg') for p in files):
        raise ValueError('Unexpected report type or size')
    git('add', '-f', '--', *files)
    git('diff', '--cached', '--check')
    changed = git('diff', '--cached', '--name-only').splitlines()
    if not set(changed) <= set(files):
        raise RuntimeError('Unrelated staged paths')
    if changed:
        git('commit', '-q', '-m', title, '--only', '--', *changed)
    commit = git('rev-parse', 'HEAD')
    for attempt in range(3):
        try:
            git('push', 'origin', commit+':refs/heads/main')
            if git('ls-remote', 'origin', 'refs/heads/main').split()[0] != commit:
                raise RuntimeError('Remote verification failed')
            print('Verified', commit, title, flush=True)
            return
        except subprocess.CalledProcessError:
            if attempt == 2:
                raise
            sleep(30)


SUMMARY = [RESULTS/name for name in ('README.md','per_seed.csv','aggregate.csv','paired.csv','deltas.csv',
                                     'full_paired.csv','full_deltas.csv','costs.csv','coverage.csv')]
BASE_TABLES = [FORMAL/name for name in ('README.md','seed_runs.csv','seed_metrics.csv','aggregate.csv')]


def report(dataset, seed, rate, method, out, send):
    with SERIAL:
        files = SUMMARY.copy()
        if method in CODEBERT_ARMS.values():
            invoke('analyze_formal',['--partial','--update',dataset,seed,rate,method])
            files.extend(BASE_TABLES)
            files.extend(out/name for name in ('config.json','training.json','usage.json','validation.json',
                                                'candidates.csv','final_predictions.csv','final.json','risks.csv',
                                                'selected1.csv','selected2.csv','selected3.csv'))
            if method in ('supervised','standard','lp'):
                files.extend(out.parent/'teacher'/name for name in ('config.json','round0.json'))
        else:
            files.extend(out/name for name in ('config.json','folds.csv','EA/usage.json','EB/usage.json','features.json'))
            files.extend(out/method/name for name in ('training.json','test.json','valid.csv','test.csv','targets.csv'))
        invoke('summarize')
        if send:
            publish(f'Report {method} on {dataset} {rate}% seed {seed} with epoch budgets',files)


def available(gpu):
    while subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid',
                                   '--format=csv,noheader,nounits'],text=True).strip():
        sleep(30)


def jobs():
    from scripts.summarize import METHODS
    rows = read_csv(FORMAL/'seed_runs.csv')
    if len(rows)!=len(SEEDS)*len(DATASETS)*(6*len(RATES)+1):
        raise ValueError('Initialize the matrix with scripts.analyze_formal --partial')
    pending = set()
    for r in rows:
        if r['status']=='pending':
            pending.add((r['dataset'],int(r['seed']),int(r['percent']),CODEBERT_ARMS[r['method']]))
        elif r['method'] in CODEBERT_ARMS and r['method']!='Full Supervised' and '/epochs/' not in r['config']:
            raise ValueError('Rebuild the formal index before scheduling')
    done = {(r['dataset'],int(r['seed']),int(r['percent']),r['method']) for r in read_csv(RESULTS/'per_seed.csv')}
    tasks = []
    for d in DATASETS:
        for seed in SEEDS:
            for p in RATES:
                key = d,seed,p
                groups = [tuple(METHODS) if p==10 else ('crossvul',), ('supervised','standard','lp'), ('pnu',)]
                for group in groups:
                    methods = [m for m in group if ((*key,METHODS[m]) not in done if m in METHODS else (*key,m) in pending)]
                    if methods:
                        tasks.append((*key,methods))
            if (d,seed,100,'full') in pending:
                tasks.append((d,seed,100,['full']))
    def order(job):
        d,s,p,methods = job
        return (d!='diversevul',-p,s,methods[0])
    return sorted(tasks,key=order)


def phases(tasks):
    # Finish reporting completed training before dispatching new work.
    ready,priority,rest = [],[],[]
    for d,s,p,methods in tasks:
        remaining = []
        for method in methods:
            root = Path(d)/f'seed{s}'
            if method in CODEBERT_ARMS.values():
                folder = FORMAL/root if p==100 else FORMAL/root/f'label{p}/epochs'
            else:
                folder = ROOT/root/f'label{p}'
            if (folder/method/'training.json').is_file():
                ready.append((d,s,p,[method]))
            else:
                remaining.append(method)
        if remaining:
            (priority if p==5 else rest).append((d,s,p,remaining))
    return ready,priority,rest


def dispatch(gpu, pending, send, stopped):
    while pending and not stopped.is_set():
        try:
            dataset,seed,rate,methods = pending.popleft()
        except IndexError:
            return
        opts = ['--seed',seed,'--percent',rate]
        prepared = PREPARED/dataset
        for method in methods:
            if stopped.is_set():
                return
            available(gpu)
            print(datetime.now(timezone.utc),'GPU',gpu,dataset,seed,rate,method,flush=True)
            if method in CODEBERT_ARMS.values():
                root = FORMAL/dataset/f'seed{seed}'
                out = root/method if rate==100 else root/f'label{rate}'/'epochs'/method
                terminal = out/'usage.json'
                if not terminal.exists():
                    invoke('run_formal_codebert',[dataset,*opts,'--method',method],gpu)
            else:
                out = ROOT/dataset/f'seed{seed}/label{rate}'
                folder = out/method
                terminal = folder/'test.json'
                if not (folder/'training.json').exists():
                    if method==methods[0]:
                        with SERIAL:
                            invoke('prepare_data',[dataset,*opts])
                    invoke('train_crossvul',[dataset,*opts,'--train',prepared/f'seed{seed}/label{rate}.jsonl',
                            '--valid',prepared/'valid.jsonl','--method',method,'--output',out],gpu)
                if not terminal.exists():
                    if not (prepared/'test.jsonl').exists():
                        with SERIAL:
                            invoke('prepare_data',[dataset,'--test'])
                    invoke('evaluate_crossvul',['--test',prepared/'test.jsonl','--method',method,'--output',out],gpu)
            if not terminal.is_file():
                raise RuntimeError(f'Missing result {terminal}')
            report(dataset,seed,rate,method,out,send)


def run_batch(tasks,send):
    if not tasks:
        return
    pending = deque(tasks)
    print('Pending',sum(len(job[3]) for job in pending),'runs in',len(pending),'groups',flush=True)
    stopped = Event()
    with ThreadPoolExecutor(max_workers=2) as pool:
        workers = [pool.submit(dispatch,gpu,pending,send,stopped) for gpu in (0,1)]
        for worker in as_completed(workers):
            if worker.exception():
                stopped.set()
                print('Queue worker failed',repr(worker.exception()),file=sys.stderr,flush=True)
            worker.result()


def final_tables(send):
    invoke('analyze_formal')
    invoke('summarize')
    if len(read_csv(RESULTS/'coverage.csv'))!=351 or jobs():
        raise ValueError('Incomplete balanced epochs or missing experiment cells')
    invoke('analyze_devign')
    available(0)
    invoke('analyze_motivation',gpu=0)
    if send:
        publish('Verify the epoch matrix and update motivation and Devign diagnostics',
                [*SUMMARY,*BASE_TABLES,*(RESULTS/'devign').glob('*.csv'),*(RESULTS/'motivation').glob('*.csv')])
    print('Completed the paper matrix',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    with (FORMAL/'queue.lock').open('a') as lock, (ROOT/'run.lock').open('a') as paper_lock:
        for handle in (lock,paper_lock):
            flock(handle,LOCK_EX|LOCK_NB)
        simulated = read_csv(RESULTS/'sampling.csv')
        if len(simulated)!=351 or any(float(r['coverage'])!=1 for r in simulated):
            raise ValueError('Run scripts.check_sampling before training')
        ready,priority,rest = phases(jobs())
        run_batch(ready,args.publish)
        run_batch(priority,args.publish)
        if any(p==5 for _,_,p,_ in jobs()):
            raise ValueError('Incomplete 5% matrix')
        invoke('summarize_five')
        if args.publish:
            folder = RESULTS/'five_percent'
            publish('Verify all 45 five-percent runs, validation curves and paired VulFold changes',
                    [*SUMMARY,*BASE_TABLES,folder/'README.md',folder/'validation.svg',*folder.glob('*.csv')])
        print('5% matrix complete',flush=True)
        run_batch(rest,args.publish)
        final_tables(args.publish)


if __name__=='__main__':
    main()
