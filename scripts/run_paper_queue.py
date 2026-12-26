"""Paper sequence. Run with both GPUs available and the PILOT environment prepared."""
import argparse
import os
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from threading import Lock
from time import sleep

from src.data import DATASETS, PREPARED, RATES, SEEDS
from src.io_utils import read_csv, table

RESULTS = Path('results')
ROOT = RESULTS/'crossvul'
FORMAL = RESULTS/'formal'
SERIAL = Lock()
CODEBERT_ARMS = {'Supervised':'supervised','Standard SSL':'standard','PNU':'pnu','LP':'lp',
                 'Full Supervised':'full'}


def invoke(module, args=(), gpu=None):
    cmd = [sys.executable, '-u', '-m', 'scripts.'+module, *map(str, args)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu), OMP_NUM_THREADS='4')
    if module == 'run_formal_pilot':
        env['PYTHONPATH'] = os.environ['PILOT_RUNTIME']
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
    if any(Path(p).stat().st_size > 6_000_000 or Path(p).suffix not in ('.csv','.json','.md') for p in files):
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


def baseline_files():
    paths = [FORMAL/name for name in ('README.md','seed_runs.csv','seed_metrics.csv','aggregate.csv','selection_changes.csv','selection_summary.csv')]
    for run in read_csv(FORMAL/'seed_runs.csv'):
        if run['status'] == 'pending':
            continue
        if run['predictions']:
            paths.extend([Path(run['predictions']), Path(run['predictions'].replace('_predictions.csv','.json'))])
        if run.get('config'):
            path = Path(run['config'])
            paths.append(path)
            paths.extend(path.parent/name for name in ('usage.json','teacher_usage.json','standard_usage.json',
                                                      'supervised_usage.json','standard_checkpoint.json',
                                                      'training.json','validation.json','candidates.csv','risks.csv'))
    return paths


def result_files():
    from scripts.summarize import METHODS
    names = {name: key for key, name in METHODS.items()}
    paths = [RESULTS/name for name in ('README.md','per_seed.csv','aggregate.csv','paired.csv','deltas.csv','full_paired.csv','full_deltas.csv')]
    for row in read_csv(RESULTS/'per_seed.csv'):
        key = names.get(row['method'])
        if not key:
            continue
        out = ROOT/row['dataset']/f"seed{row['seed']}/label{row['percent']}"
        paths.extend(out/f for f in ('config.json','folds.csv','EA/usage.json','EB/usage.json'))
        paths.extend(out/key/f for f in ('training.json','test.json','valid.csv','test.csv'))
        if key=='direct':
            paths.append(out/key/'targets.csv')
    return paths


def report(title, send, *, formal=None):
    with SERIAL:
        if formal:
            invoke('analyze_formal', ['--partial','--update',*formal])
        invoke('summarize')
        if send:
            publish(title, result_files() + (baseline_files() if formal else []))


def experiment(dataset, seed, rate, method, gpu, send):
    out = ROOT/dataset/f'seed{seed}/label{rate}'
    folder = out/method
    if (folder/'test.json').is_file():
        return
    print(datetime.now(timezone.utc), gpu, dataset, seed, rate, method, flush=True)
    opts = ['--seed', seed, '--percent', rate]
    prepared = PREPARED/dataset
    if not (folder/'training.json').is_file():
        invoke('prepare_data', [dataset, *opts])
        invoke('train_crossvul', [dataset, *opts, '--train', prepared/f'seed{seed}/label{rate}.jsonl',
                                  '--valid', prepared/'valid.jsonl', '--method', method, '--output', out], gpu)
    invoke('prepare_data', [dataset, '--test'])
    invoke('evaluate_crossvul', ['--test', prepared/'test.jsonl', '--method', method, '--output', out], gpu)
    if not (folder/'test.json').is_file():
        raise RuntimeError(f'Missing test for {folder}')
    report(f'Report {method} on {dataset} {rate}% seed {seed}', send)


def pending_baselines():
    modules = {**CODEBERT_ARMS,'PILOT':'run_formal_pilot','SSVD':'run_formal_ssvd'}
    jobs = set()
    rows = read_csv(FORMAL/'seed_runs.csv')
    if len(rows)!=len(SEEDS)*len(DATASETS)*(6*len(RATES)+1):
        raise ValueError('Initialize the current matrix with scripts.analyze_formal --partial')
    for row in rows:
        if row['status']=='pending':
            jobs.add((modules[row['method']],row['dataset'],int(row['seed']),int(row['percent'])))
    def priority(job):
        module,dataset,seed,rate = job
        # Exercise the four selection paths on short jobs before dispatching the larger data.
        first = dataset=='reveal' and seed==42 and rate in (10,100)
        return (not first, -DATASETS.index(dataset),seed,rate,module)
    return sorted(jobs,key=priority)


def artifacts(job):
    module, dataset, seed, rate = job
    suffix = Path(dataset)/f'seed{seed}'
    if rate != 100:
        suffix /= f'label{rate}'
    # Includes an official termination without a usable teacher.
    return [FORMAL/suffix/module.removeprefix('run_formal_')/'usage.json']


def active(job):
    files = artifacts(job)
    path = files[0].parent/'run.lock'
    if all(p.is_file() for p in files) or not path.exists():
        return False
    # A GlusterFS advisory lock alone can disagree with live descriptors on this host.
    owners = subprocess.run(['fuser', '-s', str(path)])
    if owners.returncode == 0:
        return True
    if owners.returncode != 1:
        owners.check_returncode()
    with path.open('a') as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            return True
    return False


def finish_baseline(job, send):
    module, dataset, seed, rate = job
    if not all(p.is_file() for p in artifacts(job)):
        raise RuntimeError(f'Training exited without a terminal record for {job}')
    report(f'Report {module} on {dataset} {rate}% seed {seed}', send,
           formal=(dataset,seed,rate,module.removeprefix('run_formal_')))


def watch_baseline(job, send):
    print('Waiting for active run', job, flush=True)
    # The runner atomically writes its terminal record before releasing the lock.
    # A waiter must not claim the training lock, even during a scheduler handover.
    while active(job):
        sleep(30)
    finish_baseline(job, send)


def dispatch(gpu, pending, send):
    while pending:
        busy = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid',
                                        '--format=csv,noheader,nounits'], text=True)
        if busy.strip():
            sleep(30)
            continue
        try:
            job = pending.popleft()
        except IndexError:  # The other worker took the last job while this GPU was checked.
            return
        module, dataset, seed, rate = job
        if active(job):
            watch_baseline(job, send)
            continue
        if not all(p.is_file() for p in artifacts(job)):
            print(datetime.now(timezone.utc), gpu, dataset, rate, seed, module, flush=True)
            args = [dataset, '--seed', seed, '--percent', rate]
            if module in CODEBERT_ARMS.values():
                invoke('run_formal_codebert',[*args,'--method',module],gpu)
            else:
                invoke(module,args,gpu)
        finish_baseline(job, send)


def run_models(seeds, send):
    for seed in seeds:
        for dataset in DATASETS:
            for rate in RATES:
                experiment(dataset, seed, rate, 'crossvul', 0, send)


def remaining_models(send):
    run_models(SEEDS[1:], send)
    report('Complete all CrossVul main tests on GPU 0', send)
    for dataset in DATASETS:
        for seed in SEEDS:
            for method in ('within', 'ensemble'):
                experiment(dataset, seed, 10, method, 0, send)
    report('Complete all matched 10% ablations on GPU 0', send)


def remaining_baselines(send, gpus=(1,)):
    pending, running = deque(), []
    for job in pending_baselines():
        (running if active(job) else pending).append(job)
    print('Formal queue', len(pending), 'pending,', len(running), 'already running', flush=True)
    with ThreadPoolExecutor(max_workers=len(gpus)+len(running)) as pool:
        jobs = [pool.submit(watch_baseline, job, send) for job in running]
        jobs.extend(pool.submit(dispatch, gpu, pending, send) for gpu in gpus)
        for job in as_completed(jobs):
            if job.exception() is not None:
                print('Queue worker failed:', repr(job.exception()), file=sys.stderr, flush=True)
            job.result()


def final_tables(send):
    invoke('analyze_formal')
    invoke('summarize')
    invoke('analyze_devign')
    if send:
        publish('Report all formal comparisons and Devign diagnostics',
                [*result_files(), *baseline_files(), *(RESULTS/'devign').glob('*.csv')])
    print('Completed the paper matrix', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--baselines-only', action='store_true',
                        help='Use both GPUs to finish formal baselines without launching CrossVul')
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (FORMAL/'queue.lock').open('a') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        if args.baselines_only:
            remaining_baselines(args.publish, (0, 1))
            final_tables(args.publish)
            return
        paper_lock = (ROOT/'queue.lock').open('a')
        flock(paper_lock, LOCK_EX | LOCK_NB)
        run_models(SEEDS[:1], args.publish)
        invoke('summarize')
        first = [r for r in read_csv(RESULTS/'per_seed.csv') if r['seed']=='42' and r['method']=='CrossVul']
        if {(r['dataset'],int(r['percent'])) for r in first} != {(d,p) for d in DATASETS for p in RATES}:
            raise RuntimeError('All nine seed 42 results are required before the next stage')
        table(ROOT/'seed42.csv', first)
        if args.publish:
            publish('Complete nine independent seed 42 CrossVul tests', [*result_files(), ROOT/'seed42.csv'])
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(worker, args.publish) for worker in (remaining_models, remaining_baselines)]
            for job in jobs:
                job.result()
        final_tables(args.publish)


if __name__ == '__main__':
    main()
