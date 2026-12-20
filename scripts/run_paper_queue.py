"""Paper sequence. Run with both GPUs available and the PILOT environment prepared."""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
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
ARCHIVE = RESULTS/'baseline_reproduction/unified'
SERIAL = Lock()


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
    paths = [FORMAL/name for name in ('README.md','seed_runs.csv','seed_metrics.csv','aggregate.csv')]
    for run in read_csv(FORMAL/'seed_runs.csv'):
        if run['status'] == 'pending':
            continue
        if run['predictions']:
            paths.extend([Path(run['predictions']), Path(run['predictions'].replace('_predictions.csv','.json'))])
        if run.get('config'):
            path = Path(run['config'])
            paths.append(path)
            paths.extend(path.parent/name for name in ('usage.json','teacher_usage.json','standard_usage.json',
                                                      'supervised_usage.json','standard_checkpoint.json'))
    return paths


def result_files():
    paths = [RESULTS/name for name in ('README.md','per_seed.csv','aggregate.csv','paired.csv','deltas.csv')]
    for row in read_csv(RESULTS/'per_seed.csv'):
        key = {'CrossVul':'crossvul', 'w/o Cross-Fitting':'within', 'w/o Distillation':'ensemble'}.get(row['method'])
        if not key:
            continue
        out = ROOT/row['dataset']/f"seed{row['seed']}/label{row['percent']}"
        paths.extend(out/f for f in ('config.json','folds.csv','EA/usage.json','EB/usage.json'))
        paths.extend(out/key/f for f in ('training.json','test.json','valid.csv','test.csv'))
    return paths


def report(title, send, *, formal=False):
    with SERIAL:
        if formal:
            invoke('analyze_formal', ['--partial'])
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


def baseline(dataset, seed, rate, gpu, send):
    suffix = Path(dataset)/f'seed{seed}'/f'label{rate}'
    missing = []
    if not all((ARCHIVE/suffix/f'{name}.json').exists() for name in ('standard','supervised')):
        missing.append('run_baseline_benchmarks')
    for name in ('pilot','ssvd'):
        if not (FORMAL/suffix/name/'usage.json').exists():
            missing.append('run_formal_'+name)
    for module in missing:
        print(datetime.now(timezone.utc), gpu, dataset, rate, seed, module, flush=True)
        invoke(module, [dataset, '--seed', seed, '--percent', rate], gpu)
        report(f'Report {module} on {dataset} {rate}% seed {seed}', send, formal=True)


def run_stage(stage, send):
    def worker(dataset, gpu):
        if stage == 'baselines':
            for seed in SEEDS:
                for rate in (10, 5, 30):
                    baseline(dataset, seed, rate, gpu, send)
                if not (ARCHIVE/dataset/f'seed{seed}/full.json').is_file():
                    invoke('run_baseline_benchmarks', [dataset, '--seed', seed, '--percent', 100], gpu)
                    report(f'Report full supervision on {dataset} seed {seed}', send, formal=True)
        elif stage == 'ablation':
            for seed in SEEDS:
                for method in ('within', 'ensemble'):
                    experiment(dataset, seed, 10, method, gpu, send)
        else:
            for seed in SEEDS[:1] if stage == 'first' else SEEDS[1:]:
                for rate in RATES:
                    experiment(dataset, seed, rate, 'crossvul', gpu, send)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(worker, dataset, i) for i, dataset in enumerate(DATASETS[:2])]
        for task in tasks:
            task.result()
    worker('diversevul', 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT/'queue.lock').open('a') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        run_stage('first', args.publish)
        invoke('summarize')
        first = [r for r in read_csv(RESULTS/'per_seed.csv') if r['seed']=='42' and r['method']=='CrossVul']
        if {(r['dataset'],int(r['percent'])) for r in first} != {(d,p) for d in DATASETS for p in RATES}:
            raise RuntimeError('All nine seed 42 results are required before the next stage')
        table(ROOT/'seed42.csv', first)
        if args.publish:
            publish('Complete nine independent seed 42 CrossVul tests', [*result_files(), ROOT/'seed42.csv'])
        for stage in ('remaining', 'ablation', 'baselines'):
            run_stage(stage, args.publish)
            report('Complete '+stage+' comparisons', args.publish, formal=stage=='baselines')
        invoke('analyze_formal')
        invoke('summarize')
        invoke('analyze_devign')
        if args.publish:
            publish('Report all formal comparisons and Devign diagnostics',
                    [*result_files(), *baseline_files(), *(RESULTS/'devign').glob('*.csv')])
        print('Completed the paper matrix', flush=True)


if __name__ == '__main__':
    main()
