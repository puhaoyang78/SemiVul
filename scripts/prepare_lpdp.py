"""Extract typed Joern line edges in bounded batches from the original training split."""
import argparse
import json
import os
import signal
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from scripts.run_icvul import write_json
from scripts.run_pnu import DATASETS, SEED, original_data

ROOT = Path('results/lpdp')
SCRIPT = Path(__file__).with_name('lpdp_edges.sc').resolve()
BATCH = 2048


def invoke(args, cwd, log):
    env = dict(os.environ)
    # The parser launches a separate frontend JVM which inherits these options.
    env['JDK_JAVA_OPTIONS'] = '-XX:ActiveProcessorCount=2 -Xmx5g'
    proc = subprocess.Popen(args, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    try:
        if proc.wait(timeout=1800):
            raise RuntimeError(f'Joern failed with status {proc.returncode}, see {log.name}')
    except BaseException:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        raise


def extract(rows, joern, log):
    begin = perf_counter()
    with TemporaryDirectory(prefix='semivul-lpdp-') as scratch:
        cwd = Path(scratch)
        source = cwd/'input'
        source.mkdir()
        for i, code in rows.items():
            (source/f'{i}.cpp').write_text(code, encoding='utf-8')
        invoke([str(joern/'joern-parse'), '--language', 'C', '--output', 'cpg.bin', 'input'], cwd, log)
        invoke([str(joern/'joern'), '--script', str(SCRIPT), '--param', 'graph=cpg.bin',
                '--param', 'output=edges.tsv'], cwd, log)
        graph = {}
        with (cwd/'edges.tsv').open() as result:
            for line in result:
                file, kind, *value = line.rstrip('\n').split('\t')
                i = int(Path(file).stem)
                if i not in rows:
                    raise ValueError(f'Unexpected source ID {i}')
                if kind == 'LINES':
                    graph[i] = dict(lines=list(map(int, filter(None, value[0].split(',')))),
                                    CDG=set(), REACHING_DEF=set())
                else:
                    graph[i][kind].add(tuple(map(int, value)))
        for i, g in graph.items():
            for kind in ('CDG', 'REACHING_DEF'):
                g[kind] = sorted(g[kind])
    return graph, perf_counter()-begin


def prepare(dataset, joern, limit):
    rows, splits, _ = original_data(dataset)
    train = sorted(splits['train'])
    if limit:
        train = sorted(np.random.default_rng(SEED).choice(train, min(limit, len(train)), replace=False))
    out = ROOT/dataset/('smoke' if limit else 'joern')
    out.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(train), BATCH):
        ids = [rows[i].source_row for i in train[start:start+BATCH]]
        code = {rows[i].source_row: rows[i].code for i in train[start:start+BATCH]}
        path = out/f'{start//BATCH:04d}.json'
        if path.exists():
            if json.loads(path.read_text())['source_rows'] != ids:
                raise ValueError(f'Joern batch membership changed in {path}')
            continue
        with (out/'joern.log').open('a') as log:
            graph, seconds = extract(code, joern, log)
        temp = path.with_suffix('.tmp')
        write_json(temp, dict(source_rows=ids, graphs=graph, seconds=seconds))
        temp.replace(path)
        print(dataset, start+len(ids), '/', len(train), 'graphs', len(graph),
              'nonempty edges', sum(bool(g['CDG'] or g['REACHING_DEF']) for g in graph.values()),
              'seconds', round(seconds, 2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=DATASETS)
    parser.add_argument('--joern', type=Path, default=Path('/home/phy/joern'))
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    for dataset in args.datasets:
        prepare(dataset, args.joern.resolve(), args.limit)
