"""Time a test pass of selected baseline checkpoints, leaving saved predictions untouched."""
import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts.formal_data import ROOT, tokenize_fixed
from src.data import CODEBERT, DATASETS, SEEDS, raw_functions, split_ids
from src.io_utils import read_csv, read_json, table
from src.model import initialize, predict, tokenize

FAMILIES = {'codebert': ('Supervised', 'Full Supervised', 'Standard SSL'),
            'pilot': ('PILOT',), 'ssvd': ('SSVD',)}


def measure(run, rows, inputs, official):
    checkpoint = Path(run['checkpoint'])
    config = read_json(Path(run['config']))
    seed = int(run['seed'])
    device = torch.device('cuda:0')
    if run['method'] == 'PILOT':
        from scripts import run_formal_pilot as pilot
        model = pilot.initialize(official, seed, mixed=True)
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        model.cuda()
        batch = config['eval_batch_size']
        def score(ids):
            return pilot.scores(model, inputs, list(ids))
    elif run['method'] == 'SSVD':
        from scripts import run_formal_ssvd as ssvd
        params = config['train']
        model = official.BaseModel(str(CODEBERT), num_classes=2, output_hidden_states=True,
                                   emb_dim=params['emb_dim']).cuda()
        model.device = device
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        batch = params['eval_batch_size']
        labels = [row.label for row in rows]
        def score(ids):
            loader = DataLoader(ssvd.Functions(inputs, ids, labels), batch_size=batch)
            return ssvd.evaluate(model, loader)[0]
    else:
        model = initialize(checkpoint.parent, seed, device)
        batch = config['eval_batch_size']
        def score(ids):
            return predict(model, *inputs, ids, batch, device, config['bf16'])
    model.eval().requires_grad_(False)
    score(range(batch))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = perf_counter()
    p = score(range(len(rows)))
    torch.cuda.synchronize()
    elapsed = perf_counter()-begin
    reference = {int(r['source_row']): float(r['probability']) for r in read_csv(Path(run['predictions']))
                 if r['split']=='test'}
    if len(reference) != len(rows) or len(p) != len(rows) or not np.isfinite(p).all():
        raise ValueError(f'Incomplete timing pass for {checkpoint}')
    differences = np.abs(p.astype(float) - [reference[row.source_row] for row in rows])
    return dict(dataset=run['dataset'], seed=seed, percent=run['percent'], method=run['method'],
                checkpoint=str(checkpoint), gpu=torch.cuda.get_device_name(), n=len(rows), batch_size=batch,
                parameters=sum(p.numel() for p in model.parameters()), encoders=1, inference_seconds=elapsed,
                ms_per_function=1000*elapsed/len(rows), peak_inference_mib=torch.cuda.max_memory_allocated()/2**20,
                mean_abs_difference=differences.mean(), max_abs_difference=differences.max())


def main(family, seeds, folder):
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Select exactly one GPU')
    torch.cuda.set_device(0)
    official = None
    if family == 'pilot':
        from scripts.run_formal_pilot import prepare_source
        prepare_source(folder)
        sys.path.insert(0, str(folder))
        import run as official
    elif family == 'ssvd':
        from scripts.run_formal_ssvd import release
        _, official = release(folder)
    output = ROOT/'inference.csv'
    costs = read_csv(output) if output.exists() else []
    done = {r['checkpoint'] for r in costs}
    runs = [r for r in read_csv(ROOT/'seed_runs.csv') if r['method'] in FAMILIES[family]
            and not r.get('selection_policy') and int(r['seed']) in seeds and r['predictions'] and r['checkpoint'] not in done]
    for dataset in DATASETS:
        subset = [r for r in runs if r['dataset']==dataset]
        if not subset:
            continue
        ids = split_ids(dataset)['test']
        source = {r.source_row: r for r in raw_functions(dataset, set(ids))}
        rows = [source[i] for i in ids]
        inputs = tokenize(rows, CODEBERT) if family=='codebert' else tokenize_fixed(rows, family=='pilot')
        for run in subset:
            result = measure(run, rows, inputs, official)
            costs.append(result)
            table(output, costs)
            print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', choices=FAMILIES)
    parser.add_argument('--seed', nargs='+', type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        main(args.family, args.seed, Path(tmp))
