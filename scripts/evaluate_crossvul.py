"""Evaluate a selected CrossVul model on previously held-out functions."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts.train_crossvul import METHODS, exclusive, predictions
from src.data import read_functions
from src.evaluation import measures
from src.io_utils import read_csv, read_json, write_json
from src.model import initialize, predict, tokenize


def evaluate(out, method, test_file, device):
    folder = out/method
    cfg = read_json(out/'config.json')
    training = read_json(folder/'training.json')
    selected = training['selected']
    if method != 'ensemble' and (not training['reload_exact'] or
            selected != max(training['validation'], key=lambda r: r['pr_auc'])):
        raise ValueError('Missing validation selection')
    if (folder/'test.json').exists():
        return
    test = read_functions(test_file)
    seen = {int(r['source_row']) for path in (out/'folds.csv', folder/'valid.csv') for r in read_csv(path)}
    if any(r.source_row in seen for r in test):
        raise ValueError('Test IDs overlap training or validation')
    members = [out/'EA', out/'EB'] if method == 'ensemble' else [folder/'student']
    models = [initialize(path, cfg['seed'], device).eval().requires_grad_(False) for path in members]
    if method == 'ensemble':
        shared = torch.load(out/'crossvul/head.pt', map_location='cpu', weights_only=True)
        for model in models:
            model.classifier.load_state_dict(shared)
    tokenizer, tokens = tokenize(test, cfg['model'] if method == 'ensemble' else folder/'student')
    params = sum(p.numel() for m in models for p in m.roberta.parameters())
    params += sum(p.numel() for p in models[0].classifier.parameters())
    args = (cfg['eval_batch_size'], device, cfg['bf16'])
    for m in models:
        predict(m, tokenizer, tokens, range(min(len(tokens), args[0])), *args)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    begin = perf_counter()
    branches = [predict(m, tokenizer, tokens, range(len(test)), *args) for m in models]
    p = np.mean(branches, axis=0, dtype=np.float32).astype(float)
    seconds = perf_counter()-begin
    predictions(folder/'test.csv', test, p)
    result = measures([r.label for r in test], p, selected['threshold'])
    result.update(inference_seconds=seconds, ms_per_function=1000*seconds/len(test),
                  peak_inference_mib=torch.cuda.max_memory_allocated(device)/2**20,
                  encoders=len(models), parameters=params)
    write_json(folder/'test.json', result)
    print(cfg['dataset'], cfg['percent'], cfg['seed'], method, result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--test', type=Path, required=True)
    parser.add_argument('--method', choices=METHODS, default='crossvul')
    args = parser.parse_args()
    with exclusive(args.output):
        evaluate(args.output, args.method, args.test, torch.device('cuda:0'))
