"""Train the two matched 10% student controls on one idle GPU, reusing the paper teachers."""
from datetime import datetime, timezone

import torch

from scripts.evaluate_crossvul import evaluate
from scripts.train_crossvul import ROOT, exclusive, fit
from src.data import CODEBERT, DATASETS, PREPARED, SEEDS


def main():
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Select one free BF16 GPU')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    for dataset in DATASETS:
        data = PREPARED/dataset
        for seed in SEEDS:
            out = ROOT/dataset/f'seed{seed}/label10'
            with exclusive(out):
                for path in ('EA/model.safetensors','EB/model.safetensors','EA/usage.json','EB/usage.json',
                             'crossvul/head.pt','crossvul/training.json','folds.csv','config.json'):
                    if not (out/path).is_file():
                        raise FileNotFoundError(out/path)
                for method in ('direct','unfrozen'):
                    if (out/method/'test.json').is_file():
                        continue
                    print(datetime.now(timezone.utc), dataset, seed, method, flush=True)
                    if not (out/method/'training.json').is_file():
                        fit(out, dataset, 10, seed, CODEBERT, data/f'seed{seed}/label10.jsonl',
                            data/'valid.jsonl', method, device)
                    evaluate(out, method, data/'test.jsonl', device)


if __name__ == '__main__':
    with exclusive(ROOT):
        main()
