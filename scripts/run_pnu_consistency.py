"""Two independent dropout forwards per update, with matched PN/PNU controls."""

import argparse
from pathlib import Path
from time import perf_counter

import torch
import transformers

from scripts.analyze_factorial import read_json
from scripts.run_baseline_benchmarks import load_model, protocol
from scripts.run_icvul import write_csv, write_json
from scripts.run_pnu import DATASETS, SEED, risk_checkpoint, score_checkpoint
from scripts.run_pnu_rank import matched_data, matched_inputs
from scripts.run_pnu_tapt import OUTPUT as TAPT
from src.model import batches


OUTPUT = Path('results/pnu_consistency')
ARMS = {'pn': ('pn', 'none'), 'pn_u': ('pn', 'u'), 'pnu': ('pnu', 'none'),
        'pnu_l': ('pnu', 'l'), 'pnu_u': ('pnu', 'u')}
SEEDS = (42, 1234, 123456)


@torch.inference_mode()
def dropout_probe(model, tokenizer, inputs, rows, test, config, device, path):
    # Separate fixed dropout stream for diagnosis only. Never used for thresholds.
    torch.manual_seed(config['probe_seed'])
    model.train()
    records = []
    for ids, batch in batches(tokenizer, inputs, test, config['eval_batch_size'], device):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config['bf16']):
            logits = torch.stack([model(**batch).logits.float() for _ in range(2)])
        margins = (logits[:, :, 1] - logits[:, :, 0]).T.cpu().tolist()
        records.extend((rows[i].source_row, *z) for i, z in zip(ids, margins, strict=True))
    model.eval()
    tmp = path.with_suffix('.tmp')
    write_csv(tmp, ('source_row', 'margin1', 'margin2'), records)
    tmp.replace(path)


def run(dataset, arms, seed, device):
    suffix, rows, splits, initial, pool, config = matched_data(dataset, 5, device)
    archive = TAPT / suffix
    previous = read_json(archive / 'config.json')
    if (previous['classification'] != config or previous['mlm_source'] != 'unlabeled_train'
            or config['torch'] != torch.__version__ or config['transformers'] != transformers.__version__):
        raise ValueError('Expected the original 5% MLM-U checkpoint and classification protocol')
    start = archive / 'mlm'
    out = OUTPUT / dataset / f'seed{seed}' / 'label5'
    out.mkdir(parents=True, exist_ok=True)
    config.update(seed=seed, data_seed=SEED, checkpoint=str(start), forwards_per_batch=2,
                  consistency_weight=.5, arms={k: list(v) for k, v in ARMS.items()}, probe_seed=seed + 10000)
    protocol(out, config)
    tokenizer, inputs = matched_inputs(rows, splits, initial, pool, config)
    for name in arms:
        risk, consistency = ARMS[name]
        mode = config['pnu_mode'] if risk == 'pnu' else 'pn'
        path = out / name
        print(dataset, seed, name, mode, consistency, flush=True)
        model = risk_checkpoint(path, start, tokenizer, inputs, initial, pool, mode,
                                dict(config, consistency=consistency), device)
        begin = perf_counter()
        score_checkpoint(model, path, name, tokenizer, inputs, rows, splits, config, device, out)
        probe = out / f'{name}_dropout.csv'
        if not probe.exists():
            if model is None:
                model = load_model(path, device)
            dropout_probe(model, tokenizer, inputs, rows, splits['test'], config, device, probe)
            write_json(out / f'{name}_evaluation.json', dict(seconds=perf_counter() - begin,
                                                            dropout_examples=len(splits['test'])))
        del model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', choices=DATASETS, nargs='+')
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=tuple(ARMS))
    parser.add_argument('--seed', type=int, choices=SEEDS, default=SEED)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.seed != SEED and not read_json(OUTPUT / 'seed42.json')['validation_gate']['expand']:
        parser.error('The seed-42 validation gate did not pass')
    for dataset in args.datasets:
        run(dataset, dict.fromkeys(args.arms), args.seed, torch.device(args.device))
