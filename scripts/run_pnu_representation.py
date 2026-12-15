"""Matched frozen CLS and end-to-end PN/PNU after base CodeBERT or five MLM epochs."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts.analyze_pnu import evaluate_saved
from scripts.run_baseline_benchmarks import load_model, protocol
from scripts.run_icvul import read_csv, write_csv, write_json
from scripts.run_mlm_pnu import EPOCHS, ROOT as MLM
from scripts.run_motivation import score
from scripts.run_pnu import DATASETS, risk_checkpoint
from scripts.run_pnu_rank import OUTPUT as BASE, matched_data, matched_inputs
from scripts.run_pnu_tapt import check_heads
from src.evaluation import CLASSIFICATION_METRICS, evaluate
from src.model import embed, predict, tokenize
from src.pnu import train_risk

ROOT = Path('results/pnu_representation')


def read(path):
    return json.loads(path.read_text())


def cached_cls(path, start, tokenizer, inputs, positions, cfg, device):
    if not path.is_file():
        begin = perf_counter()
        model = load_model(start, device)
        vectors = embed(model.roberta, tokenizer, inputs, positions, cfg['eval_batch_size'], device, cfg['bf16'])
        del model
        temp = path.with_suffix('.tmp')
        with temp.open('wb') as stream:
            np.savez(stream, positions=positions, vectors=vectors)
        temp.replace(path)
        print(path, vectors.shape, f'{perf_counter()-begin:.1f}s', flush=True)
    with np.load(path) as data:
        vectors = data['vectors']
        if data['positions'].tolist() != positions or len(vectors) != len(positions) or not np.isfinite(vectors).all():
            raise ValueError(f'Invalid CLS cache in {path}')
    return dict(zip(positions, torch.from_numpy(vectors), strict=True))


def labeled_metrics(model, tokenizer, inputs, labeled, rows, cfg, device, out, name, threshold, features):
    ids = sorted(labeled)
    path = out/f'{name}_labeled.csv'
    if not path.is_file():
        p = predict(model, tokenizer, inputs, ids, cfg['eval_batch_size'], device, cfg['bf16'], cls_features=features)
        write_csv(path, ('source_row', 'label', 'probability'),
                  ((rows[i].source_row, labeled[i], prob) for i, prob in zip(ids, p, strict=True)))
    records = read_csv(path)
    y = [labeled[i] for i in ids]
    if [int(r['source_row']) for r in records] != [rows[i].source_row for i in ids] or [
            int(r['label']) for r in records] != y:
        raise ValueError(f'Mismatched visible labels in {path}')
    return evaluate(y, np.asarray([float(r['probability']) for r in records]), threshold)


def run(dataset, device):
    suffix, rows, splits, labeled, pool, cfg = matched_data(dataset, 5, device)
    out = ROOT/suffix
    out.mkdir(parents=True, exist_ok=True)
    base = BASE/suffix
    adapted = MLM/suffix/'staged'
    archived_pnu = adapted/'pnu_original_steps'
    start = {'codebert': Path(cfg['model']), 'mlm5': adapted/'mlm'}
    base_cfg, mlm_cfg = read(base/'config.json'), read(archived_pnu/'config.json')
    epochs = read(adapted/'mlm_epochs.json')
    if (any(base_cfg[k] != v for k, v in cfg.items()) or mlm_cfg['classification'] != cfg
            or mlm_cfg['start'] != str(start['mlm5']) or mlm_cfg['mlm_epochs'] != EPOCHS
            or base_cfg['objectives']['pn'] != ['pn', 'none'] or base_cfg['objectives']['pnu'] != ['pnu', 'none']
            or len(epochs) != EPOCHS or any(e['mlm_draws'] != len(splits['train'])
                                           or e['mlm_distinct'] != len(splits['train']) for e in epochs)):
        raise ValueError(f'Mismatched original models for {dataset}')
    reused = {('codebert', 'pn'): base, ('codebert', 'pnu'): base, ('mlm5', 'pnu'): archived_pnu}
    protocol(out, dict(classification=cfg, start={k:str(v) for k,v in start.items()},
                       frozen='eval CLS cached before training; original classifier stays trainable',
                       reused={f'{a}_full_{b}':str(v) for (a,b),v in reused.items()}))
    check_heads(start['codebert'], start['mlm5'])
    tokenizer, inputs = matched_inputs(rows, splits, labeled, pool, cfg)
    positions = [i for i, x in enumerate(inputs) if x is not None]
    references = {s: {rows[i].source_row for i in splits[s]} for s in ('valid', 'test')}
    truth = {rows[i].source_row:rows[i].label for s in references for i in splits[s]}
    summary = []

    for init, path in start.items():
        features = cached_cls(out/f'{init}_cls.npz', path, tokenizer, inputs, positions, cfg, device)
        for encoder, cache in [('frozen', features), ('full', None)]:
            for objective in ('pn', 'pnu'):
                name = f'{init}_{encoder}_{objective}'
                archive = reused.get((init, objective)) if encoder == 'full' else None
                folder, key = (archive, objective) if archive is not None else (out, name)
                checkpoint = folder/key
                model = None
                if archive is None:
                    mode = 'pn' if objective == 'pn' else cfg['pnu_mode']
                    model = risk_checkpoint(checkpoint, path, tokenizer, inputs, labeled, pool, mode, cfg, device,
                                            ranking='none', cls_features=cache)
                    if not (folder/f'{key}.json').is_file() or not (folder/f'{key}_predictions.csv').is_file():
                        if model is None:
                            model = load_model(checkpoint, device)
                        score(model, tokenizer, inputs, rows, splits, cfg, device, folder, key, cls_features=cache)
                metric = evaluate_saved(folder/f'{key}.json', folder/f'{key}_predictions.csv', truth, references)
                usage = read(folder/f'{key}_usage.json')
                ref = read(base/f'{objective}_usage.json')
                trace = folder/f'{key}_risks.csv'
                risks = read_csv(trace)
                if (any(usage[k] != ref[k] for k in ('updates', 'prior', 'sample_draws', 'unique_samples', 'tokens'))
                        or len(risks) != cfg['steps'] or not (checkpoint/'model.safetensors').is_file()
                        or not np.isfinite([float(r['loss']) for r in risks]).all()):
                    raise ValueError(f'Mismatched training run {checkpoint}')
                if model is None and not (out/f'{name}_labeled.csv').is_file():
                    model = load_model(checkpoint, device)
                metric['labeled'] = labeled_metrics(model, tokenizer, inputs, labeled, rows, cfg, device, out, name,
                                                   metric['threshold'], cache)
                del model
                write_json(out/f'{name}_evaluation.json', metric)
                print(name, 'test', metric['test']['mcc'], metric['test']['pr_auc'], flush=True)
                for split in ('labeled', 'valid', 'test'):
                    summary.append(dict(dataset=dataset, init=init, encoder=encoder, objective=objective, split=split,
                                        reused=archive is not None, steps=cfg['steps'], threshold=metric['threshold'],
                                        mean_loss=usage['mean_risks']['loss'], final_pn=float(risks[-1]['pn']),
                                        trace=str(trace), **{k:metric[split][k] for k in CLASSIFICATION_METRICS}))
        del features, cache
    with (out/'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(summary)


def probe_trained(dataset, device):
    suffix, rows, splits, labeled, _, cfg = matched_data(dataset, 5, device)
    previous = ROOT/suffix
    parent = read(previous/'config.json')
    if parent['classification'] != cfg:
        raise ValueError(f'Previous PN/PNU protocol differs for {dataset}')
    out = previous/'trained_encoder_probe'
    sources = {}
    for init in ('codebert', 'mlm5'):
        for objective in ('pn', 'pnu'):
            key = f'{init}_full_{objective}'
            archive = parent['reused'].get(key)
            sources[f'{init}_{objective}'] = Path(archive)/objective if archive else previous/key
    fit_probes(dataset, out, rows, splits, labeled, cfg, sources, device)


def fit_probes(dataset, out, rows, splits, labeled, cfg, sources, device):
    out.mkdir(parents=True, exist_ok=True)
    # Batch size 16 keeps the same eight positive and eight negative draws as the full runs.
    probe = dict(cfg, batch_size=cfg['positive_batch']+cfg['negative_batch'],
                 unlabeled_batch=0, unlabeled_pool=0)
    protocol(out, dict(classification=probe, head_initialization=cfg['model'],
                       training='fixed CLS; labeled PN only', encoders={k:str(v) for k,v in sources.items()}))
    positions = sorted(labeled.keys() | set(splits['valid']) | set(splits['test']))
    tokenizer, tokens = tokenize([rows[i] for i in positions], cfg['model'], cfg['max_length'])
    inputs = dict(zip(positions, tokens, strict=True))
    references = {s:{rows[i].source_row for i in splits[s]} for s in ('valid', 'test')}
    truth = {rows[i].source_row:rows[i].label for s in references for i in splits[s]}
    summary = []

    for name, source in sources.items():
        if not (source/'model.safetensors').is_file():
            raise FileNotFoundError(source/'model.safetensors')
        features = cached_cls(out/f'{name}_cls.npz', source, tokenizer, inputs, positions, cfg, device)
        weights = out/f'{name}_classifier.pt'
        trace = out/f'{name}_risks.csv'
        usage_path = out/f'{name}_usage.json'
        if not all(path.is_file() for path in (weights, trace, usage_path)):
            # Load the base model to get only its seed-42 classification head. All forward
            # features come from the selected trained checkpoint, so save only the probe head.
            model, header, risks, usage = train_risk(cfg['model'], tokenizer, inputs, labeled, [], 'pn',
                                                    probe, device, name, cls_features=features)
            write_csv(trace, ('update', *header), ((i, *values) for i, values in enumerate(risks, 1)))
            write_json(usage_path, usage)
            temporary = weights.with_suffix('.tmp')
            torch.save({k:v.cpu() for k,v in model.classifier.state_dict().items()}, temporary)
            temporary.replace(weights)
        else:
            model = load_model(cfg['model'], device)
            model.classifier.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
            usage = read(usage_path)

        expected = dict(positive=probe['steps']*cfg['positive_batch'],
                        negative=probe['steps']*cfg['negative_batch'], unlabeled=0)
        if usage['updates'] != probe['steps'] or usage['sample_draws'] != expected:
            raise ValueError(f'Probe sampled unexpected training data in {name}')
        if not (out/f'{name}.json').is_file() or not (out/f'{name}_predictions.csv').is_file():
            score(model, tokenizer, inputs, rows, splits, cfg, device, out, name, cls_features=features)
        metric = evaluate_saved(out/f'{name}.json', out/f'{name}_predictions.csv', truth, references)
        metric['labeled'] = labeled_metrics(model, tokenizer, inputs, labeled, rows, cfg, device, out, name,
                                           metric['threshold'], features)
        write_json(out/f'{name}_evaluation.json', metric)
        print(dataset, name, 'probe test', metric['test']['mcc'], metric['test']['pr_auc'], flush=True)
        for split in ('labeled', 'valid', 'test'):
            summary.append(dict(dataset=dataset, init=name.split('_')[0], source_objective=name.split('_')[1],
                                split=split, steps=probe['steps'], threshold=metric['threshold'],
                                mean_loss=usage['mean_risks']['loss'], **{k:metric[split][k] for k in CLASSIFICATION_METRICS}))
        del model, features

    with (out/'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=DATASETS)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--probe-trained', action='store_true',
                        help='Freeze the end-to-end PN/PNU checkpoints and train labeled-only heads.')
    args = parser.parse_args()
    for dataset in args.datasets:
        (probe_trained if args.probe_trained else run)(dataset, torch.device(args.device))
