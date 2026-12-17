"""Compare joint risk and consistency for frozen, cross-fitted CodeBERT heads."""

import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification

from scripts.run_baseline_benchmarks import load_model, protocol
from scripts.run_crossfit_probe import ROOT as CROSSFIT
from scripts.run_icvul import read_csv, write_csv, write_json
from scripts.run_label_reuse_probe import METRICS, ROOT as REUSE, load_features
from scripts.run_pnu import DATASETS, original_data
from scripts.run_pnu_representation import read
from src.evaluation import evaluate, validation_threshold
from src.model import embed, optimize, tokenize
from src.pnu import bce_risks, sample_schedule

ROOT = Path('results/crossfit_risk')
ARMS = {'bce': 0, 'brier': 0, 'consistency': 1, 'joint': -1, 'shuffled': -1}
BCE_ARMS = {'bce': 0, 'bce_consistency': 1, 'bce_shuffled': 1}
BCE_ROOT = Path('results/crossfit_bce_consistency')
U_BATCH = 32
TRACE = ('objective', 'supervised', 'loss_ea', 'loss_eb', 'batch_d', 'batch_mean_ea', 'batch_mean_eb')


def shuffled_indices(size, seed):
    indices = np.arange(size)
    rng = np.random.default_rng(seed)
    while True:
        paired = rng.permutation(indices)
        if np.all(indices != paired):
            return paired


def pool_cls(path, encoder, rows, ids, known, cfg, device):
    """Store full U in split order, encoding only missing rows in bounded blocks."""
    shape = (len(ids), 768)
    if not path.is_file():
        start = perf_counter()
        pending = path.with_suffix('.tmp')
        data = np.lib.format.open_memmap(pending, mode='w+', dtype=np.float32, shape=shape)
        model = load_model(encoder, device)
        chunk = 4096
        for begin in range(0, len(ids), chunk):
            block = ids[begin:begin + chunk]
            missing = [i for i in block if i not in known]
            if missing:
                tokenizer, tokens = tokenize([rows[i] for i in missing], cfg['model'], cfg['max_length'])
                vectors = embed(model.roberta, tokenizer, tokens, list(range(len(missing))), cfg['eval_batch_size'],
                                device, cfg['bf16'])
                if not np.isfinite(vectors).all():
                    raise ValueError(f'Nonfinite CLS values in {path} at block {begin}')
            extracted = iter(vectors if missing else ())
            for offset, i in enumerate(block, begin):
                data[offset] = known[i].numpy() if i in known else next(extracted)
            if begin % (chunk * 8) == 0 or begin + len(block) == len(ids):
                print(path, f'{begin + len(block)}/{len(ids)} cached', flush=True)
        data.flush()
        del data, model
        pending.replace(path)
        print(path, f'{perf_counter() - start:.1f}s', flush=True)
    data = np.load(path, mmap_mode='c')
    if data.shape != shape or data.dtype != np.float32:
        raise ValueError(f'Incompatible U cache in {path}')
    return torch.from_numpy(data).to(device)


def fold_batches(labels, features, cfg, device):
    steps, seed = cfg['steps'], cfg['seed']
    p, n = [sorted(i for i, y in labels.items() if y == k) for k in (1, 0)]
    ids = p + n
    position = {i: j for j, i in enumerate(ids)}
    draws = np.concatenate((sample_schedule(p, 8, steps, seed), sample_schedule(n, 8, steps, seed + 1)), axis=1)
    schedule = [[position[i] for i in batch] for batch in draws]
    return torch.stack([features[i] for i in ids]).to(device), torch.tensor(schedule, device=device), len(p) / len(ids)


def supervised_loss(logits, prior, bce):
    if bce:
        z = logits[:, 1] - logits[:, 0]
        return bce_risks(z[:8], z[8:], z[:0], prior)['pn']
    p = logits.softmax(dim=-1)[:, 1]
    return prior * (1 - p[:8]).square().mean() + (1 - prior) * p[8:].square().mean()


def disagreement(p, q):
    return (p - q).square().mean() / 4


def head_logits(head, cls):
    return head(cls.unsqueeze(1)).float()


def train_heads(arm, coefficient, initial, folds, pools, draws, perm, cfg, device, rng):
    heads = torch.nn.ModuleList(deepcopy(initial) for _ in folds)
    get_state, set_state, initial_state = rng
    set_state(initial_state)
    use_bce = arm in BCE_ARMS
    shuffled = arm in ('shuffled', 'bce_shuffled')
    trace = []

    def batches():
        for s in range(cfg['steps']):
            ea, eb = (vectors[schedule[s]] for vectors, schedule, _ in folds)
            if coefficient:
                ids = draws[s]
                yield ea, eb, pools[0][ids], pools[1][perm[ids] if shuffled else ids]
            else:
                yield ea, eb, None, None

    def objective(net, batch):
        ea, eb, ua, ub = batch
        # Match the independent replay: both heads draw the original fold dropout stream.
        state = get_state()
        logits_a = head_logits(net[0], ea)
        set_state(state)
        logits_b = head_logits(net[1], eb)
        la = supervised_loss(logits_a, folds[0][2], use_bce)
        lb = supervised_loss(logits_b, folds[1][2], use_bce)
        d = mean_a = mean_b = la.new_zeros(())
        if coefficient:
            net.eval()
            p = head_logits(net[0], ua).softmax(dim=-1)[:, 1]
            q = head_logits(net[1], ub).softmax(dim=-1)[:, 1]
            net.train()
            d, mean_a, mean_b = disagreement(p, q), p.mean(), q.mean()
        sup = (la + lb) * .5
        loss = sup + coefficient * d
        trace.append(torch.stack([x.detach() for x in (loss, sup, la, lb, d, mean_a, mean_b)]))
        # Use per-head gradient units for AdamW and clipping, matching the original BCE.
        return 2 * loss

    start = perf_counter()
    optimize(heads, batches(), objective, cfg, device, arm, clip_modules=heads)
    history = torch.stack(trace).cpu().numpy()
    if len(history) != cfg['steps'] or not np.isfinite(history).all():
        raise ValueError(f'Incomplete or nonfinite training trace for {arm}')
    return heads.eval(), history, perf_counter() - start


@torch.inference_mode()
def probabilities(head, values, batch_size, cfg, device):
    head.eval()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg['bf16']):
        return torch.cat([head_logits(head, block).softmax(dim=-1)[:, 1] for block in values.split(batch_size)])


def pool_diagnostics(heads, pools, perm, cfg, device):
    p, q = (probabilities(head, x, 1024, cfg, device) for head, x in zip(heads, pools, strict=True))
    return dict(d_matched=disagreement(p, q).item(), d_shuffled=disagreement(p, q[perm]).item(),
                mean_abs_gap=(p-q).abs().mean().item(), decision_disagreement=((p >= .5) != (q >= .5)).float().mean().item(),
                mean_ea=p.mean().item(), mean_eb=q.mean().item(), mean_ensemble=((p+q)/2).mean().item(),
                std_ea=p.std(unbiased=False).item(), std_eb=q.std(unbiased=False).item(),
                positive_ea=(p >= .5).float().mean().item(), positive_eb=(q >= .5).float().mean().item())


def run(dataset, device, arms, output):
    print(dataset, 'loading fixed train and validation splits', flush=True)
    rows, splits, nested = original_data(dataset)
    a, ten = nested[5], nested[10]
    b = {i: y for i, y in ten.items() if i not in a}
    valid = splits['valid']
    pool = sorted(set(splits['train']) - ten.keys())
    archive = CROSSFIT / dataset
    previous = REUSE / dataset
    fold_config = read(archive / 'config.json')
    previous_config = read(previous / 'config.json')
    cfg = fold_config['fold_training']
    paths = [Path(fold_config['encoders'][name]) for name in ('EA', 'EB')]
    if (cfg != previous_config['classification'] or cfg['batch_size'] != 16 or cfg['seed'] != 42
            or fold_config['cohorts'] != previous_config['cohort_counts'] or not a.items() < ten.items()
            or not all((p / 'model.safetensors').is_file() for p in paths)
            or (cfg['bf16'] and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()))):
        raise ValueError(f'Incompatible cross-fit archive for {dataset}')
    source_positions = {rows[i].source_row: i for i in pool}
    anchors = [source_positions[i] for i in fold_config['anchor_source_rows']]
    positions = sorted(ten.keys() | set(valid) | set(anchors))
    out = output / dataset
    cache = ROOT / dataset
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg['seed']
    priors = [sum(x.values()) / len(x) for x in (b, a)]
    protocol(out, dict(crossfit=str(archive), fold_training=cfg, encoders=dict(zip(('EA', 'EB'), map(str, paths))),
                       training_folds={'EA': 'B', 'EB': 'A'}, priors=dict(zip(('EA', 'EB'), priors)),
                       coefficients=arms, unlabeled_count=len(pool), unlabeled_batch=U_BATCH,
                       u_sample_seed=seed + 2, permutation_seed=seed + 3,
                       optim_gradient_scale=2, dropout={'supervised': 'matched prior fold stream', 'd': 'disabled'},
                       threshold='validation max MCC', metric='validation pr_auc'))
    tokenizer, tokens = tokenize([rows[i] for i in positions], cfg['model'], cfg['max_length'])
    inputs = dict(zip(positions, tokens, strict=True))
    original = sorted(a.keys() | set(valid) | set(splits['test']))
    archived_cls = [
        [(Path(previous_config['cls_archives']['EA']), original), (previous / 'EA_missing_cls.npz', sorted(b)),
         (archive / 'ea_cls.npz', sorted(anchors))],
        [(archive / 'eb_cls.npz', positions)],
    ]
    cls = [load_features(files, positions, out / f'{name}_missing_cls.npz', path, tokenizer, inputs, cfg, device)[0]
           for name, files, path in zip(('ea', 'eb'), archived_cls, paths, strict=True)]
    folds = [fold_batches(labels, features, cfg, device) for labels, features in zip((b, a), cls, strict=True)]
    validation = [torch.stack([features[i] for i in valid]).to(device) for features in cls]
    target = np.asarray([rows[i].label for i in valid])
    expected = read_csv(archive / 'validation_predictions.csv')
    if [(int(r['source_row']), int(r['label'])) for r in expected] != [(rows[i].source_row, rows[i].label) for i in valid]:
        raise ValueError(f'Validation rows differ from the archived cross-fit run for {dataset}')
    torch.manual_seed(seed)
    initial = AutoModelForSequenceClassification.from_pretrained(cfg['model'], num_labels=2, local_files_only=True).classifier.to(device)
    if device.type == 'cuda':
        get_state = lambda: torch.cuda.get_rng_state(device)
        set_state = lambda state: torch.cuda.set_rng_state(state, device)
    else:
        get_state, set_state = torch.get_rng_state, torch.set_rng_state
    rng = (get_state, set_state, get_state())
    generator = np.random.default_rng(seed + 2)
    draw_values = np.stack([generator.choice(len(pool), U_BATCH, replace=False) for _ in range(cfg['steps'])])
    draws = torch.from_numpy(draw_values).to(device)
    perm = torch.from_numpy(shuffled_indices(len(pool), seed + 3)).to(device)

    all_predictions, metrics, diagnostics, traces, elapsed = {}, [], [], [], {}
    pools = None
    for arm, coefficient in arms.items():
        heads, history, elapsed[arm] = train_heads(arm, coefficient, initial, folds, pools, draws, perm, cfg, device, rng)
        pa, pb = [probabilities(head, x, cfg['eval_batch_size'], cfg, device).double().cpu().numpy()
                  for head, x in zip(heads, validation, strict=True)]
        average = (pa + pb) / 2
        all_predictions.update({(arm, 'EA'): pa, (arm, 'EB'): pb, (arm, 'overall'): average})
        if arm == 'bce':
            replay = {key: float(np.max(np.abs(p - np.asarray([float(r[f'cross_ensemble_{key}']) for r in expected]))))
                      for key, p in [('EA', pa), ('EB', pb), ('overall', average)]}
            print(dataset, 'BCE replay max score differences', replay, flush=True)
            cache.mkdir(parents=True, exist_ok=True)
            pools = [pool_cls(cache / f'{name}_u_cls.npy', path, rows, pool, features, cfg, device)
                     for name, path, features in zip(('ea', 'eb'), paths, cls, strict=True)]
            diagnostics.append(dict(dataset=dataset, method='initial', **pool_diagnostics((initial, initial), pools, perm, cfg, device)))
        diagnostics.append(dict(dataset=dataset, method=arm, **pool_diagnostics(heads, pools, perm, cfg, device)))
        for branch, p in [('EA', pa), ('EB', pb), ('overall', average)]:
            t = validation_threshold(target, p)
            result = evaluate(target, p, t)
            metrics.append(dict(dataset=dataset, method=arm, branch=branch, threshold=t,
                                **{k: result[k] for k in METRICS}, brier=float(np.mean((p-target)**2)),
                                mean_probability=float(p.mean())))
        print(dataset, arm, [metrics[-1][k] for k in METRICS], flush=True)
        for section, block in enumerate(np.array_split(history, 10), 1):
            means = block.mean(axis=0, dtype=np.float64)
            if not coefficient:
                means[5:] = np.nan
            traces.append((dataset, arm, section, len(block), *(None if np.isnan(x) else float(x) for x in means)))
        write_csv(out / f'{arm}_steps.csv', ('step', *TRACE), ((i, *row) for i, row in enumerate(history, 1)),
                  lineterminator='\n')

    write_csv(out / 'losses.csv', ('dataset', 'method', 'training_decile', 'steps', *TRACE), traces, lineterminator='\n')
    for name, records in [('metrics', metrics), ('unlabeled', diagnostics)]:
        write_csv(out / f'{name}.csv', tuple(records[0]), (r.values() for r in records), lineterminator='\n')
    write_csv(out / 'validation_predictions.csv', ('source_row', 'label', *(f'{m}_{b}' for m, b in all_predictions)),
              ((rows[i].source_row, *record) for i, *record in zip(valid, target, *all_predictions.values(), strict=True)),
              lineterminator='\n')
    write_json(out / 'usage.json', dict(bce_replay_max_probability_difference=replay, optimization_seconds=elapsed,
                                       steps_per_head=cfg['steps'], supervised_draws_per_head=16*cfg['steps'],
                                       unlabeled_draws_per_head={m: (U_BATCH*cfg['steps'] if w else 0) for m, w in arms.items()},
                                       unlabeled_distinct_training=int(np.unique(draw_values).size)))
    return metrics


def summarize(cases, arms, pairs, output):
    differences, gains = [], []
    for rows in cases:
        by = {(r['method'], r['branch']): r for r in rows}
        dataset = rows[0]['dataset']
        for arm, reference in pairs:
            for branch in ('overall', 'EA', 'EB'):
                differences.append(dict(dataset=dataset, method=arm, reference=reference, branch=branch,
                                        **{k: by[arm, branch][k] - by[reference, branch][k] for k in METRICS}))
        for method in arms:
            gains.append(dict(dataset=dataset, method=method, **{
                k: by[method, 'overall'][k] - max(by[method, 'EA'][k], by[method, 'EB'][k]) for k in METRICS}))
    for name, records in [('contrasts', differences), ('ensemble_gain', gains)]:
        write_csv(output / f'{name}.csv', tuple(records[0]), (r.values() for r in records), lineterminator='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--bce-consistency', action='store_true', help='Run the positive consistency controls with BCE.')
    args = parser.parse_args()
    if args.bce_consistency:
        arms, output = BCE_ARMS, BCE_ROOT
        pairs = [('bce_consistency', 'bce'), ('bce_consistency', 'bce_shuffled'), ('bce_shuffled', 'bce')]
    else:
        arms, output = ARMS, ROOT
        pairs = [('brier', 'bce'), ('joint', 'brier'), ('joint', 'consistency'), ('joint', 'shuffled'), ('joint', 'bce')]
    summarize([run(dataset, torch.device(args.device), arms, output) for dataset in DATASETS], arms, pairs, output)
