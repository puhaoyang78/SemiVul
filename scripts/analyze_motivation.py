"""Frozen representation and shared-head diagnostics on the labeled folds and validation set."""
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from src.crossvul import configuration, folds, readout
from src.data import CODEBERT, DATASETS, PREPARED, SEEDS, labels_for, read_functions
from src.evaluation import evaluate, validation_threshold
from src.io_utils import read_csv, read_json, table
from src.model import encode, initialize, tokenize

OUT = Path('results/motivation')
HEADS = {'in_fold': 'within', 'out_of_fold': 'crossvul'}
METRICS = ('pr_auc', 'roc_auc', 'mcc', 'f1')


def separation(cls, y):
    """Cosine pairs via vector sums. Diagonal terms are explicitly subtracted."""
    x = cls.double()
    norms = x.norm(dim=1, keepdim=True)
    if not torch.isfinite(norms).all() or (norms == 0).any():
        raise ValueError('Undefined CLS cosine')
    x = x/norms
    centers, within, counts = [], [], []
    for label in (1, 0):
        z = x[y == label]
        n = len(z)
        if n < 2:
            raise ValueError('Each class needs at least two rows per fold')
        total = z.sum(0)
        centers.append(total/n)
        within.append(float((total.dot(total)-z.square().sum())/(n*(n-1))))
        counts.append(n)
    between = float(centers[0].dot(centers[1]))
    return dict(positive=counts[0], negative=counts[1], within_positive=within[0],
                within_negative=within[1], between=between, separation=mean(within)-between)


def inputs(dataset, seed, folder, valid):
    train = read_functions(PREPARED/dataset/f'seed{seed}/label10.jsonl')
    cfg = read_json(folder/'config.json')
    expected = configuration(dataset, 10, np.array([r.label for r in train]), seed, cfg['model'])
    if any(cfg[k] != expected[k] for k in ('dataset','seed','percent','samples','max_length','bf16',
                                            'eval_batch_size','EA','EB','head')):
        raise ValueError(f'Unexpected training protocol in {folder}')
    labels = {r.source_row: r.label for r in train}
    if labels != labels_for(dataset, seed, 10) or labels.keys() & {r.source_row for r in valid}:
        raise ValueError(f'Labeled membership mismatch in {folder}')
    assignments = read_csv(folder/'folds.csv')
    if [(int(a['source_row']), int(a['label'])) for a in assignments] != list(labels.items()):
        raise ValueError(f'Fold order differs from training rows in {folder}')
    y = np.array(list(labels.values()))
    a = np.array([r['fold']=='A' for r in assignments])
    if {r['fold'] for r in assignments} != {'A','B'} or not np.array_equal(a, folds(y, seed)):
        raise ValueError(f'Fold membership mismatch in {folder}')
    for name, mask in [('EA',a), ('EB',~a)]:
        usage = read_json(folder/name/'usage.json')
        if (usage['steps'], usage['labeled'], usage['positives']) != (cfg[name]['steps'], mask.sum(), y[mask].sum()):
            raise ValueError(f'Invalid encoder budget in {folder/name}')
    reference = read_csv(folder/'ensemble/valid.csv')
    if [(int(r['source_row']),int(r['label'])) for r in reference] != [(r.source_row,r.label) for r in valid]:
        raise ValueError(f'Validation rows mismatch in {folder}')
    return train, cfg, y, a, [float(r['probability']) for r in reference]


def probabilities(head, features, tokens, size, device):
    # Keep the original validation batch shapes, including the final short batch.
    order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
    result = torch.empty(len(order))
    for start in range(0, len(order), size):
        positions = order[start:start+size]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits, _ = readout(head, features[positions].to(device))
        result[positions] = logits.softmax(1)[:,1].cpu()
    return result


def head_metrics(y, v, a, scores, within):
    # Training uses the exact single representation supplied to this head for each row.
    first, second = scores['EA'], scores['EB']
    train = torch.where(torch.from_numpy(a if within else ~a), first[0], second[0]).double().numpy()
    valid = ((first[1]+second[1])/2).double().numpy()
    threshold = validation_threshold(v, valid)
    result = dict(train_n=len(y), valid_n=len(v), threshold=threshold)
    for split, truth, p in [('train', y, train), ('valid', v, valid)]:
        metrics = evaluate(truth, p, threshold)
        result.update({split+'_'+k: float(metrics[k]) for k in METRICS})
    for k in METRICS:
        result['gap_'+k] = result['train_'+k]-result['valid_'+k]
    return result, valid


@torch.inference_mode()
def analyze(dataset, seed, valid, tokenizer, validation, device):
    folder = Path('results/vulfold')/dataset/f'seed{seed}/label10'
    train, cfg, y, a, reference = inputs(dataset, seed, folder, valid)
    v = np.array([r.label for r in valid])
    _, tokens = tokenize(train, CODEBERT)
    size = cfg['eval_batch_size']
    states = {key:torch.load(folder/arm/'head.pt', map_location='cpu', weights_only=True)
              for key, arm in HEADS.items()}
    rows, scores = [], {key:{} for key in HEADS}
    cache = torch.load(folder/'representations.pt', map_location='cpu', weights_only=True)
    for index, name in enumerate(('E0','EA','EB')):
        model = initialize(CODEBERT if name=='E0' else folder/name, seed, device).eval().requires_grad_(False)
        x = cache[index-1] if index else encode(model, tokenizer, tokens, range(len(y)), size, device, cfg['bf16'], cls=True)
        for fold, mask in [('A',a), ('B',~a)]:
            exposure = 'reference' if name=='E0' else 'seen' if name=='E'+fold else 'unseen'
            rows.append(dict(dataset=dataset, seed=seed, encoder=name, fold=fold, exposure=exposure,
                             **separation(x[mask], y[mask])))
        if name != 'E0':
            z = encode(model, tokenizer, validation, range(len(v)), size, device, cfg['bf16'], cls=True)
            for key, state in states.items():
                model.classifier.load_state_dict(state, strict=True)
                scores[key][name] = (probabilities(model.classifier, x, tokens, size, device),
                                     probabilities(model.classifier, z, validation, size, device))
        del model
    heads = []
    for key in HEADS:
        stats, p = head_metrics(y, v, a, scores[key], key=='in_fold')
        if key=='out_of_fold':
            np.testing.assert_array_equal(p, reference, err_msg=f'Validation replay failed in {folder}')
        heads.append(dict(dataset=dataset, seed=seed, head=key, **stats))
    return rows, heads


def summarize(representations, heads):
    rep_pairs, head_pairs = [], []
    values = defaultdict(list)
    for dataset in DATASETS:
        for seed in SEEDS:
            group = dict(dataset=dataset, seed=seed)
            samples = [r for r in representations if r['dataset']==dataset and r['seed']==seed]
            h = {r['head']:r for r in heads if r['dataset']==dataset and r['seed']==seed}
            if {(r['encoder'],r['fold']) for r in samples} != {(e,f) for e in ('E0','EA','EB') for f in 'AB'}:
                raise ValueError(f'Incomplete representations in {group}')
            for r in samples:
                values[dataset, r['encoder']+'('+r['fold']+')', 'separation'].append(r['separation'])
            s = {k:mean(r['separation'] for r in samples if r['exposure']==k)
                 for k in ('reference','seen','unseen')}
            s.update(seen_gain=s['seen']-s['reference'], unseen_gain=s['unseen']-s['reference'],
                     seen_minus_unseen=s['seen']-s['unseen'])
            rep_pairs.append(dict(**group, **s))
            for key, value in s.items():
                values[dataset, 'fold_mean', key].append(value)
            delta = {}
            for split in ('train','valid','gap'):
                for metric in METRICS:
                    key = split+'_'+metric
                    delta[key] = h['out_of_fold'][key]-h['in_fold'][key]
                    for name in HEADS:
                        values[dataset, name, key].append(h[name][key])
                    values[dataset, 'out_minus_in', key].append(delta[key])
            head_pairs.append(dict(**group, **delta))
    if any(len(x)!=len(SEEDS) for x in values.values()):
        raise ValueError('Expected three seed values per summary row')
    summary = [dict(dataset=d, source=k, metric=m, n=len(x), mean=mean(x), sd=stdev(x))
               for (d,k,m), x in values.items()]
    for name, rows in [('separation', representations), ('separation_pairs', rep_pairs), ('heads', heads),
                       ('head_pairs', head_pairs), ('summary', summary)]:
        table(OUT/(name+'.csv'), rows)


def main():
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Select one free BF16 GPU')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    OUT.mkdir(parents=True, exist_ok=True)
    representations, heads = [], []
    for dataset in DATASETS:
        valid = read_functions(PREPARED/dataset/'valid.jsonl')
        tokenizer, validation = tokenize(valid, CODEBERT)
        for seed in SEEDS:
            print(dataset, seed, 'extracting frozen CLS', flush=True)
            r, h = analyze(dataset, seed, valid, tokenizer, validation, device)
            representations.extend(r)
            heads.extend(h)
            print(dataset, seed, 'validation replay exact', [v['valid_pr_auc'] for v in h], flush=True)
    summarize(representations, heads)


if __name__ == '__main__':
    main()
