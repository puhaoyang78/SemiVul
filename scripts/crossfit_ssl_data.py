"""Frozen cross-fit inputs and teacher targets for the end-to-end experiments."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts.run_baseline_benchmarks import load_model
from scripts.run_crossfit_probe import ROOT as CROSSFIT
from scripts.run_crossfit_risk import ROOT as RISK_CACHE, probabilities
from scripts.run_icvul import read_csv, write_json
from scripts.run_label_reuse_probe import ROOT as REUSE, load_features
from scripts.run_pnu import ROOT as PN, original_data
from scripts.run_pnu_representation import read
from src.crossfit_ssl import head_outputs
from src.evaluation import CLASSIFICATION_METRICS, evaluate, validation_threshold
from src.model import tokenize
from src.pnu import train_risk


def metrics(y, p, threshold=None):
    threshold = validation_threshold(y, p) if threshold is None else threshold
    result = evaluate(y, p, threshold)
    return dict(threshold=threshold, **{key: float(result[key]) for key in CLASSIFICATION_METRICS},
                brier=float(np.mean((p - y)**2)), mean_probability=float(p.mean()))


class CrossFitInputs:
    def __init__(self, dataset, output, device, seed=42):
        self.dataset, self.output, self.device = dataset, output, device
        self.rows, self.splits, nested = original_data(dataset, seed)
        splits = self.splits
        self.a, self.labels = nested[5], nested[10]
        self.b = {i: y for i, y in self.labels.items() if i not in self.a}
        self.labeled = sorted(self.labels)
        self.pool = sorted(set(splits['train']) - self.labels.keys())
        self.valid = splits['valid']
        self.y_valid = np.asarray([self.rows[i].label for i in self.valid])
        self.y_labeled = np.asarray([self.labels[i] for i in self.labeled])
        self.pos_l = {i: j for j, i in enumerate(self.labeled)}
        self.pos_u = {i: j for j, i in enumerate(self.pool)}

    def tokenize_train(self, unlabeled=None):
        token_positions = sorted(set(self.labeled) | set(self.valid) | set(self.pool if unlabeled is None else unlabeled))
        print(self.dataset, 'tokenizing', len(token_positions), 'train and validation functions', flush=True)
        self.tokenizer, tokens = tokenize([self.rows[i] for i in token_positions], self.cfg['model'], self.cfg['max_length'])
        self.inputs = dict(zip(token_positions, tokens, strict=True))

    def matrix(self, fold, ids):
        return torch.stack([self.cls[fold][i] for i in ids])

    def combine(self, path, arrays):
        pending = path.with_suffix('.tmp')
        with pending.open('wb') as stream:
            np.savez(stream, **arrays)
        pending.replace(path)

    def checked_targets(self, path, keys):
        data = np.load(path)
        for key, ids in [('labeled_ids', self.labeled), ('pool_ids', self.pool), ('valid_ids', self.valid)]:
            if not np.array_equal(data[key], ids):
                raise ValueError(f'Cached {key} differ in {path}')
        result = {k: data[k] for k in keys}
        data.close()
        for k, values in result.items():
            expected = len({'l': self.labeled, 'u': self.pool, 'v': self.valid}[k.split('_')[0]])
            if values.shape != ((expected, 768) if k.endswith('_r') else (expected,)) or not np.isfinite(values).all():
                raise ValueError(f'Invalid cached targets {k} in {path}')
            if not k.endswith('_r') and (values.min() < 0 or values.max() > 1):
                raise ValueError(f'Invalid cached probabilities {k} in {path}')
        return result

    def target_ids(self):
        return dict(labeled_ids=self.labeled, pool_ids=self.pool, valid_ids=self.valid)


class CrossFitData(CrossFitInputs):
    def __init__(self, dataset, output, device):
        super().__init__(dataset, output, device)
        splits = self.splits
        self.archive = CROSSFIT / dataset
        self.cached = RISK_CACHE / dataset
        previous = REUSE / dataset
        fold = read(self.archive / 'config.json')
        old = read(previous / 'config.json')
        risk = read(self.cached / 'config.json')
        self.cfg = fold['fold_training']
        self.encoders = [Path(fold['encoders'][name]) for name in ('EA', 'EB')]
        self.pnu_mode = read(PN / dataset / 'seed42' / 'label10' / 'selected_pnu.json')['mode']
        counts = {key: {str(k): sum(y == k for y in labels.values()) for k in (0, 1)}
                  for key, labels in [('A', self.a), ('B', self.b)]}
        if not (self.a.items() < self.labels.items() and not self.a.keys() & self.b.keys()
                and fold['cohorts'] == counts == old['cohort_counts']
                and self.cfg == old['classification'] == risk['fold_training'] and self.cfg['seed'] == 42
                and self.cfg['max_length'] == 512 and risk['training_folds'] == {'EA': 'B', 'EB': 'A'}
                and risk['unlabeled_count'] == len(self.pool)
                and risk['encoders'] == dict(zip(('EA', 'EB'), map(str, self.encoders)))
                and self.pnu_mode in ('nnpu', 'nnnu')):
            raise ValueError(f'Cross-fit protocol does not match for {dataset}')
        for path, labels in zip(self.encoders, (self.a, self.b), strict=True):
            usage = read(path.with_name(path.name + '_usage.json'))
            if (usage['updates'] != self.cfg['steps'] or usage['prior'] != sum(labels.values()) / len(labels)
                    or usage['unique_samples']['positive'] != sum(labels.values())
                    or usage['unique_samples']['negative'] != len(labels) - sum(labels.values())
                    or not (path / 'model.safetensors').is_file()):
                raise ValueError(f'Mismatched native PN checkpoint {path}')
        if self.cfg['bf16'] and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
            raise ValueError('Historical CLS precision requires a BF16-capable GPU')

        # Existing feature files use sorted internal positions, while archived scores use validation order.
        source_to_i = {self.rows[i].source_row: i for i in self.pool}
        anchors = [source_to_i[i] for i in fold['anchor_source_rows']]
        positions = sorted(set(self.labeled) | set(self.valid))
        self.tokenize_train()
        self.cls = []
        archives = [
            [(Path(old['cls_archives']['EA']), sorted(self.a.keys() | set(self.valid) | set(splits['test']))),
             (previous / 'EA_missing_cls.npz', sorted(self.b))],
            [(self.archive / 'eb_cls.npz', sorted(set(positions) | set(anchors)))],
        ]
        for name, encoder, files in zip(('EA', 'EB'), self.encoders, archives, strict=True):
            self.cls.append(load_features(files, positions, output / f'{name}_labeled_valid.npz', encoder,
                                          self.tokenizer, self.inputs, self.cfg, device)[0])
        self.u_features = [np.load(self.cached / f'{name}_u_cls.npy', mmap_mode='c') for name in ('ea', 'eb')]
        if any(x.shape != (len(self.pool), 768) or x.dtype != np.float32 for x in self.u_features):
            raise ValueError(f'Invalid cached U row order or dimensions for {dataset}')
        self.previous = read_csv(self.archive / 'validation_predictions.csv')
        expected = [(self.rows[i].source_row, int(y)) for i, y in zip(self.valid, self.y_valid, strict=True)]
        if [(int(r['source_row']), int(r['label'])) for r in self.previous] != expected:
            raise ValueError(f'Archived validation rows differ for {dataset}')


def fit_head(data, labels, features, name, pooled=False, *, checkpoints=None):
    cfg = dict(data.cfg, batch_size=32 if pooled else 16)
    model, _, _, _ = train_risk(cfg['model'], data.tokenizer, data.inputs, labels, [], 'pn', cfg, data.device, name,
                                cls_features=features, checkpoints=checkpoints)
    return model.classifier.eval().requires_grad_(False)


def head_scores(data, head, vectors):
    with torch.inference_mode():
        result = [probabilities(head, x.to(data.device), data.cfg['eval_batch_size'], data.cfg, data.device).cpu()
                  for x in vectors.split(4096)]
    return torch.cat(result).numpy()


@torch.inference_mode()
def pooled_targets(data, head, left, right, need_repr=True):
    probabilities_, representations = [], []
    batch = data.cfg['eval_batch_size']
    for a, b in zip(left.split(batch), right.split(batch), strict=True):
        with torch.autocast(data.device.type, dtype=torch.bfloat16, enabled=data.cfg['bf16']):
            za, ra, _ = head_outputs(head, a.to(data.device))
            zb, rb, _ = head_outputs(head, b.to(data.device))
        probabilities_.append(torch.column_stack((za.softmax(-1)[:, 1], zb.softmax(-1)[:, 1])).cpu().numpy())
        if need_repr:
            representations.append(((ra + rb) / 2).cpu().numpy())
    p = np.concatenate(probabilities_)
    return p.mean(1), np.concatenate(representations) if need_repr else None, p


def pooled_teacher(data, targets=True):
    directory = data.output / 'pooled_teacher'
    directory.mkdir(exist_ok=True)
    head_path = directory / 'head.pt'
    if head_path.is_file():
        head = load_model(data.cfg['model'], data.device).classifier.eval().requires_grad_(False)
        head.load_state_dict(torch.load(head_path, map_location='cpu', weights_only=True))
    else:
        joined = {i: data.cls[0 if i in data.b else 1][i] for i in data.labels}
        head = fit_head(data, data.labels, joined, 'A3', pooled=True)
    p_valid, r_valid, branches = pooled_targets(data, head, *(data.matrix(k, data.valid) for k in (0, 1)))
    reference = np.asarray([[float(r['pooled_cls_EA']), float(r['pooled_cls_EB'])] for r in data.previous])
    if not np.array_equal(branches, reference):
        raise ValueError(f'A3 branch replay differs for {data.dataset}: {np.abs(branches-reference).max()}')
    if not head_path.is_file():
        pending = head_path.with_suffix('.tmp')
        torch.save({k: v.cpu() for k, v in head.state_dict().items()}, pending)
        pending.replace(head_path)
    write_json(directory / 'replay.json', dict(max_probability_difference=0., validation_count=len(p_valid)))
    if not targets:
        return head, None
    path = directory / 'targets.npz'
    keys = [f'{part}_{field}' for part in ('l', 'u', 'v') for field in ('p', 'r')]
    if not path.is_file():
        p_l, r_l, _ = pooled_targets(data, head, *(data.matrix(k, data.labeled) for k in (0, 1)))
        p_u, r_u, _ = pooled_targets(data, head, *(torch.from_numpy(x) for x in data.u_features))
        data.combine(path, dict(**data.target_ids(), l_p=p_l, l_r=r_l, u_p=p_u, u_r=r_u, v_p=p_valid, v_r=r_valid))
    return head, data.checked_targets(path, keys)


def stratified_halves(labels, seed):
    rng = np.random.default_rng(seed)
    first = set()
    for y in (0, 1):
        ids = sorted(i for i, label in labels.items() if label == y)
        first.update(rng.permutation(ids)[:len(ids) // 2].tolist())
    return ({i: labels[i] for i in sorted(first)}, {i: labels[i] for i in labels.keys() - first})


def auxiliary_predictions(data):
    path = data.output / 'prediction_targets.npz'
    keys = ('l_fold', 'l_in', 'l_enhanced', 'u_native', 'u_enhanced', 'v_native', 'v_enhanced', 'v_ta', 'v_tb')
    if not path.is_file():
        start = perf_counter()
        heads = [load_model(p, data.device).classifier.eval() for p in data.encoders]
        # TA saw A and TB saw B, including their original classifier heads.
        fold = np.full(len(data.labeled), np.nan, dtype=np.float32)
        inside, enhanced = fold.copy(), fold.copy()
        valid, u, enhanced_v, enhanced_u = [], [], [], []
        isolation = []
        for k, (seen, other, head) in enumerate(zip((data.a, data.b), (data.b, data.a), heads, strict=True)):
            if seen.keys() & other.keys():
                raise ValueError('Native teacher folds overlap')
            for destination, source in [(inside, seen), (fold, other)]:
                ids = sorted(source)
                destination[[data.pos_l[i] for i in ids]] = head_scores(data, head, data.matrix(k, ids))
            valid.append(head_scores(data, head, data.matrix(k, data.valid)))
            vectors = torch.from_numpy(data.u_features[k])
            u.append(head_scores(data, head, vectors))
            first, second = stratified_halves(other, data.cfg['seed'] + k)
            for j, (labeled, held) in enumerate(((first, second), (second, first))):
                if set(held) & (seen.keys() | labeled.keys()) or set(labeled) | set(held) != set(other):
                    raise ValueError('Enhanced teacher is not label-isolated')
                isolation.append(dict(encoder=('EA', 'EB')[k], head_training=len(labeled), heldout=len(held)))
                aux = fit_head(data, labeled, data.cls[k], f'aux_{k}_{j}')
                ids = sorted(held)
                enhanced[[data.pos_l[i] for i in ids]] = head_scores(data, aux, data.matrix(k, ids))
                enhanced_v.append(head_scores(data, aux, data.matrix(k, data.valid)))
                enhanced_u.append(head_scores(data, aux, vectors))
        data.combine(path, dict(**data.target_ids(), l_fold=fold, l_in=inside, l_enhanced=enhanced,
                                u_native=np.mean(u, axis=0), u_enhanced=np.mean(enhanced_u, axis=0),
                                v_native=np.mean(valid, axis=0), v_enhanced=np.mean(enhanced_v, axis=0),
                                v_ta=valid[0], v_tb=valid[1]))
        write_json(data.output / 'teacher_isolation.json', dict(auxiliary_folds=isolation, seconds=perf_counter()-start))
    result = data.checked_targets(path, keys)
    quality = {f'valid_{key}': metrics(data.y_valid, result[f'v_{key}']) for key in ('native', 'enhanced', 'ta', 'tb')}
    for key in ('in', 'fold', 'enhanced'):
        model = 'enhanced' if key == 'enhanced' else 'native'
        quality[f'labeled_{key}'] = metrics(data.y_labeled, result[f'l_{key}'], quality[f'valid_{model}']['threshold'])
    write_json(data.output / 'teacher_quality.json', quality)
    return result
