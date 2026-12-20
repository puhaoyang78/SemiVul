"""Validation-first teacher complementarity and matched 10% knowledge transfer."""

import argparse
import csv
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors import safe_open

from scripts.crossfit_ssl_data import metrics, pooled_targets
from scripts.run_baseline_benchmarks import DATASETS, OUTPUT, SEEDS, load_model, protocol, save
from scripts.run_cfkd import BEFORE, FOLD_ARCHIVE, FULL, PREVIOUS_KD, get_teacher, stage_config
from scripts.run_crossfit_joint import ROOT as JOINT
from scripts.run_crossfit_rank import REUSE, exclusive, inputs, tokens
from scripts.run_crossfit_risk import shuffled_indices
from scripts.run_crossfit_ssl import BATCH, step_orders, train as distill
from scripts.run_icvul import read_csv, write_json
from scripts.run_pnu_representation import read
from scripts.run_review import OUTPUT as REVIEW
from src.evaluation import CLASSIFICATION_METRICS
from src.model import embed, predict, train
from src.pnu import sample_schedule

ROOT = Path('results/crossfit_mix')
TEACHERS = ('ea', 'eb', 'cf', 'full', 'alt1', 'alt2', 'homo2', 'homo', 'mix', BEFORE, FULL)
ARMS = ('repeat_l', 'cf_u', 'full_u', 'homo_u', 'mix_l', 'mix_u', 'mix_u_shuffled')
STUDENTS = (BEFORE, FULL, *ARMS)
STUDENT_DATASETS = ('reveal', 'devign')


def sources(data, base, before):
    seed = data.cfg['seed']
    baseline = OUTPUT/data.dataset/f'seed{seed}/label10'
    full = Path(read(baseline/'config.json')['archived_teacher'])
    original = read(full.parent/'config.json')
    rows = read_csv(full.parent/'labeled.csv')
    visible = {data.rows[i].source_row: label for i, label in data.labels.items()}
    if (len(rows) != len(visible) or {int(r['source_row']): int(r['label']) for r in rows} != visible
            or full.name != 'teacher_BCE' or not (full/'model.safetensors').is_file()):
        raise ValueError(f'Wrong 10% teacher or visible labels: {full}')
    large = data.dataset == 'diversevul'
    cfg = dict(data.cfg, binary_bce=True, batch_size=32 if large else 16, eval_batch_size=128 if large else 64)
    if large:
        original.update(steps=original['teacher_steps'], warmup_steps=original['teacher_warmup_steps'])
    if (any(original[k] != v for k, v in cfg.items()) or original.get('supcon_weight')
            or original.get('length_buckets')):
        raise ValueError(f'Unexpected supervised training protocol: {full}')
    archive = PREVIOUS_KD/data.dataset/'distill/pooled_teacher' if seed == 42 else base/'teachers/cross_fitted'
    for name in ('head.pt', 'targets.npz'):
        if not (archive/name).is_file():
            raise FileNotFoundError(archive/name)
    data.output = base
    head, targets = get_teacher(data, True)
    with safe_open(before/'model.safetensors', framework='pt') as saved:
        for key, value in head.state_dict().items():
            torch.testing.assert_close(saved.get_tensor('classifier.'+key), value.cpu(), atol=0, rtol=0)
    data.output = ROOT/data.dataset/f'seed{seed}'
    protocol(data.output, dict(dataset=data.dataset, split_seed=seed, labeled=len(visible),
             positives=sum(visible.values()), valid=len(data.valid), cf=str(archive), before=str(before),
             visible_labels=str(full.parent/'labeled.csv'), full=str(full), supervised=cfg,
             selection='fixed final teacher update', extra_training_seeds=[seed+1, seed+2],
             mix=dict(cf=.5, full=.5), homo=dict(full=.5, alt1=.25, alt2=.25),
             homo2=dict(full=.5, alt1=.5), gpu=torch.cuda.get_device_name(data.device)))
    return head, targets, full, cfg, baseline


def branches(data, base, head, targets):
    if data.cfg['seed'] == 42:
        paths = [Path(read(REUSE/data.dataset/'config.json')['cls_archives']['EA']),
                 FOLD_ARCHIVE/data.dataset/'eb_cls.npz']
    else:
        paths = [base/'folds'/f'{fold}_cls.npz' for fold in 'AB']
    vectors = []
    for path in paths:
        with np.load(path) as f:
            ids = f['positions']
            j = np.searchsorted(ids, data.valid)
            np.testing.assert_array_equal(ids[j], data.valid)
            vectors.append(torch.from_numpy(f['vectors'][j]))
    cf, _, p = pooled_targets(data, head, *vectors, need_repr=False)
    np.testing.assert_array_equal(cf, targets['v_p'])
    return dict(ea=p[:, 0], eb=p[:, 1], cf=cf)


def selected(path, y):
    run = read(path/'final.json')
    best = max(run['validation'], key=lambda row: row['pr_auc'])
    ckpt = Path(run['checkpoint'])
    if (run['selected'] != best or not run['reload_exact'] or ckpt.name != f"update_{best['step']}"
            or read(ckpt/'decision.json')['threshold'] != best['threshold']):
        raise ValueError(f'Unexpected selection in {path}')
    p = np.load(ckpt/'validation.npy')
    for key, value in metrics(y, p).items():
        if key in best:
            np.testing.assert_allclose(value, best[key], rtol=0, atol=1e-12)
    return p


def infer(data, path, cfg, ids):
    model = load_model(path, data.device).eval().requires_grad_(False)
    return predict(model, data.tokenizer, data.inputs, ids, cfg['eval_batch_size'], data.device, cfg['bf16'])


def supervised(data, full, cfg, baseline):
    with (baseline/'teacher_predictions.csv').open() as stream:
        rows = list(islice(csv.DictReader(stream), len(data.valid)))
    if [(r['split'], int(r['source_row']), int(r['label'])) for r in rows] != [
            ('valid', data.rows[i].source_row, data.rows[i].label) for i in data.valid]:
        raise ValueError(f'Wrong validation rows in {baseline}')
    # run_motivation.score bucketed valid + test together. Keep test out of
    # teacher selection and evaluate all three full teachers on valid alone.
    archived = np.asarray([float(r['probability']) for r in rows])
    p = infer(data, full, cfg, data.valid)
    np.testing.assert_array_equal(p, infer(data, full, cfg, data.valid))
    write_json(data.output/'replay.json', dict(validation_only_reload_exact=True,
               archived_grouping='valid + test', changed=int(np.count_nonzero(p != archived)),
               max_abs=float(np.abs(p-archived).max()), archived_valid_pr_auc=metrics(data.y_valid, archived)['pr_auc'],
               valid_only_pr_auc=metrics(data.y_valid, p)['pr_auc']))
    return p


def extra_teacher(data, cfg, name):
    directory = data.output/name
    directory.mkdir(exist_ok=True)
    protocol(directory, cfg)
    checkpoint = directory/'teacher'
    if not (checkpoint/'model.safetensors').is_file():
        torch.cuda.reset_peak_memory_stats(data.device)
        start = perf_counter()
        model = train(cfg['model'], data.tokenizer, data.inputs, data.labels, cfg, data.device,
                      f"{data.dataset}/{data.cfg['seed']}/{name}")
        torch.cuda.synchronize(data.device)
        write_json(directory/'usage.json', dict(seconds=perf_counter()-start, steps=cfg['steps'],
                   labeled_draws=cfg['batch_size']*cfg['steps'], labeled_distinct=len(data.labels),
                   peak_mib=torch.cuda.max_memory_allocated(data.device)/2**20))
        save(model, checkpoint)
        del model
    return infer(data, checkpoint, cfg, data.valid)


def ensembles(cf, full, alt1, alt2):
    return dict(homo2=.5*(full+alt1), homo=.5*full+.25*(alt1+alt2), mix=.5*(cf.astype(float)+full))


def teacher_gate():
    delta = {}
    for dataset in DATASETS:
        paired = []
        for seed in SEEDS:
            out = ROOT/dataset/f'seed{seed}'
            results = read(out/'teachers.json')
            if set(results) != set(TEACHERS):
                raise ValueError(f'Incomplete validation in {out}')
            with np.load(out/'validation.npz') as archive:
                y = archive['y']
                values = {key: archive[key] for key in TEACHERS}
                if len(y) != read(out/'config.json')['valid'] or len(np.unique(archive['ids'])) != len(y):
                    raise ValueError(f'Invalid validation sample count in {out}')
            np.testing.assert_array_equal(values['cf'], (values['ea']+values['eb'])/2)
            for key, p in ensembles(*(values[k] for k in ('cf', 'full', 'alt1', 'alt2'))).items():
                np.testing.assert_array_equal(p, values[key])
            for key, p in values.items():
                if metrics(y, p) != results[key]:
                    raise ValueError(f'Validation scores differ for {out}/{key}')
            paired.append(results['mix']['pr_auc']-results['cf']['pr_auc'])
        delta[dataset] = float(np.mean(paired))
    macro = float(np.mean(list(delta.values())))
    wins = sum(v > 0 for v in delta.values())
    return dict(split='valid', seeds=list(SEEDS), mix_minus_cf_pr_auc=delta, macro=macro,
                datasets_improved=wins, passed=wins >= 2 and macro > 0)


def teachers(dataset, seed, device):
    out = ROOT/dataset/f'seed{seed}'
    if (out/'teachers.json').exists():
        return
    print(dataset, seed, 'checking teachers', flush=True)
    data, base, before, _ = inputs(dataset, seed, device)
    if (data.output.parent/'tokens.npz').exists():
        tokens(data)
    else:
        data.tokenize_train([])
    head, targets, full, cfg, baseline = sources(data, base, before)
    scores = branches(data, base, head, targets)
    scores.update({model: selected(base/model, data.y_valid) for model in (BEFORE, FULL)})
    scores['full'] = supervised(data, full, cfg, baseline)
    for i in (1, 2):
        scores[f'alt{i}'] = extra_teacher(data, dict(cfg, seed=seed+i), f'alt{i}')
    scores.update(ensembles(*(scores[key] for key in ('cf', 'full', 'alt1', 'alt2'))))
    results = {key: metrics(data.y_valid, scores[key]) for key in TEACHERS}
    data.combine(out/'validation.npz', dict(ids=data.valid, y=data.y_valid, **scores))
    write_json(out/'teachers.json', results)
    print(dataset, seed, 'validation PR-AUC', {k: round(v['pr_auc'], 6) for k, v in results.items()}, flush=True)


def cross_predictions(data, base, head, ids):
    if data.cfg['seed'] == 42:
        paths = read(FOLD_ARCHIVE/data.dataset/'config.json')['encoders']
        encoders = [paths['EA'], paths['EB']]
    else:
        encoders = [base/'folds'/k for k in 'AB']
    vectors = []
    for path in encoders:
        model = load_model(path, data.device).eval().requires_grad_(False)
        cls = embed(model.roberta, data.tokenizer, data.inputs, ids, data.cfg['eval_batch_size'],
                    data.device, data.cfg['bf16'])
        vectors.append(torch.from_numpy(cls))
        del model
    return pooled_targets(data, head, *vectors, need_repr=False)[0]


def prepare(data, base, head, full, cfg):
    out = data.output
    seed = data.cfg['seed']
    cache = out/'targets.npz'
    if not cache.is_file():
        torch.cuda.reset_peak_memory_stats(data.device)
        start = perf_counter()
        joint = JOINT/data.dataset/f'seed{seed}'
        if seed == 42:
            path = PREVIOUS_KD/data.dataset/'distill/pooled_teacher/targets.npz'
            cross = data.checked_targets(path, ['u_p'])['u_p']
            source = str(path)
        elif (joint/'targets.npz').exists():
            if read(joint/'config.json')['cfkd'] != read(base/'config.json'):
                raise ValueError(f'Wrong cross-fitted teacher in {joint}')
            cross = data.checked_targets(joint/'targets.npz', ['u_cross'])['u_cross']
            source = str(joint/'targets.npz')
        else:
            cross = cross_predictions(data, base, head, data.pool)
            source = str(base/'folds')
        review = REVIEW/f'{data.dataset}_seed{seed}'
        provenance = read(review/'config.json')
        if provenance['checkpoint'] != str(full) or provenance['pool'] != len(data.pool):
            raise ValueError(f'Wrong supervised teacher in {review}')
        if provenance['reused_probabilities']:
            # Historical prior-shift subsets used hidden labels for batch membership.
            # Recompute on the complete pool with the same grouping as both replicas.
            supervised_pool = infer(data, full, cfg, data.pool)
            full_source = str(full)
        else:
            rows = read_csv(review/'teacher_pool.csv')
            np.testing.assert_array_equal([int(r['source_row']) for r in rows],
                                          [data.rows[i].source_row for i in data.pool])
            supervised_pool = np.array([float(r['probability']) for r in rows])
            full_source = str(review/'teacher_pool.csv')
        values = dict(u_cf=cross, u_full=supervised_pool, l_full=infer(data, full, cfg, data.labeled))
        for name in ('alt1', 'alt2'):
            print(data.dataset, seed, 'scoring U with', name, flush=True)
            values['u_'+name] = infer(data, out/name/'teacher', cfg, data.pool)
        write_json(out/'preparation.json', dict(seconds=perf_counter()-start,
                   peak_mib=torch.cuda.max_memory_allocated(data.device)/2**20, pool=len(data.pool),
                   cf=source, full=full_source, shuffle_seed=seed+3, repeat_seed=seed+4))
        data.combine(cache, dict(**data.target_ids(), **values))
    return data.checked_targets(cache, ['u_cf', 'u_full', 'u_alt1', 'u_alt2', 'l_full'])


def objectives(targets, extra, seed):
    cross, full = extra['u_cf'], extra['u_full']
    combined = ensembles(cross, full, extra['u_alt1'], extra['u_alt2'])
    mix = combined['mix'].astype(np.float32)
    return dict(repeat_l=dict(repeat_p=targets['l_p']), cf_u=dict(u_p=cross),
                full_u=dict(u_p=full.astype(np.float32)), homo_u=dict(u_p=combined['homo'].astype(np.float32)),
                mix_l=dict(repeat_p=((targets['l_p']+extra['l_full'])/2).astype(np.float32)),
                mix_u=dict(u_p=mix), mix_u_shuffled=dict(u_p=mix[shuffled_indices(len(mix), seed+3)]))


def student_inputs(dataset, seed, device):
    data, base, before, config = inputs(dataset, seed, device)
    # Read existing token archives. Any new cache is written in the new experiment only.
    if not (data.output.parent/'tokens.npz').exists():
        data.output = ROOT/dataset/f'seed{seed}'
    tokens(data)
    head, targets, full, cfg, _ = sources(data, base, before)
    with np.load(data.output/'validation.npz') as f:
        np.testing.assert_array_equal(f['ids'], data.valid)
        np.testing.assert_array_equal(f['y'], data.y_valid)
        np.testing.assert_array_equal(f['cf'], targets['v_p'])
    return data, base, config, head, targets, full, cfg


def students(dataset, seed, device):
    out = ROOT/dataset/f'seed{seed}'
    if all((out/a/'final.json').is_file() for a in ARMS):
        return
    data, base, config, head, targets, full, cfg = student_inputs(dataset, seed, device)
    extra = prepare(data, base, head, full, cfg)
    additions = objectives(targets, extra, seed)
    orders = step_orders(data, config['steps'])
    repeat = sample_schedule(data.labeled, BATCH, config['steps'], seed+4)
    for arm in ARMS:
        use_l = arm in ('repeat_l', 'mix_l')
        schedule = (orders[0], repeat, orders[2]) if use_l else orders
        run_cfg = stage_config(data, config, 'semi_supervised', True, unlabeled=not use_l)
        run_cfg.update(arm=arm, repeat_labeled=use_l, extra_kl_weight=1., extra_target=arm,
                       shared_head=read(out/'config.json')['cf'])
        torch.cuda.reset_peak_memory_stats(device)
        usage = dict(labeled_distinct=int(np.unique(orders[2]).size),
                     extra_distinct=int(np.unique(schedule[1]).size))
        run = distill(data, arm, run_cfg, schedule, dict(**targets, **additions[arm]), head, out,
                      False, None, usage=usage)
        if (run['usage']['labeled_draws'] or run['usage']['unlabeled_draws'] != (0 if use_l else orders[1].size)
                or run['usage']['label_ignored_draws'] != orders[2].size*(1+int(use_l))):
            raise ValueError(f'Wrong training budget in {out}/{arm}')
        selected(out/arm, data.y_valid)
        with safe_open(Path(run['checkpoint'])/'model.safetensors', framework='pt') as saved:
            for key, value in head.state_dict().items():
                torch.testing.assert_close(saved.get_tensor('classifier.'+key), value.cpu(), atol=0, rtol=0)
        print(dataset, seed, arm, 'selected', run['selected'], flush=True)


def evaluate(dataset, seed, device):
    out = ROOT/dataset/f'seed{seed}'
    if (out/'test.json').is_file():
        return
    data, base, _, head, _, full, cfg = student_inputs(dataset, seed, device)
    ids = data.splits['test']
    y = np.array([data.rows[i].label for i in ids])
    scores = dict(cf=cross_predictions(data, base, head, ids), full=infer(data, full, cfg, ids))
    results = {}
    for arm in STUDENTS:
        source = (base if arm in (BEFORE, FULL) else out)/arm
        selected(source, data.y_valid)
        run = read(source/'final.json')
        p = infer(data, run['checkpoint'], data.cfg, ids)
        scores[arm] = p
        result = metrics(y, p, run['selected']['threshold'])
        if arm in (BEFORE, FULL):
            prior = read(source/'test.json')
            for key in ('threshold', *CLASSIFICATION_METRICS):
                np.testing.assert_allclose(result[key], prior[key], rtol=0, atol=1e-12)
        results[arm] = result
        print(dataset, seed, arm, 'test PR-AUC', result['pr_auc'], flush=True)
    data.combine(out/'test.npz', dict(ids=ids, y=y, **scores))
    write_json(out/'test.json', results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument('--teachers', action='store_true')
    phase.add_argument('--students', action='store_true')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Select a single idle BF16 GPU')
    if args.students:
        gate = teacher_gate()
        if read(ROOT/'gate.json') != gate or not gate['passed']:
            raise ValueError('Complete teacher diagnostics and a positive validation gate are required')
    for dataset in args.datasets or (DATASETS if args.teachers else STUDENT_DATASETS):
        for function in ((teachers,) if args.teachers else (students, evaluate)):
            for seed in SEEDS:
                out = ROOT/dataset/f'seed{seed}'
                out.mkdir(parents=True, exist_ok=True)
                with exclusive(out/'run.lock'):
                    function(dataset, seed, torch.device('cuda:0'))


if __name__ == '__main__':
    main()
