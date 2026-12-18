"""Fit fold-excluded risk corrections and distill them into the saved A8 student."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import expit

from scripts.crossfit_ssl_data import CrossFitData, head_scores
from scripts.run_baseline_benchmarks import load_model, protocol
from scripts.run_crossfit_risk import shuffled_indices
from scripts.run_crossfit_ssl import BATCH, CORRECTION_ARMS, DATASETS, ROOT as SOURCE, step_orders, train
from scripts.run_icvul import write_json
from scripts.run_pnu_representation import read
from src.crossfit_calibration import calibrated_probability, fit_offsets, group_ids, group_risk
from src.model import length_groups, predict

ROOT = Path('results/crossfit_calibration')
TEACHERS = ('TA', 'TB')
GROUPS = 5


def original_scores(model, data, ids, *, logit_margin=False):
    return predict(model, data.tokenizer, data.inputs, ids, data.cfg['eval_batch_size'], data.device, data.cfg['bf16'],
                   logit_margin=logit_margin)


def verified_inputs(data, origin, initial, out):
    path = out / 'inputs.npz'
    native = data.checked_targets(origin / 'risk/prediction_targets.npz', ('l_fold', 'u_native', 'v_ta', 'v_tb'))
    keys = ('u_ta', 'u_tb', 'u_logit', 'l_logit')
    if not path.is_file():
        begin = perf_counter()
        separate = []
        for index, (checkpoint, heldout) in enumerate(zip(data.encoders, (data.b, data.a), strict=True)):
            head = load_model(checkpoint, data.device).classifier.eval()
            ids = sorted(heldout)
            q = head_scores(data, head, data.matrix(index, ids))
            np.testing.assert_array_equal(q, native['l_fold'][[data.pos_l[i] for i in ids]])
            separate.append(head_scores(data, head, torch.from_numpy(data.u_features[index])))
            del head
        np.testing.assert_array_equal(np.mean(separate, axis=0), native['u_native'])
        model = load_model(initial, data.device)
        print(data.dataset, 'scoring A8 on', len(data.pool), 'training U functions', flush=True)
        u = original_scores(model, data, data.pool, logit_margin=True)
        l = original_scores(model, data, data.labeled, logit_margin=True)
        data.combine(path, dict(**data.target_ids(), u_ta=separate[0], u_tb=separate[1], u_logit=u, l_logit=l))
        write_json(out / 'preparation.json', dict(seconds=perf_counter()-begin, a8_checkpoint=str(initial),
                   target_cache=str(origin / 'risk/prediction_targets.npz'), oof_exact=True, native_pool_mean_exact=True))
    with np.load(path) as cache:
        for key, ids in data.target_ids().items():
            np.testing.assert_array_equal(cache[key], ids)
        result = {key: cache[key] for key in keys}
    if (any(result[key].shape != (len(data.pool) if key.startswith('u_') else len(data.labeled),)
            or not np.isfinite(result[key]).all() for key in keys)
            or read(out / 'preparation.json')['a8_checkpoint'] != str(initial)):
        raise ValueError(f'Invalid or stale A8 calibration cache in {out}')
    np.testing.assert_array_equal((result['u_ta'] + result['u_tb']) / 2, native['u_native'])
    return native['l_fold'], result


def fit_rules(out, data, q_l, cached):
    z_u, z_l = cached['u_logit'], cached['l_logit']
    scores = dict(TA=cached['u_ta'], TB=cached['u_tb'])
    scores['mean'] = (scores['TA'] + scores['TB']) / 2
    indices = {k: np.asarray([data.pos_l[i] for i in sorted(heldout)])
               for k, heldout in zip(TEACHERS, (data.b, data.a), strict=True)}
    risks = {k: group_risk(scores[k], q_l[idx], data.y_labeled[idx], GROUPS) for k, idx in indices.items()}
    risks['mean'] = group_risk(scores['mean'], q_l, data.y_labeled, 1)
    shuffled = dict(scores, TB=scores['TB'][shuffled_indices(len(z_u), data.cfg['seed'] + 3)])
    sources = {'C1': ('mean',), 'C2_TA': ('TA',), 'C2_TB': ('TB',), 'C3': TEACHERS, 'C4': TEACHERS}
    rules, targets = {}, {}
    no_u_risks, no_u_fits, no_u_offsets = {}, {}, []
    for k, idx in indices.items():
        q, y = q_l[idx], data.y_labeled[idx]
        risk = group_risk(q, q, y, GROUPS)
        fit, diag = fit_offsets(z_l[idx], [group_ids(q, risk['boundaries'])], [risk])
        no_u_risks[k], no_u_fits[k] = risk, diag
        no_u_offsets.append(fit[0])
    rules['C5'] = dict(boundaries={k: r['boundaries'] for k, r in no_u_risks.items()}, offsets=no_u_offsets,
                       risks=no_u_risks, fit=no_u_fits)
    for arm, names in sources.items():
        values = shuffled if arm == 'C4' else scores
        boundaries = {k: risks[k]['boundaries'] for k in names}
        groups = [group_ids(values[k], bins) for k, bins in boundaries.items()]
        offsets, fit = fit_offsets(z_u, groups, [risks[k] for k in names])
        rules[arm] = dict(boundaries=boundaries, offsets=offsets, risks={k: risks[k] for k in names}, fit=fit)
    for arm, rule in rules.items():
        values = shuffled if arm == 'C4' else scores
        targets[arm] = calibrated_probability(z_u, values, rule['boundaries'], rule['offsets']).astype(np.float32)
    targets['C6'] = expit(z_u).astype(np.float32)
    write_json(out / 'rules.json', rules)
    return targets


def run(dataset, arms, device, prepare):
    out = ROOT / dataset
    out.mkdir(parents=True, exist_ok=True)
    if not prepare and all((out / arm / 'final.json').is_file() for arm in arms):
        return
    origin = SOURCE / dataset
    a8 = origin / 'distill/A8'
    saved = read(a8 / 'final.json')
    initial = Path(saved['checkpoint'])
    data = CrossFitData(dataset, out, device)
    cfg = read(a8 / 'config.json')
    if (not saved['reload_exact'] or saved['selected']['step'] != int(initial.name.removeprefix('update_'))
            or cfg['steps'] != (len(data.pool) + BATCH - 1) // BATCH
            or any(cfg[key] != value for key, value in data.cfg.items() if key != 'steps' and key != 'warmup_steps')):
        raise ValueError(f'A8 budget, selection or split differs for {dataset}')
    cfg.update(model=str(initial), labeled_distillation_batch=BATCH, unlabeled_distillation_batch=BATCH,
               length_bucket_window=BATCH * 32, labeled_kl_weight=1., labeled_mse_weight=1., unlabeled_kl_weight=1.,
               group_risk_weight=1., risk_groups=GROUPS, shuffled_seed=cfg['seed'] + 3,
               group_optimizer='L-BFGS-B', group_max_iterations=200, group_ftol=1e-13, group_gtol=1e-8,
               teacher_cache=str(origin / 'risk/prediction_targets.npz'),
               pooled_cache=str(origin / 'distill/pooled_teacher/targets.npz'))
    protocol(out, cfg)
    q_l, cached = verified_inputs(data, origin, initial, out)
    targets_path = out / 'calibration_targets.npz'
    if not targets_path.is_file():
        rule_targets = fit_rules(out, data, q_l, cached)
        data.combine(targets_path, dict(**data.target_ids(), **{'u_' + k: p for k, p in rule_targets.items()}))
    rule_targets = data.checked_targets(targets_path, ['u_' + arm for arm in arms])
    if prepare:
        return
    distill = data.checked_targets(Path(cfg['pooled_cache']), ('l_p', 'l_r'))
    labeled, unlabeled, labeled_only = step_orders(data, cfg['steps'])
    order = []
    for seed, batches in enumerate((unlabeled, labeled_only), cfg['seed'] + 4):
        groups = length_groups(batches.ravel(), lambda i: len(data.inputs[i]), BATCH)
        order.append(np.asarray(groups)[np.random.default_rng(seed).permutation(len(groups))])
    orders = labeled, *order
    for arm in arms:
        train(data, arm, dict(cfg, correction=arm), orders,
              dict(**distill, corrected_u=rule_targets['u_' + arm]), None, out, False, None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', metavar='dataset')
    parser.add_argument('--arms', nargs='+', choices=CORRECTION_ARMS, default=CORRECTION_ARMS)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    if not set(args.datasets) <= set(DATASETS):
        parser.error(f"datasets must come from {', '.join(DATASETS)}")
    for dataset in args.datasets:
        run(dataset, args.arms, torch.device(args.device), args.prepare)
