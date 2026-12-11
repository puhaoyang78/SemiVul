import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch.nn.functional import normalize
from transformers import AutoModel

from scripts.analyze_pnu import probabilities
from scripts.run_baseline_benchmarks import load_model
from scripts.run_icvul import CODEBERT, read_csv, write_csv, write_json
from scripts.run_pnu import DATASETS, FOLLOWUP, MODES, ROOT, ROUNDS, SEED, original_data
from src.density import cosine_neighbors
from src.model import batches, embed, tokenize
from src.pnu import bce_risks, sample_schedule


OUTPUT = Path('results/pnu_diagnostics')
TOP_K = (50, 100, 200, 500, 1000)
PRECISION_TARGETS = (.2, .3, .5, .7, .9)
GRADIENT_BATCHES = 64
COVERAGE_QUERIES = 2048


def quantiles(values):
    return dict(zip(('p10', 'median', 'p90'), np.quantile(values, (.1, .5, .9)).tolist(), strict=True))


def ranking_diagnostics(truth, scores, budgets=TOP_K):
    order = np.argsort(-scores, kind='stable')
    ranks, adjusted = {}, {}
    for budget in budgets:
        k = min(budget, len(scores))
        boundary = scores[order[k - 1]]
        above, tied = scores > boundary, scores == boundary
        slots, correct = k - int(above.sum()), int(truth[above].sum())
        positives, count = int(truth[tied].sum()), int(tied.sum())
        ranks[str(budget)] = float(truth[order[:k]].mean())
        adjusted[str(budget)] = {'expected_precision': (correct + slots * positives / count) / k,
                                 'min_precision': (correct + max(0, slots - (count - positives))) / k,
                                 'max_precision': (correct + min(slots, positives)) / k,
                                 'boundary_tie_count': count, 'slots_in_tie': slots}
    _, counts = np.unique(scores, return_counts=True)
    return {'rank_precision': ranks, 'rank_precision_ties': adjusted,
            'distinct_scores': len(counts), 'largest_tie_count': int(counts.max())}


def score_diagnostics(truth, scores):
    precision, recall, thresholds = precision_recall_curve(truth, scores)
    binned = np.minimum((scores * 10).astype(int), 9)
    bins = []
    for j in range(10):
        keep = binned == j
        if keep.any():
            bins.append({'bin': j, 'count': int(keep.sum()), 'score': float(scores[keep].mean()),
                         'positive_fraction': float(truth[keep].mean())})
    coverage = {}
    for target in PRECISION_TARGETS:
        choices = np.flatnonzero(precision[:-1] >= target)
        coverage[str(target)] = None
        if choices.size:
            j = choices[0]  # Descending recall, considering only achievable tied-score thresholds.
            coverage[str(target)] = {'recall': float(recall[j]), 'precision': float(precision[j]),
                                     'threshold': float(thresholds[j])}
    return {'positive_rate': float(truth.mean()), 'mean_score': float(scores.mean()),
            'brier': float(np.mean((scores - truth) ** 2)),
            'ece10': sum(b['count'] * abs(b['score'] - b['positive_fraction']) for b in bins) / len(truth),
            'bins': bins, 'class_scores': {str(y): {**quantiles(scores[truth == y]),
                'brier': float(np.mean((scores[truth == y] - y) ** 2)),
                'histogram': np.bincount(binned[truth == y], minlength=10).tolist()} for y in (0, 1)},
            'ap_positive': float(average_precision_score(truth, scores)),
            'ap_negative': float(average_precision_score(~truth, 1 - scores)),
            **ranking_diagnostics(truth, scores),
            'coverage_at_precision': coverage,
            'fixed_positive_count': int((scores >= .7).sum())}


def schedules(positive, negative, pool, steps, each):
    return (sample_schedule(positive, each, steps, SEED),
            sample_schedule(negative, each, steps, SEED + 1),
            sample_schedule(pool, 16, steps, SEED + 2))


@torch.inference_mode()
def teacher_forward(checkpoint, tokenizer, inputs, ids, feature_ids, config, device):
    model = load_model(checkpoint, device).eval()
    scores = np.full(len(inputs), np.nan)
    features = {}
    projection_inputs = None

    def capture(_module, args):
        nonlocal projection_inputs
        projection_inputs = args[0]

    hook = model.classifier.out_proj.register_forward_pre_hook(capture)
    try:
        for indices, batch in batches(tokenizer, inputs, ids, config['eval_batch_size'], device):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config['bf16']):
                logits = model(**batch).logits.float()
            scores[indices] = (logits[:, 1] - logits[:, 0]).cpu().numpy()
            at = [j for j, i in enumerate(indices) if i in feature_ids]
            if at:
                features.update(zip((indices[j] for j in at), projection_inputs[at].float().cpu().numpy(), strict=True))
    finally:
        hook.remove()
    return scores, features


def risk_diagnostics(logits, positive, negative, pool, truth, schedule, prior, out, name):
    def terms(p, n, u):
        risk = bce_risks(p, n, u, prior)
        pos_loss = torch.nn.functional.softplus(-p).mean()
        neg_loss = torch.nn.functional.softplus(n).mean()
        return (risk['pn'], prior * pos_loss + risk['pu_correction'], risk['nnpu'],
                (1 - prior) * neg_loss + risk['nu_correction'], risk['nnnu'],
                risk['pu_correction'], risk['nu_correction'])

    z = torch.from_numpy(logits)
    names = ('pn', 'pu_raw', 'nnpu', 'nu_raw', 'nnnu', 'pu_correction', 'nu_correction')
    full = dict(zip(names, map(float, terms(z[positive], z[negative], z[pool])), strict=True))
    p, n, u = schedule
    values = torch.stack(torch.vmap(terms)(z[p], z[n], z[u]), dim=1).numpy()
    true_loss = np.full_like(logits, np.nan)
    observed = np.concatenate((positive, negative, pool))
    true_loss[observed] = np.logaddexp(0, np.where(truth[observed], -logits[observed], logits[observed]))
    actual = float(true_loss[pool].mean())
    local = true_loss[u].mean(axis=1)
    write_csv(out / f'{name}_risk_replay.csv', ('step', 'u_batch_reference_bce', *names),
              ((i, y, *vals) for i, (y, vals) in enumerate(zip(local, values, strict=True), 1)))
    results = {}
    for j, key in enumerate(names[:-2]):
        v = values[:, j]
        results[key] = {'full_risk': full[key], 'full_bias': full[key] - actual,
                        'replay_mean': float(v.mean()), 'replay_bias': float(v.mean() - actual),
                        'replay_sd': float(v.std(ddof=1)),
                        'replay_rmse': float(np.sqrt(np.mean((v - actual) ** 2))),
                        'matched_batch_error_sd': float((v - local).std(ddof=1))}
    u_prior = float(truth[pool].mean())
    pu_shift = prior * (logits[pool[truth[pool]]].mean() - logits[positive].mean())
    nu_shift = (1 - prior) * (logits[negative].mean() - logits[pool[~truth[pool]]].mean())
    pu_prior = -(prior - u_prior) * logits[pool[truth[pool]]].mean()
    nu_prior = (u_prior - prior) * logits[pool[~truth[pool]]].mean()
    if not np.allclose([pu_shift + pu_prior, nu_shift + nu_prior],
                       [results['pu_raw']['full_bias'], results['nu_raw']['full_bias']]):
        raise ValueError('Risk bias decomposition disagrees with the reference BCE')
    return {'reference_bce': actual, 'reference_batch_sd': float(local.std(ddof=1)), 'risk': results,
            'full_correction': {key: full[key] for key in names[-2:]},
            'replay_clip': {'pu': float((values[:, -2] < 0).mean()), 'nu': float((values[:, -1] < 0).mean())},
            'raw_bias_components': {'pu': {'class_conditional': float(pu_shift), 'prior': float(pu_prior)},
                                    'nu': {'class_conditional': float(nu_shift), 'prior': float(nu_prior)}},
            'class_bce': {'visible_positive': float(true_loss[positive].mean()),
                          'visible_negative': float(true_loss[negative].mean()),
                          'pool_positive': float(true_loss[pool[truth[pool]]].mean()),
                          'pool_negative': float(true_loss[pool[~truth[pool]]].mean())}}


def gradient_diagnostics(mode, forward_logits, features, schedule, prior, truth):
    def objective(p, n, u):
        risk = bce_risks(p, n, u, prior)
        return risk['pn'] if mode == 'pn' else .5 * (risk['pn'] + risk[mode])

    gradients = torch.vmap(torch.func.grad(objective, argnums=(0, 1, 2)))(
        *(torch.from_numpy(forward_logits[ids]) for ids in schedule))
    groups = {}
    vectors = []
    for name, ids, gradient in zip(('visible_positive', 'visible_negative', 'unlabeled'), schedule, gradients, strict=True):
        g = gradient.numpy()
        h = np.stack([features[i] for i in ids.ravel()]).reshape(*ids.shape, -1)
        # The two output logits contribute opposite weight and bias vectors.
        direction = np.concatenate((np.einsum('bi,bid->bd', g, h), g.sum(axis=1)[:, None]), axis=1)
        vectors.append(direction)
        groups[name] = {'logit_l1_per_batch': float(np.abs(g).sum(axis=1).mean()),
                        'output_head_l2_per_batch': float(np.sqrt(2) * np.linalg.norm(direction, axis=1).mean())}
        if name == 'unlabeled':
            for target in (False, True):
                mask = truth[ids] == target
                sign = -1 if target else 1
                groups[str(int(target)) + '_in_unlabeled'] = {'draws': int(mask.sum()),
                    'logit_l1_per_batch': float((np.abs(g) * mask).sum(axis=1).mean()),
                    'reference_aligned_share': float(np.abs(g[mask & (g * sign > 0)]).sum() / np.abs(g[mask]).sum())
                        if np.any(g[mask]) else None}
    return {'groups': groups, 'batches': len(schedule[0]),
            'joint_output_head_l2_per_batch': float(np.sqrt(2) * np.linalg.norm(sum(vectors), axis=1).mean())}


def transition_diagnostics(source, truth, panel, pre, after, chosen, seen, selected_seen):
    wrong, next_wrong = (pre >= .5) != truth, (after >= .5) != truth
    new, fixed = ~wrong & next_wrong, wrong & ~next_wrong
    persistent, selected_wrong = wrong & next_wrong, chosen & wrong
    delta = np.where(truth, pre - after, after - pre)
    masks = {'new': new, 'first_observed_error': new & ~seen, 'relapse': new & seen,
             'persistent': persistent, 'corrected': fixed,
             'newly_selected_error': selected_wrong & ~selected_seen,
             'repeat_selected_error': selected_wrong & selected_seen}
    result = {k: int(v.sum()) for k, v in masks.items()}
    result.update(errors_before=int(wrong.sum()), errors_after=int(next_wrong.sum()),
                  selected_errors=int(selected_wrong.sum()), corrected_selected_errors=int((selected_wrong & fixed).sum()),
                  persistent_wrong_confidence_change=float(delta[persistent].mean()) if persistent.any() else None,
                  selected_wrong_confidence_change=float(delta[selected_wrong].mean()) if selected_wrong.any() else None,
                  selected_class={str(y): {'count': int((chosen & ((pre >= .5) == y)).sum()),
                                          'wrong': int((selected_wrong & ((pre >= .5) == y)).sum())} for y in (0, 1)})
    trace = [(source[i], int(y), a, b, int(c), int(w), int(n), float(d))
             for i, y, a, b, c, w, n, d in zip(panel, truth, pre, after, chosen, wrong, next_wrong, delta, strict=True)]
    seen |= next_wrong
    selected_seen |= selected_wrong
    return result, trace


def ssl_diagnostics(archive, out, source, truth, arms=('pn_ssl', 'pnu_ssl')):
    positions = {i: j for j, i in enumerate(source)}
    results = {}
    for arm in arms:
        files = [read_csv(archive / f'{arm}_round{j:02d}.csv') for j in range(1, ROUNDS + 1)]
        panel = [positions[int(r['source_row'])] for r in files[0]]
        if any([positions[int(r['source_row'])] for r in data] != panel for data in files):
            raise ValueError('SSL panel order varies across rounds')
        before = [np.array([float(r['probability']) for r in data]) for data in files]
        last = {positions[int(r['source_row'])]: float(r['probability'])
                for r in read_csv(archive / f'{arm}_post_final.csv')}
        after = [*before[1:], np.asarray([last[i] for i in panel])]
        y = truth[panel]
        seen = (before[0] >= .5) != y
        selected_seen = np.zeros(len(panel), dtype=bool)
        results[arm], trace = [], []
        for j, (p, q, data) in enumerate(zip(before, after, files, strict=True), 1):
            chosen = np.array([int(r['times_selected']) > 0 for r in data])
            row, records = transition_diagnostics(source, y, panel, p, q, chosen, seen, selected_seen)
            results[arm].append(row)
            trace.extend((j, *r) for r in records)
        write_csv(out / f'{arm}_panel_trace.csv',
                  ('round', 'source_row', 'reference_label', 'score_before', 'score_after', 'selected',
                   'error_before', 'error_after', 'wrong_side_probability_change'), trace)
    return results


def frequency_shift(all_items, subset_items):
    total, sampled = sum(all_items.values()), sum(subset_items.values())
    if not total or not sampled:
        return {'population': dict(all_items), 'labeled': dict(subset_items), 'tv': None, 'covered_mass': None}
    return {'population': dict(all_items), 'labeled': dict(subset_items),
            'tv': .5 * sum(abs(count / total - subset_items[key] / sampled) for key, count in all_items.items()),
            'covered_mass': sum(all_items[key] for key in subset_items) / total}


def representation(dataset, rows, train, labels, tokenizer, inputs, device, out, bf16):
    truth = np.array([row.label for row in rows], dtype=bool)
    report = {str(ratio): {} for ratio in labels}
    encoder = AutoModel.from_pretrained(CODEBERT, local_files_only=True).to(device)
    vectors = normalize(torch.from_numpy(embed(encoder, tokenizer, inputs, train, 128, device, bf16)).to(device), dim=1)
    del encoder
    index = {i: j for j, i in enumerate(train)}
    rng = np.random.default_rng(SEED)
    for y in (False, True):
        population = np.asarray([i for i in train if truth[i] == y])
        available = [i for i in population if i not in labels[10]]
        queries = np.sort(rng.choice(available, min(COVERAGE_QUERIES, len(available)), replace=False))
        bank = np.setdiff1d(population, queries)
        random_order = rng.permutation(bank)
        query_ids = [index[i] for i in queries]
        full_sim = cosine_neighbors(vectors, query_ids, [index[i] for i in bank], k=1)[1][:, 0]
        projects = Counter(rows[i].project for i in population)
        # Multi-CWE functions contribute unit total mass across their observed tags.
        def cwe_counts(ids):
            counts = Counter()
            for i in ids:
                for t in rows[i].cwes:
                    counts[t] += 1 / len(rows[i].cwes)
            return counts

        for ratio, annotation in labels.items():
            ids = [i for i, label in annotation.items() if label == y]
            sim = cosine_neighbors(vectors, query_ids, [index[i] for i in ids], k=1)[1][:, 0]
            random_sim = cosine_neighbors(vectors, query_ids, [index[i] for i in random_order[:len(ids)]], k=1)[1][:, 0]
            key = str(int(y))
            report[str(ratio)][key] = {
                'population': len(population), 'labeled': len(ids), 'queries': len(queries),
                'project': frequency_shift(projects, Counter(rows[i].project for i in ids)),
                'cwe': {**frequency_shift(cwe_counts(population), cwe_counts(ids)),
                        'known_population': sum(bool(rows[i].cwes) for i in population),
                        'known_labeled': sum(bool(rows[i].cwes) for i in ids)},
                'tokens': {'population': quantiles([len(inputs[i]) for i in population]),
                           'labeled': quantiles([len(inputs[i]) for i in ids])},
                'cosine': {'labeled': quantiles(sim), 'random_matched': quantiles(random_sim), 'full': quantiles(full_sim)}}
            write_csv(out / f'label{ratio}_class{key}_coverage.csv',
                      ('source_row', 'label', 'labeled_cosine', 'random_matched_cosine', 'full_cosine'),
                      ((rows[i].source_row, key, a, b, c) for i, a, b, c in
                       zip(queries, sim, random_sim, full_sim, strict=True)))
    write_json(out / 'representativeness.json', report)
    print(dataset, 'class-conditional feature coverage complete', flush=True)


def diagnose(dataset, device):
    out = OUTPUT / dataset
    if (out / 'representativeness.json').is_file() and all(
            (out / f'label{ratio}' / 'diagnostics.json').is_file() for ratio in (5, 10)):
        print(dataset, 'using completed PNU diagnostics', flush=True)
        return
    rows, splits, labels = original_data(dataset)
    source = [row.source_row for row in rows]
    truth = np.asarray([row.label for row in rows], dtype=bool)
    base = ROOT / dataset / f'seed{SEED}'
    out.mkdir(parents=True, exist_ok=True)
    print(dataset, 'tokenize for read-only checkpoint replay', flush=True)
    tokenizer, inputs = tokenize(rows, CODEBERT, 512)
    for ratio, annotation in labels.items():
        archive = base / f'label{ratio}'
        target = out / f'label{ratio}'
        target.mkdir(exist_ok=True)
        if (target / 'diagnostics.json').is_file():
            continue
        if {source[i]: label for i, label in annotation.items()} != {
                int(r['source_row']): int(r['label']) for r in read_csv(archive / 'labeled.csv')}:
            raise ValueError('Visible label identities differ from the original PNU run')
        config = json.loads((archive / 'config.json').read_text())
        original = json.loads((archive / 'analysis.json').read_text())
        positive = sorted(i for i in annotation if truth[i])
        negative = sorted(i for i in annotation if not truth[i])
        pool = np.asarray(sorted(set(splits['train']) - annotation.keys()))
        score_pool = sorted(pool, key=source.__getitem__)
        pool_sources = {source[i] for i in pool}
        prior, steps = config['prior'], config['steps']
        replay = schedules(positive, negative, pool, steps, 8)
        sample = np.linspace(0, steps - 1, GRADIENT_BATCHES, dtype=int)
        teachers = {}
        for mode in MODES:
            name = f'teacher_{mode}'
            scores = probabilities(archive / f'{name}_pool.csv', pool_sources)
            if np.any((scores <= 0) | (scores >= 1)):
                raise ValueError(f'Archive {name} needs unrounded logits for saturated probabilities')
            schedule = tuple(ids[sample] for ids in schedules(positive, negative, pool, steps, 16 if mode == 'pn' else 8))
            feature_ids = set(np.concatenate([ids.ravel() for ids in schedule]))
            ids = sorted(annotation.keys() | feature_ids)
            replayed, features = teacher_forward(archive / name, tokenizer, inputs, ids, feature_ids, config, device)
            logits = replayed.copy()
            logits[score_pool] = np.log(scores) - np.log1p(-scores)
            risks = risk_diagnostics(logits, positive, negative, pool, truth, replay, prior, target, name)
            risks['online'] = json.loads((archive / f'{name}_usage.json').read_text())
            test = original['teachers'][mode]['test']
            tn, fp, fn, tp = np.asarray(test['confusion_matrix']).ravel()
            teachers[mode] = {'scores': score_diagnostics(truth[score_pool], scores), 'risk': risks,
                              'gradient': gradient_diagnostics(mode, replayed, features, schedule, prior, truth),
                              'test': {**test, 'specificity': float(tn / (tn + fp)),
                                       'false_negatives': int(fn), 'true_positives': int(tp)}}
            print(dataset, ratio, mode, 'terminal teacher risk, gradients and scores', flush=True)
        followup = {arm: original['followup'][arm]['test'] for arm in FOLLOWUP}
        write_json(target / 'diagnostics.json', {'prior': prior, 'selected_pnu': original['selected_pnu'],
                   'teachers': teachers, 'followup': followup,
                   'ssl': ssl_diagnostics(archive, target, source, truth)})
    if not (out / 'representativeness.json').is_file():
        representation(dataset, rows, splits['train'], labels, tokenizer, inputs, device, out, config['bf16'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Diagnose saved PNU runs without training')
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    diagnose(args.dataset, torch.device(args.device))
