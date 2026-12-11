import argparse
from collections import Counter, defaultdict
from statistics import mean

import numpy as np
import torch
from torch.nn.functional import normalize

from scripts.analyze_prior_weak import save
from scripts.audit_events import TOKENS
from scripts.run_density import case_data, dataset_rows
from scripts.run_factorial import SEEDS
from scripts.run_icvul import write_json
from scripts.run_review import DATASETS
from src.density import (cosine_neighbors, diversity_sample, inverse_density_weights, jaccard_batches,
                         jaccard_neighbors, noise_groups, trigram_matrix)


BUDGET = 1000
CONFIDENCE = .70
LEXICAL_REFS = 4096
QUERIES_PER_CLASS = 2048
CANDIDATES = 8192
FLIPS = 100


def avg(values):
    return float(np.mean(values)) if len(values) else None


def strata(project, prediction, confidence):
    bins = np.searchsorted([.70, .80, .90, .95, .97, .99, .999], confidence, side='right')
    return list(zip(project, prediction, bins, strict=True))


def expected_error(keys, candidate, errors):
    totals, mistakes = Counter(keys[i] for i in candidate), Counter(keys[i] for i in candidate if errors[i])
    return np.array([mistakes[key] / totals[key] if totals[key] else 0. for key in keys])


def matched_difference(ids, bins, keys, errors):
    low, high = defaultdict(list), defaultdict(list)
    for i, b in zip(ids, bins, strict=True):
        if b == 0:
            low[keys[i]].append(int(errors[i]))
        elif b == 4:
            high[keys[i]].append(int(errors[i]))
    paired = [(min(len(low[k]), len(high[k])), mean(high[k]) - mean(low[k])) for k in low.keys() & high.keys()]
    n = sum(n for n, _ in paired)
    return {'matched_strata': len(paired), 'matched_per_extreme': n,
            'high_minus_low_error': sum(n * delta for n, delta in paired) / n if n else None}


def diagnostics(metric, queries, neighbors, similarities, y, pred, conf, marked, keys, expected):
    detail, matched = [], []
    errors = pred != y
    for k in (10, 20):
        near, sim = neighbors[:, :k], similarities[:, :k]
        density = sim.mean(1)
        confident_neighbors = (conf[near] >= CONFIDENCE) & ~marked[near]
        for label in (0, 1):
            group = np.flatnonzero(pred[queries] == label)
            if not len(group):
                continue
            rank = group[np.lexsort((queries[group], density[group]))]
            bands = np.array_split(rank, 5)
            for b, indexes in enumerate(bands):
                q, v = queries[indexes], near[indexes]
                confident = conf[q] >= CONFIDENCE
                err = confident & errors[q]
                usable = confident_neighbors[indexes][err]
                neighbors_of_errors = v[err][usable]
                detail.append({'metric': metric, 'k': k, 'prediction': label, 'quintile': b + 1,
                               'queries': len(q), 'mean_density': avg(density[indexes]),
                               'label_agreement': avg((y[q, None] == y[v]).ravel()),
                               'marked_neighbor_fraction': avg(marked[v].ravel()),
                               'mean_confidence': avg(conf[q]), 'confident': int(confident.sum()),
                               'pseudo_accuracy': avg(~errors[q[confident]]), 'errors': int(err.sum()),
                               'error_neighbor_edges': len(neighbors_of_errors),
                               'neighbor_error_rate': avg(errors[neighbors_of_errors]),
                               'matched_expected_neighbor_error': avg(expected[neighbors_of_errors])})
            members = np.concatenate(bands)
            bins = np.repeat(np.arange(5), [len(x) for x in bands])
            mask = conf[queries[members]] >= CONFIDENCE
            matched.append({'metric': metric, 'k': k, 'prediction': label,
                            **matched_difference(queries[members][mask], bins[mask], keys, errors)})
    return detail, matched


def selected_quality(values, y, pred, conf):
    return {str(label): {'count': len(ids), 'accuracy': avg(y[ids] == label),
                         'confidence': avg(conf[ids])}
            for label in (0, 1) for ids in [np.asarray([i for i in values if pred[i] == label], dtype=int)]}


def related(vectors, ids, matrix, lexical_index, threshold):
    x = vectors[list(ids)]
    similarity = (x @ x.T).fill_diagonal_(-torch.inf)
    n = [lexical_index[i] for i in ids]
    lex_nearest = np.concatenate([scores.max(1) for scores in jaccard_batches(matrix, n, n)])
    semantic = similarity.max(1).values.cpu().numpy()
    return {'cosine_median_max': float(np.median(semantic)), 'cosine_related_fraction': avg(semantic >= threshold),
            'jaccard_median_max': float(np.median(lex_nearest)), 'jaccard_related_fraction': avg(lex_nearest >= .50)}


def analyze_case(dataset, seed, rows, splits, device):
    out, cfg, initial, archived = case_data(dataset, seed, rows, splits)
    with np.load(out / 'embeddings.npz') as data:
        pos = {r.source_row: i for i, r in enumerate(rows)}
        source = data['source_row']
        row_id = [pos[i] for i in source]
        lengths = data['length'].astype(float)
        vectors = normalize(torch.as_tensor(data['vectors'], dtype=torch.float32, device=device))
    clean = {p: i for i, p in enumerate(row_id)}
    train = sorted(clean[i] for i in splits['train'] if i in clean)
    pool = sorted(clean[i] for i in archived if i in clean)
    rng = np.random.default_rng(seed)
    p = np.array([archived.get(i, .5) for i in row_id])
    conf, pred = np.maximum(p, 1 - p), (p >= .5).astype(int)
    confident = [int(i) for i in rng.permutation(pool) if conf[i] >= CONFIDENCE]
    if len(confident) < BUDGET:
        raise ValueError(f'Only {len(confident)} confident candidates for {out}')
    standard = dict(zip(confident[:BUDGET], pred[confident[:BUDGET]].tolist(), strict=True))
    candidates = confident[:CANDIDATES]
    queries = np.concatenate([rng.permutation([i for i in pool if pred[i] == y])[:QUERIES_PER_CLASS] for y in (0, 1)]).astype(int)
    lexical_refs = sorted(rng.choice(train, min(LEXICAL_REFS, len(train)), replace=False))
    # Use a shared blinded random-pair reference to define the high-cosine cutoff.
    left, right = rng.choice(train, (2, 20_000))
    distinct = left != right
    cutoff = float(np.quantile((vectors[left[distinct]] * vectors[right[distinct]]).sum(1).cpu().numpy(), .99))
    to_search = sorted(set(queries).union(candidates))
    index = {i: j for j, i in enumerate(to_search)}
    near, cos = cosine_neighbors(vectors, to_search, train)
    members = [index[i] for i in queries]
    density = np.zeros(len(row_id))
    density[to_search] = cos.mean(1)
    weighted, degree = inverse_density_weights(vectors, standard, cutoff)
    diverse = diversity_sample(vectors, candidates, pred, Counter(standard.values()), density)
    # Hidden labels are accessed after all formal selections have been fixed.
    labels = np.array([rows[i].label for i in row_id])
    projects = np.array([rows[i].project for i in row_id])
    marked = np.array([i in initial for i in row_id])
    keys = strata(projects, pred, conf)
    expected = expected_error(keys, confident, labels != pred)
    print(dataset, seed, 'cosine available', len(train), 'queries', len(queries), 'cosine cutoff', cutoff,
          'standard counts', dict(Counter(standard.values())), flush=True)
    neg = [i for i in candidates if labels[i] == pred[i] == 0]
    clustered, dispersed, error_pairs = noise_groups(vectors, neg, projects, conf, lengths, density, FLIPS)
    base = sorted(clustered | dispersed) + [i for i in neg if i not in clustered | dispersed][:BUDGET - 2 * FLIPS]
    if len(base) != BUDGET:
        raise ValueError(f'Not enough reference-negative controls in {out}')
    lexical_ids = sorted(set(lexical_refs).union(queries, standard, diverse, clustered, dispersed))
    lexical_index = {i: j for j, i in enumerate(lexical_ids)}
    matrix = trigram_matrix(lexical_ids, lambda i: rows[row_id[i]].code, TOKENS)
    lex_near, lex_sim = jaccard_neighbors(matrix, [lexical_index[i] for i in queries],
                                         [lexical_index[i] for i in lexical_refs])
    detail, matched = [], []
    for name, ranking, score in (('cosine', near[members], cos[members]),
                                 ('jaccard', np.asarray(lexical_ids)[lex_near], lex_sim)):
        statistics, controls = diagnostics(name, queries, ranking, score, labels, pred, conf, marked, keys, expected)
        detail.extend(statistics)
        matched.extend(controls)
    save(out, 'density_diagnostics', detail)
    save(out, 'matched_density', matched)
    selection = {'standard': standard, 'density_weighted': standard, 'density_diverse': diverse,
                 'dispersed_errors': {i: int(i in dispersed) for i in base},
                 'concentrated_errors': {i: int(i in clustered) for i in base}}
    for name, subset in selection.items():
        save(out, f'{name}_selection', [{'source_row': int(source[i]), 'label': y, 'probability': float(p[i]),
                                        'weight': weighted[i] if name == 'density_weighted' else 1.}
                                       for i, y in subset.items()])
    diagnostics_summary = {'seed': seed, 'supervised_predictions': cfg['supervised_from'],
                           'budget': BUDGET, 'confidence': CONFIDENCE, 'cosine_cutoff': cutoff,
                           'clean_train': len(train), 'clean_initial': int(marked.sum()), 'clean_pool': len(pool),
                           'cosine_reference': len(train), 'jaccard_reference': len(lexical_refs),
                           'queries': len(queries), 'queries_by_prediction': dict(Counter(pred[queries].tolist())),
                           'diversity_candidates': len(candidates), 'noise_negatives': len(neg),
                           'standard': {**related(vectors, list(standard), matrix, lexical_index, cutoff),
                                        'quality': selected_quality(standard, labels, pred, conf),
                                        'mean_degree_including_self': float(degree.mean())},
                           'diverse': {**related(vectors, list(diverse), matrix, lexical_index, cutoff),
                                       'quality': selected_quality(diverse, labels, pred, conf)},
                           'noise': {'concentrated': related(vectors, sorted(clustered), matrix, lexical_index, cutoff),
                                     'dispersed': related(vectors, sorted(dispersed), matrix, lexical_index, cutoff),
                                     'project_counts': dict(Counter(projects[sorted(clustered)].tolist())),
                                     'mean_abs_confidence_difference': mean(abs(conf[i] - conf[j]).item() for i, j in error_pairs),
                                     'mean_abs_log2_length_difference': mean(abs(np.log2(lengths[i] / lengths[j])).item()
                                                                           for i, j in error_pairs),
                                     'mean_abs_density_difference': mean(abs(density[i] - density[j]).item()
                                                                        for i, j in error_pairs)}}
    # Define one test region shared by both error interventions. Fit its
    # cutoff on validation representations, without reading validation labels.
    anchors = sorted(clustered | dispersed)
    held = {part: [clean[i] for i in splits[part] if i in clean] for part in ('valid', 'test')}
    closeness = {part: (vectors[ids] @ vectors[anchors].T).max(1).values.cpu().numpy() for part, ids in held.items()}
    threshold = float(np.quantile(closeness['valid'], .80))
    save(out, 'holdout_regions', [{'source_row': int(source[i]), 'split': part, 'near_errors': int(p >= threshold),
                                  'error_similarity': float(p)}
                                 for part, ids in held.items() for i, p in zip(ids, closeness[part], strict=True)])
    write_json(out / 'analysis.json', {**diagnostics_summary, 'holdout_near_cutoff': threshold})
    print(dataset, seed, 'density statistics and all matched selections saved', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyze density and prepare matched pseudo-label cohorts')
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--seed', nargs='+', type=int, choices=SEEDS, default=[42])
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    data, splits = dataset_rows(args.dataset)
    for seed in args.seed:
        analyze_case(args.dataset, seed, data, splits, torch.device(args.device))
