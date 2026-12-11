import csv
import json
from collections import Counter, defaultdict

import numpy as np
import torch
from scipy.sparse import csr_matrix, diags
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from src.cwe_hierarchy import COARSE
from src.density import cosine_neighbors
from src.neighbors import KS


SEED = 42
MIN_TRAIN = 50
GRAPH_K = 20
KNN_K = 5


def event_exclusions(rows, cross_project=False):
    projects = np.array([row['project'] for row in rows])
    groups = defaultdict(list)
    keys = []
    for i, row in enumerate(rows):
        members = ([('commit', row['commit'])] if row['commit'] else [])
        members.extend(('cve', cve) for cve in row['cves'].split('|') if cve)
        keys.append(members)
        for key in members:
            groups[key].append(i)
    groups = {key: np.asarray(values) for key, values in groups.items()}

    def exclude(query, reference):
        position = np.full(len(rows), -1, dtype=int)
        position[reference] = np.arange(len(reference))
        mask = query[:, None] == reference[None, :]
        if cross_project:
            qp, rp = projects[query], projects[reference]
            mask |= (qp[:, None] == rp) | (qp[:, None] == '') | (rp == '')
        for j, i in enumerate(query):
            for key in keys[i]:
                slots = position[groups[key]]
                mask[j, slots[slots >= 0]] = True
        return mask

    return exclude


def label_availability(labels, exclude):
    ids = np.arange(len(labels))
    n_classes = int(labels.max()) + 1
    available = np.empty((len(ids), n_classes), dtype=bool)
    if exclude is None:
        counts = np.bincount(labels, minlength=n_classes)
        available[:] = counts > 0
        available[ids, labels] = counts[labels] > 1
    else:
        for start in range(0, len(ids), 128):
            query = ids[start:start + 128]
            for i, excluded in zip(query, exclude(query, ids), strict=True):
                available[i] = np.bincount(labels[~excluded], minlength=n_classes) > 0
    return available


def agreement(labels, neighbors, scores, available, classes=None, control_neighbors=None):
    result = []
    for k in KS:
        eligible = np.isfinite(scores[:, :k]).all(axis=1)
        own = labels[eligible]
        retrieved = labels[neighbors[eligible, :k]]
        matching = (retrieved == own[:, None]).mean(axis=1)
        if not len(own):
            result.append({'k': k, 'queries': 0, 'query_classes': 0, 'micro': None, 'macro': None,
                           'random_micro': None, 'random_macro': None, 'random_strata': 0})
            continue
        # Match the retrieved CWE distribution exactly within each set of feasible CWE labels.
        _, strata = np.unique(np.packbits(available[eligible], axis=1), axis=0, return_inverse=True)
        n_labels = available.shape[1]
        counts = np.zeros((int(strata.max()) + 1, n_labels), dtype=np.int64)
        null_neighbors = retrieved if control_neighbors is None else labels[control_neighbors[eligible, :k]]
        np.add.at(counts, (np.repeat(strata, k), null_neighbors.ravel()), 1)
        baseline = counts[strata, own] / counts.sum(axis=1)[strata]
        support = np.bincount(own, minlength=n_labels)
        macro_weights = 1 / support[own]
        result.append({'k': k, 'queries': int(eligible.sum()), 'query_classes': int((support > 0).sum()),
                       'micro': float(matching.mean()), 'macro': float(np.average(matching, weights=macro_weights)),
                       'random_micro': float(baseline.mean()), 'random_macro': float(np.average(baseline, weights=macro_weights)),
                       'random_strata': len(counts)})
        if classes is not None:
            hits = np.bincount(own, weights=matching, minlength=n_labels)
            expected = np.bincount(own, weights=baseline, minlength=n_labels)
            result[-1]['per_cwe'] = {cwe: {'queries': int(support[i]), 'agreement': float(hits[i] / support[i]),
                                          'matched_random': float(expected[i] / support[i])}
                                     for i, cwe in enumerate(classes) if support[i]}
    return result


def similarity_pairs(rows, vectors, hierarchy, exclude, scope):
    rng = np.random.default_rng(SEED)
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[row['cwe']].append(i)
    classes = sorted(grouped)
    by_type = [np.array(grouped[cwe]) for cwe in classes]
    label = np.empty(len(rows), dtype=int)
    for i, ids in enumerate(by_type):
        label[ids] = i
    fine = [i for i, cwe in enumerate(classes) if hierarchy.is_fine(cwe)]
    siblings = {i: [j for j in fine if i != j and
                    hierarchy.parents[classes[i]] & hierarchy.parents[classes[j]]] for i in fine}
    reference = np.arange(len(rows))
    result = []
    for t, ids in enumerate(by_type):
        anchors = rng.choice(ids, min(len(ids), 200), replace=False)
        for anchor in anchors:
            allowed = ~exclude(np.array([anchor]), reference)[0]
            same = by_type[t][allowed[by_type[t]]]
            available = np.bincount(label[allowed], minlength=len(classes)) > 0
            available[t] = False
            if not len(same) or not available.any():
                continue
            other_type = int(rng.choice(np.flatnonzero(available)))
            other = int(rng.choice(by_type[other_type][allowed[by_type[other_type]]]))
            match = int(rng.choice(same))
            peer = [j for j in siblings.get(t, ()) if available[j]]
            sibling_type, sibling_value, parents = '', None, ''
            if peer:
                peer_type = int(rng.choice(peer))
                peer_id = int(rng.choice(by_type[peer_type][allowed[by_type[peer_type]]]))
                sibling_type = classes[peer_type]
                sibling_value = float(vectors[anchor] @ vectors[peer_id])
                parents = '|'.join(sorted(hierarchy.parents[classes[t]] & hierarchy.parents[sibling_type]))
            result.append({'scope': scope, 'source_row': rows[anchor]['source_row'], 'cwe': classes[t],
                           'same': float(vectors[anchor] @ vectors[match]), 'different': float(vectors[anchor] @ vectors[other]),
                           'sibling_cwe': sibling_type, 'sibling': sibling_value, 'shared_parents': parents})
    return result


def paired_summary(pairs, other):
    by_cwe = defaultdict(list)
    for row in pairs:
        if row[other] is not None:
            by_cwe[row['cwe']].append((row['same'], row[other]))
    if not by_cwe:
        return {'pairs': 0, 'types': 0}
    values = [(np.asarray(v), 1 / len(v)) for v in by_cwe.values()]
    samples = np.concatenate([v for v, _ in values])
    weights = np.concatenate([np.full(len(v), w) for v, w in values])
    tie_aware = (samples[:, 0] > samples[:, 1]) + .5 * (samples[:, 0] == samples[:, 1])
    return {'pairs': len(samples), 'types': len(values), 'same_mean': float(np.average(samples[:, 0], weights=weights)),
            'other_mean': float(np.average(samples[:, 1], weights=weights)), 'same_higher': float(np.average(tie_aware, weights=weights)),
            'same_quantiles': np.quantile(samples[:, 0], [.1, .5, .9]).tolist(),
            'other_quantiles': np.quantile(samples[:, 1], [.1, .5, .9]).tolist()}


def supported_fine_types(rows, hierarchy):
    counts = Counter(row['cwe'] for row in rows if row['split'] == 'train' and hierarchy.is_fine(row['cwe']))
    return sorted(cwe for cwe, count in counts.items() if count >= MIN_TRAIN)


def project_bootstrap(rows, labels, frozen, adapted, scores):
    rng = np.random.default_rng(SEED)
    result = []
    for k in KS:
        usable = np.isfinite(scores[:, :k]).all(axis=1)
        ids = np.flatnonzero(usable)
        if not len(ids):
            result.append({'k': k, 'projects': 0, 'percentile_95': None})
            continue
        own = labels[ids]
        _, projects = np.unique([rows[i]['project'] for i in ids], return_inverse=True)
        delta = ((labels[adapted[ids, :k]] == own[:, None]).mean(axis=1)
                 - (labels[frozen[ids, :k]] == own[:, None]).mean(axis=1))
        n_projects = int(projects.max()) + 1
        support = np.zeros((n_projects, int(labels.max()) + 1))
        wins = np.zeros_like(support)
        np.add.at(support, (projects, own), 1.)
        np.add.at(wins, (projects, own), delta)
        counts = rng.multinomial(n_projects, np.full(n_projects, 1. / n_projects), size=2000)
        denominators = counts @ support
        by_cwe = np.divide(counts @ wins, denominators, out=np.zeros_like(denominators), where=denominators > 0)
        macro = by_cwe.sum(axis=1) / (denominators > 0).sum(axis=1)
        result.append({'k': k, 'projects': n_projects, 'percentile_95': np.quantile(macro, [.025, .975]).tolist()})
    return result


def neighbor_analysis(rows, vectors, hierarchy, out, device, suffix='', frozen_vectors=None, frozen_results=None):
    if (frozen_vectors is None) != (frozen_results is None):
        raise ValueError('A frozen comparison requires both previous results and aligned vectors')
    classes, labels = np.unique([row['cwe'] for row in rows], return_inverse=True)
    ids = np.arange(len(rows))
    tensor = torch.as_tensor(vectors, device=device)
    scopes = {'all': None, 'different_event': event_exclusions(rows), 'cross_project': event_exclusions(rows, True)}
    summary, pairs = {}, []
    if frozen_vectors is not None:
        frozen_tensor = torch.as_tensor(frozen_vectors, device=device)
        frozen_summary = {}
    for name, exclude in scopes.items():
        nearest, scores = cosine_neighbors(tensor, ids, ids, k=max(KS), exclude=exclude)
        available = label_availability(labels, exclude)
        control = None
        if frozen_vectors is not None:
            control, control_scores = cosine_neighbors(frozen_tensor, ids, ids, k=max(KS), exclude=exclude)
            if not np.array_equal(np.isfinite(scores), np.isfinite(control_scores)):
                raise ValueError('The two embeddings have different eligible neighbor slots')
            frozen_summary[name] = {'agreement': agreement(labels, control, control_scores, available, classes)}
        summary[name] = {'agreement': agreement(labels, nearest, scores, available, classes, control)}
        if control is not None and name == 'cross_project':
            summary[name]['paired_project_bootstrap'] = project_bootstrap(rows, labels, control, nearest, scores)
        if exclude is not None:
            sample = similarity_pairs(rows, vectors, hierarchy, exclude, name)
            pairs.extend(sample)
            summary[name]['same_vs_different'] = paired_summary(sample, 'different')
            summary[name]['same_vs_sibling'] = paired_summary(sample, 'sibling')
            if control is not None:
                for key in ('same_vs_different', 'same_vs_sibling'):
                    frozen_summary[name][key] = frozen_results[name][key]
        print(out.name, name, 'neighborhood statistics ready', flush=True)
    write_json(out / f'neighbors{suffix}.json', summary)
    if frozen_vectors is not None:
        write_json(out / f'frozen_neighbors{suffix}.json', frozen_summary)
    with (out / f'pair_similarities{suffix}.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=('scope', 'source_row', 'cwe', 'same', 'different',
                                                     'sibling_cwe', 'sibling', 'shared_parents'))
        writer.writeheader()
        writer.writerows(pairs)


def stratified_seeds(rows, fine_train, types, count, rng):
    by_type = {cwe: np.asarray([i for i in fine_train if rows[i]['cwe'] == cwe]) for cwe in types}
    total = sum(map(len, by_type.values()))
    quota = {cwe: len(ids) * count / total for cwe, ids in by_type.items()}
    counts = {cwe: int(n) for cwe, n in quota.items()}
    remainder = count - sum(counts.values())
    for cwe in sorted(types, key=lambda code: (-(quota[code] - counts[code]), code))[:remainder]:
        counts[cwe] += 1
    return {int(i): cwe for cwe, ids in by_type.items() for i in rng.choice(ids, counts[cwe], replace=False)}


def simulated_hints(rows, indices, hierarchy, candidates, rng):
    possible = {}
    for i in indices:
        ancestry = hierarchy.ancestors(rows[i]['cwe'])
        ambiguous = [parent for parent in ancestry if len(candidates.get(parent, ())) >= 2]
        if ambiguous:
            distance = min(ancestry[parent] for parent in ambiguous)
            possible[i] = sorted(parent for parent in ambiguous if ancestry[parent] == distance)
    chosen = rng.choice(sorted(possible), round(len(possible) * .5), replace=False)
    return {int(i): str(rng.choice(possible[i])) for i in chosen}, len(possible)


def normalize(scores):
    total = scores.sum(axis=1, keepdims=True)
    return np.divide(scores, total, out=np.zeros_like(scores), where=total > 0)


def candidate_mask(ids, classes, hints, candidates):
    mask = np.ones((len(ids), len(classes)), dtype=bool)
    for j, i in enumerate(ids):
        if i in hints:
            mask[j] = np.isin(classes, sorted(candidates[hints[i]]))
    return mask


def sparse_graph(tensor, train, exclude):
    neighbors, cosine = cosine_neighbors(tensor, train, train, k=GRAPH_K, exclude=exclude)
    slots = np.full(len(tensor), -1, dtype=int)
    slots[train] = np.arange(len(train))
    weights = np.maximum(cosine.ravel(), 0)
    graph = csr_matrix((weights, (np.repeat(slots[train], GRAPH_K), slots[neighbors.ravel()])),
                       shape=(len(train), len(train)))
    graph.eliminate_zeros()
    graph = graph.maximum(graph.T)
    degree = np.asarray(graph.sum(axis=1)).ravel()
    inv = np.divide(1, degree, out=np.zeros_like(degree), where=degree > 0)
    return diags(inv) @ graph, int((degree == 0).sum())


def propagate(graph, seed_matrix, labeled, mask, iterations=1000, tolerance=1e-6):
    current = seed_matrix.copy()
    for it in range(1, iterations + 1):
        update = normalize((graph @ current) * mask)
        update[labeled] = seed_matrix[labeled]
        delta = float(np.abs(current - update).max())
        current = update
        if delta <= tolerance:
            break
    return current, {'iterations': it, 'converged': delta <= tolerance, 'max_update': delta}


def predictions(probabilities):
    return np.where(probabilities.sum(axis=1) > 0, probabilities.argmax(axis=1), -1)


def metrics(truth, scores, classes, rare):
    yhat = predictions(scores)
    ids = np.arange(len(classes))
    p, r, f, support = precision_recall_fscore_support(truth, yhat, labels=ids, zero_division=0)
    seen = support > 0
    rare_seen = seen & rare
    return {'samples': len(truth), 'macro_f1': float(f[seen].mean()), 'micro_f1': f1_score(truth, yhat, average='micro'),
            'accuracy': accuracy_score(truth, yhat), 'coverage': float((yhat >= 0).mean()),
            'low_frequency_macro_f1': float(f[rare_seen].mean()) if rare_seen.any() else None,
            'low_frequency_macro_recall': float(r[rare_seen].mean()) if rare_seen.any() else None,
            'low_frequency_support': int(support[rare_seen].sum()),
            'per_cwe': {cwe: {'precision': float(p[j]), 'recall': float(r[j]), 'f1': float(f[j]),
                              'support': int(support[j])} for j, cwe in enumerate(classes)}}


def coverage_stats(probabilities, actual=None):
    yhat = predictions(probabilities)
    covered = yhat >= 0
    confidence = probabilities.max(axis=1)
    high = covered & (confidence >= .7)
    edges = [0., .2, .4, .6, .8, 1.]
    return {'samples': len(yhat), 'covered': int(covered.sum()), 'coverage': float(covered.mean()),
            'accuracy_on_covered': float((yhat[covered] == actual[covered]).mean()) if actual is not None and covered.any() else None,
            'covered_at_confidence_0.7': int(high.sum()),
            'accuracy_at_confidence_0.7': float((yhat[high] == actual[high]).mean()) if actual is not None and high.any() else None,
            'covered_confidence_histogram': {'edges': edges, 'counts': np.histogram(np.clip(confidence[covered], 0, 1), edges)[0].tolist()},
            'covered_confidence_quantiles': np.quantile(confidence[covered], [.1, .5, .9]).tolist() if covered.any() else None}


def candidate_sizes(hints, candidates):
    sizes = [len(candidates[parent]) for parent in hints.values()]
    return {'examples': len(sizes), 'mean_size': float(np.mean(sizes)) if sizes else None,
            'median_size': float(np.median(sizes)) if sizes else None, 'size_counts': dict(sorted(Counter(sizes).items()))}


def restore_supervision(reference, rows, train, test, classes, natural, candidates):
    saved = json.loads((reference / 'propagation.json').read_text())
    if classes.tolist() != saved['fine_classes'] or len(test) != saved['fine_test']:
        raise ValueError('The CWE vocabulary or fine test size differs from the reference run')
    with (reference / 'training_supervision.csv').open(newline='', encoding='utf-8') as stream:
        records = list(csv.DictReader(stream))
    if [record['source_row'] for record in records] != [rows[i]['source_row'] for i in train]:
        raise ValueError('Training graph node order differs from the reference run')
    seed = {i: record['exact_seed_cwe'] for i, record in zip(train, records, strict=True) if record['exact_seed_cwe']}
    actual_natural = {i: record['natural_coarse'] for i, record in zip(train, records, strict=True) if record['natural_coarse']}
    sim_train = {i: record['simulated_coarse'] for i, record in zip(train, records, strict=True) if record['simulated_coarse']}
    if (len(seed) != saved['seed_total'] or any(rows[i]['cwe'] != cwe for i, cwe in seed.items())
            or dict(Counter(seed.values())) != saved['seed_counts'] or actual_natural != natural
            or seed.keys() & sim_train.keys()):
        raise ValueError('The exact seeds or natural coarse supervision differ from the reference run')
    with (reference / 'predictions.csv').open(newline='', encoding='utf-8') as stream:
        records = [r for r in csv.DictReader(stream) if r['scenario'] == 'simulated' and r['method'] == 'lp']
    if [record['source_row'] for record in records] != [rows[i]['source_row'] for i in test]:
        raise ValueError('Inductive test node order differs from the reference run')
    sim_test = {i: r['observed_coarse'] for i, r in zip(test, records, strict=True) if r['observed_coarse']}
    if any(parent not in candidates for parent in (*sim_train.values(), *sim_test.values())):
        raise ValueError('The recorded coarse hints are incompatible with this hierarchy')
    return seed, sim_train, sim_test, saved['simulated_eligible_train'], saved['simulated_eligible_test']


def propagation_experiments(rows, vectors, hierarchy, out, device, *, reference=None, ce_test=None):
    fine = {i for i, row in enumerate(rows) if hierarchy.is_fine(row['cwe'])}
    classes = np.array(supported_fine_types(rows, hierarchy))
    if len(classes) < 2:
        raise ValueError('Too few fine CWE classes at the fixed training support')
    class_index = {cwe: j for j, cwe in enumerate(classes)}
    candidates = hierarchy.candidates(classes)
    fine_train = [i for i in sorted(fine) if rows[i]['split'] == 'train' and rows[i]['cwe'] in class_index]
    natural = {i: row['cwe'] for i, row in enumerate(rows) if row['split'] == 'train' and row['cwe'] in candidates}
    train = np.array(sorted(set(fine_train) | natural.keys()))
    test = np.array([i for i in sorted(fine) if rows[i]['split'] == 'test' and rows[i]['cwe'] in class_index])
    if not len(test) or np.intersect1d(train, test).size:
        raise ValueError('Missing or overlapping fine CWE test cohort')

    if reference is None:
        rng = np.random.default_rng(SEED)
        seed = stratified_seeds(rows, fine_train, classes, round(.1 * len(train)), rng)
        pending = [i for i in fine_train if i not in seed]
        sim_train, eligible_train = simulated_hints(rows, pending, hierarchy, candidates, rng)
        sim_test, eligible_test = simulated_hints(rows, test, hierarchy, candidates, rng)
    else:
        seed, sim_train, sim_test, eligible_train, eligible_test = restore_supervision(
            reference, rows, train, test, classes, natural, candidates)
        pending = [i for i in fine_train if i not in seed]
    labeled = np.array(sorted(seed))
    observed = np.array([class_index[seed[i]] for i in labeled])
    train_positions = {i: j for j, i in enumerate(train)}
    seed_positions = np.array([train_positions[i] for i in labeled])
    ce_scores = None
    if ce_test is not None:
        with ce_test.open(newline='', encoding='utf-8') as stream:
            records = list(csv.DictReader(stream))
        if [record['source_row'] for record in records] != [rows[i]['source_row'] for i in test]:
            raise ValueError('CE head scores must correspond to the exact reference test rows')
        ce_scores = np.asarray([[float(record[cwe]) for cwe in classes] for record in records])
        if not np.isfinite(ce_scores).all() or (ce_scores < 0).any() or not np.allclose(ce_scores.sum(axis=1), 1.):
            raise ValueError('Invalid CE head probabilities')
    seed_counts = Counter(seed.values())
    rare = np.array([seed_counts[cwe] <= 10 for cwe in classes])
    eye = np.eye(len(classes), dtype=np.float32)
    seeds = np.zeros((len(train), len(classes)), dtype=np.float32)
    seeds[seed_positions] = eye[observed]
    truth = np.array([class_index[rows[i]['cwe']] for i in test])
    pending_truth = np.array([class_index[rows[i]['cwe']] for i in pending])
    pending_positions = np.array([train_positions[i] for i in pending])
    hinted = np.isin(test, list(sim_test))

    tensor = torch.as_tensor(vectors, device=device)
    graph, isolates = sparse_graph(tensor, train, event_exclusions(rows))
    test_neighbors, test_cosine = cosine_neighbors(tensor, test, train, k=GRAPH_K)
    positions = np.full(len(rows), -1, dtype=int)
    positions[train] = np.arange(len(train))
    test_positions = positions[test_neighbors]
    if (test_positions < 0).any():
        raise ValueError('Inductive inference must use training graph nodes only')
    test_weights = np.maximum(test_cosine, 0.)
    knn_refs, _ = cosine_neighbors(tensor, test, labeled, k=KNN_K)
    knn = eye[observed[np.searchsorted(labeled, knn_refs)]].mean(axis=1)
    linear = LogisticRegression(C=1., class_weight='balanced', max_iter=500, random_state=SEED)
    linear.fit(vectors[labeled], observed)
    linear_test = linear.predict_proba(vectors[test])

    def infer(probs):
        return normalize(np.einsum('nk,nkc->nc', test_weights, probs[test_positions]))

    results, prediction_rows, propagated_rows = {}, [], []
    pending_ids = set(pending)
    unlabeled = np.array([i for i in train if i not in seed])
    unlabeled_positions = positions[unlabeled]
    for scenario, train_hints, test_hints in (('hidden', {}, {}), ('natural', natural, {}),
                                               ('simulated', sim_train, sim_test)):
        train_mask = candidate_mask(train, classes, train_hints, candidates)
        state, info = propagate(graph, seeds, seed_positions, train_mask)
        propagated = infer(state)
        if scenario == 'hidden':
            plain_train, plain_test = state, propagated
        test_mask = candidate_mask(test, classes, test_hints, candidates)
        base = {'linear': linear_test, 'knn': knn, 'lp': plain_test}
        if ce_scores is not None:
            base['ce_head'] = ce_scores
        if scenario != 'hidden':
            base.update(linear_candidates=normalize(linear_test * test_mask),
                        lp_candidates=normalize(plain_test * test_mask),
                        hierarchical_lp=normalize(propagated * test_mask))
            if ce_scores is not None:
                base['ce_candidates'] = normalize(ce_scores * test_mask)
        report = {'test': {method: metrics(truth, scores, classes, rare) for method, scores in base.items()},
                  'convergence': info,
                  'propagated_hidden_fine': coverage_stats(state[pending_positions], pending_truth),
                  'candidate_sizes_train': candidate_sizes(train_hints, candidates),
                  'candidate_sizes_test': candidate_sizes(test_hints, candidates)}
        if scenario != 'hidden' and train_hints:
            coarse_ids = np.array(sorted(train_hints))
            slots = np.asarray([train_positions[i] for i in coarse_ids])
            constrained_linear = normalize(linear.predict_proba(vectors[coarse_ids]) * train_mask[slots])
            refs = (np.array([class_index[rows[i]['cwe']] for i in coarse_ids]) if scenario == 'simulated' else None)
            report['train_coarse_disambiguation'] = {'linear_candidates': coverage_stats(constrained_linear, refs),
                                                     'lp_candidates': coverage_stats(normalize(plain_train[slots] * train_mask[slots]), refs),
                                                     'hierarchical_lp': coverage_stats(state[slots], refs)}
        if scenario == 'simulated' and hinted.any():
            report['test_hinted_only'] = {name: metrics(truth[hinted], scores[hinted], classes, rare)
                                          for name, scores in base.items()}
            report['hierarchical_lp_blind_test'] = metrics(truth, propagated, classes, rare)
        results[scenario] = report
        unobserved = state[unlabeled_positions]
        propagated_rows.extend((scenario, rows[i]['source_row'], rows[i]['cwe'] if i in pending_ids else '',
                                train_hints.get(i, ''), classes[y] if y >= 0 else '', float(probability))
                               for i, y, probability in zip(unlabeled, predictions(unobserved),
                                                            unobserved.max(axis=1), strict=True))
        for method, probs in base.items():
            prediction_rows.extend((scenario, method, rows[i]['source_row'], rows[i]['cwe'], test_hints.get(i, ''),
                                    classes[y] if y >= 0 else '', float(p))
                                   for i, y, p in zip(test, predictions(probs), probs.max(axis=1), strict=True))

    write_json(out / 'propagation.json', {'seed': SEED, 'minimum_fine_train': MIN_TRAIN, 'training_nodes': len(train),
                                          'fine_training_nodes': len(fine_train), 'natural_coarse_nodes': len(natural),
                                          'uncovered_natural_coarse_train': sum(row['split'] == 'train' and
                                              hierarchy.level.get(row['cwe']) in COARSE and i not in natural
                                              for i, row in enumerate(rows)),
                                          'fine_test': len(test), 'fine_classes': classes.tolist(),
                                          'seed_counts': dict(seed_counts), 'seed_total': len(seed),
                                          'low_frequency_classes': classes[rare].tolist(), 'graph_k': GRAPH_K,
                                          'knn_k': KNN_K, 'graph_isolates': isolates, 'graph_edges': graph.nnz,
                                          'simulated_eligible_train': eligible_train, 'simulated_eligible_test': eligible_test,
                                          'scenarios': results})
    with (out / 'predictions.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('scenario', 'method', 'source_row', 'reference_cwe', 'observed_coarse', 'prediction', 'confidence'))
        writer.writerows(prediction_rows)
    with (out / 'propagated_train.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('scenario', 'source_row', 'reference_fine_cwe', 'observed_coarse', 'prediction', 'confidence'))
        writer.writerows(propagated_rows)
    with (out / 'training_supervision.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('source_row', 'exact_seed_cwe', 'natural_coarse', 'simulated_coarse'))
        writer.writerows((rows[i]['source_row'], seed.get(i, ''), natural.get(i, ''), sim_train.get(i, '')) for i in train)
    print(out.name, len(train), 'training graph nodes,', len(seed), 'exact seeds,', len(test), 'fine test nodes', flush=True)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
