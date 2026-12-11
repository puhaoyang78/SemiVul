from collections import Counter, defaultdict

import numpy as np
import torch
from scipy.sparse import csr_matrix


def cosine_neighbors(vectors, queries, reference, k=20, batch=128, exclude=None):
    """Search exact cosine scores in query blocks using normalized vectors."""
    reference = np.asarray(reference)
    queries = np.asarray(queries)
    positions = {i: j for j, i in enumerate(reference)}
    refs = vectors[reference]
    neighbors, similarities = [], []
    for start in range(0, len(queries), batch):
        ids = queries[start:start + batch]
        scores = vectors[ids] @ refs.T
        pairs = [(j, positions[i]) for j, i in enumerate(ids) if i in positions]
        if pairs:
            q, r = zip(*pairs)
            scores[list(q), list(r)] = -torch.inf
        if exclude is not None:
            scores.masked_fill_(torch.as_tensor(exclude(ids, reference), device=vectors.device), -torch.inf)
        values, order = torch.topk(scores, k)
        neighbors.append(reference[order.cpu().numpy()])
        similarities.append(values.cpu().numpy())
    return np.concatenate(neighbors), np.concatenate(similarities)


def trigram_matrix(ids, codes, pattern):
    vocabulary, columns, pointers = {}, [], [0]
    for i in ids:
        tokens = pattern.findall(codes(i))
        grams = set(zip(tokens, tokens[1:], tokens[2:])) if len(tokens) >= 3 else {tuple(tokens)}
        columns.extend(sorted(vocabulary.setdefault(gram, len(vocabulary)) for gram in grams))
        pointers.append(len(columns))
    return csr_matrix((np.ones(len(columns), dtype=np.int32), columns, pointers),
                      shape=(len(ids), len(vocabulary)))


def jaccard_batches(matrix, queries, reference, batch=64):
    reference = np.asarray(reference)
    sizes = np.diff(matrix.indptr)
    transpose = matrix[reference].T
    positions = {i: j for j, i in enumerate(reference)}
    for start in range(0, len(queries), batch):
        ids = np.asarray(queries[start:start + batch])
        intersection = (matrix[ids] @ transpose).toarray()
        scores = intersection / (sizes[ids, None] + sizes[reference] - intersection)
        for j, i in enumerate(ids):
            if i in positions:
                scores[j, positions[i]] = -np.inf
        yield scores


def jaccard_neighbors(matrix, queries, reference, k=20):
    neighbors, similarities = [], []
    for scores in jaccard_batches(matrix, queries, reference):
        order = np.argsort(-scores, axis=1, kind='stable')[:, :k]
        neighbors.append(np.asarray(reference)[order])
        similarities.append(np.take_along_axis(scores, order, axis=1))
    return np.concatenate(neighbors), np.concatenate(similarities)


def diversity_sample(vectors, candidates, predicted, quotas, local_density):
    ids = np.asarray(candidates)
    group = predicted[ids]
    remaining = Counter(quotas)
    if any(n > (group == y).sum() for y, n in remaining.items()):
        raise ValueError('Not enough confident candidates for the matched quotas')
    features = vectors[ids]
    live = {y: torch.as_tensor(group == y, device=vectors.device) for y in remaining}
    distance = torch.as_tensor(local_density[ids].copy(), device=vectors.device, dtype=vectors.dtype)
    selected = {}
    for step in range(sum(quotas.values())):
        available = [live[y] for y, n in remaining.items() if n]
        mask = torch.stack(available).any(0)
        center = int(distance.masked_fill(~mask, torch.inf).argmin())
        i, y = int(ids[center]), int(group[center])
        selected[i] = y
        remaining[y] -= 1
        live[y][center] = False
        similarity = features @ features[center]
        distance = similarity if step == 0 else torch.maximum(distance, similarity)
    return selected


def inverse_density_weights(vectors, ids, threshold):
    ids = list(ids)
    x = vectors[ids]
    edges = (x @ x.T >= threshold).fill_diagonal_(False)
    counts = (edges.sum(1) + 1).cpu().numpy()
    weights = 1.0 / counts
    return dict(zip(ids, (weights / weights.mean()).tolist(), strict=True)), counts


def noise_groups(vectors, candidates, projects, confidence, lengths, density, flips=100):
    """Build one shared reference-negative cohort with two disjoint error sets."""
    candidates = np.asarray(candidates)
    nearest, scores = cosine_neighbors(vectors, candidates, candidates, k=12)
    projects_available = Counter(projects[candidates])
    used_per_project, concentrated = Counter(), set()
    edges = sorted(((-s, int(u), int(v)) for u, ns, ss in zip(candidates, nearest, scores, strict=True)
                    for v, s in zip(ns, ss, strict=True) if projects[u] == projects[v]))
    for _, u, v in edges:
        project = projects[u]
        if {u, v}.isdisjoint(concentrated) and 2 * (used_per_project[project] + 2) <= projects_available[project]:
            concentrated.update((u, v))
            used_per_project[project] += 2
            if len(concentrated) == flips:
                break
    if len(concentrated) != flips:
        raise ValueError(f'Only {len(concentrated)} of {flips} clustered reference-negative errors were constructible')
    support = defaultdict(list)
    for i in candidates:
        if i not in concentrated:
            support[projects[i]].append(int(i))
    scale = np.maximum(np.std(density[candidates]), .001)
    dispersion, pairs = set(), []
    for u in sorted(concentrated):
        local = np.array([i for i in support[projects[u]] if i not in dispersion])
        distance = (abs(np.log2(lengths[local] / lengths[u])) + 12 * abs(confidence[local] - confidence[u])
                    + abs(density[local] - density[u]) / scale)
        shortlist = np.argsort(distance, kind='stable')[:24]
        if dispersion:
            score = (vectors[local[shortlist]] @ vectors[sorted(dispersion)].T).max(1).values.cpu().numpy()
            best = shortlist[np.argmin(score + .10 * distance[shortlist])]
        else:
            best = shortlist[0]
        v = int(local[best])
        dispersion.add(v)
        pairs.append((u, v))
    return concentrated, dispersion, pairs
