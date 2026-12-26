"""Fixed-budget PN + nnNU and sparse label propagation for the CodeBERT controls."""
from math import ceil

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import cg
from scipy.special import xlogy
from torch.nn import functional as F


def sample_schedule(ids, batch, steps, seed):
    rng = np.random.default_rng(seed)
    draws = batch * steps
    order = np.concatenate([rng.permutation(ids) for _ in range(ceil(draws / len(ids)))])
    return order[:draws].reshape(steps, batch)


def pnu_batches(labels, pool, steps, seed):
    positive = sorted(i for i, y in labels.items() if y == 1)
    negative = sorted(i for i, y in labels.items() if y == 0)
    if not positive or not negative or not len(pool) or labels.keys() & set(pool):
        raise ValueError('Expected disjoint nonempty P, N and U')
    return np.concatenate((sample_schedule(positive, 8, steps, seed),
                           sample_schedule(negative, 8, steps, seed+1),
                           sample_schedule(sorted(pool), 16, steps, seed+2)), axis=1)


def pnu_risk(margin, prior):
    """Original pure CodeBERT nnNU arm, with the class-swapped correction clipped per batch."""
    p, n, u = margin.split((8, 8, 16))
    negative = (1-prior) * F.softplus(n).mean()
    pn = prior * F.softplus(-p).mean() + negative
    correction = F.softplus(-u).mean() - (1-prior) * F.softplus(-n).mean()
    nnnu = negative + correction.relu()
    return .5 * (pn + nnnu), pn, nnnu, correction


@torch.inference_mode()
def knn_graph(cls, device, k, gamma, block=1024):
    """Exact cosine neighbors in query blocks. Never materialize the full Gram matrix."""
    n = len(cls)
    if not 0 < k < n or not torch.isfinite(cls).all():
        raise ValueError('Invalid training descriptors or neighborhood size')
    x = F.normalize(cls.to(device=device, dtype=torch.float32), dim=1)
    neighbors = np.empty((n, k), dtype=np.int32)
    weights = np.empty((n, k), dtype=np.float32)
    for start in range(0, n, block):
        stop = min(start + block, n)
        scores = x[start:stop] @ x.T
        scores[:, start:stop].fill_diagonal_(-torch.inf)
        v, j = scores.topk(k, dim=1, sorted=False)
        neighbors[start:stop] = j.cpu().numpy()
        weights[start:stop] = v.clamp_min_(0).pow_(gamma).cpu().numpy()
        del scores
    a = sparse.csr_matrix((weights.ravel(), neighbors.ravel(), np.arange(n+1, dtype=np.int32)*k),
                          shape=(n, n))
    w = (a + a.T).tocsr()
    w.eliminate_zeros()
    degree = np.asarray(w.sum(axis=1)).ravel().astype(np.float64)
    scale = sparse.diags(1 / np.sqrt(np.where(degree > 0, degree, 1.)))
    return (scale @ w @ scale).tocsr()


def propagate(graph, visible, alpha, iterations):
    """Iscen et al., Alg. 1. Only visible rows contribute sources to the two CG solves."""
    known = visible >= 0
    if (graph.shape != (len(visible), len(visible)) or set(visible.tolist()) != {-1, 0, 1}
            or not 0 < alpha < 1):
        raise ValueError('Expected a training-only graph and labels in {-1, 0, 1}')
    system = sparse.eye(len(visible), format='csr') - alpha * graph
    z = np.empty((len(visible), 2))
    residuals = []
    for y in (0, 1):
        source = (visible == y).astype(np.float64)
        column, status = cg(system, source, rtol=1e-6, atol=0., maxiter=iterations)
        if status < 0 or not np.isfinite(column).all():
            raise ArithmeticError('Label propagation failed')
        residuals.append(float(np.linalg.norm(system @ column-source)/np.linalg.norm(source)))
        z[:, y] = np.maximum(column, 0)
    mass = z.sum(axis=1, keepdims=True)
    # A component without seeds has no class evidence. Give it zero loss and no class vote.
    assigned = (mass[:, 0] > 0) | known
    prob = np.divide(z, mass, out=np.full_like(z, .5), where=mass > 0)
    confidence = np.clip(1 + xlogy(prob, prob).sum(axis=1)/np.log(2), 0, 1)
    if confidence.max() > 0:
        confidence /= confidence.max()
    confidence[known] = 1
    target = np.where(known, visible, prob.argmax(axis=1))
    counts = np.bincount(target[assigned], minlength=2)
    class_weight = 1. / counts
    class_weight /= class_weight.mean()
    weights = confidence * class_weight[target]
    pseudo = np.bincount(target[assigned & ~known], minlength=2)
    info = dict(nodes=len(visible), edges=int(graph.nnz), labeled=int(known.sum()),
                pseudo_negative=int(pseudo[0]), pseudo_positive=int(pseudo[1]),
                unreachable=int((~assigned).sum()), mean_confidence=float(confidence[~known].mean()),
                class_weights=class_weight.tolist(), cg_relative_residual=residuals)
    return target, weights, info
