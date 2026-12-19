"""Fold-excluded regions, relative pairs and mini-batch ranking risk estimates."""

import numpy as np
import torch
from torch.nn import functional as F

from src.crossfit_calibration import group_ids, risk_boundaries
from src.pnu import bce_risks

GROUPS = 5
RELATIVE = ('cfrst', 'cfrst_shuffled')
LOCAL = ('cflr', 'local_pu', 'local_pn')


def regions(q_l, q_u, labels, cls_l, cls_u):
    edges = risk_boundaries(q_l, GROUPS)
    left, pool = group_ids(q_l, edges), group_ids(q_u, edges)
    reference = F.normalize(cls_l.double(), dim=1)
    relative = np.full(len(pool), np.nan)
    groups = []
    for g in range(GROUPS):
        p, n = (np.flatnonzero((left == g) & (labels == y)) for y in (1, 0))
        ids = np.flatnonzero(pool == g)
        groups.append(dict(group=g, positive=len(p), negative=len(n), unlabeled=len(ids),
                           prior=len(p)/(len(p)+len(n)), direction='PU' if len(p)<=len(n) else 'UN'))
        if not len(p) or not len(n):
            continue
        centers = torch.stack([reference[ix].mean(0) for ix in (p, n)])
        if (centers.norm(dim=1) == 0).any():
            continue
        cp, cn = F.normalize(centers, dim=1)
        for start in range(0, len(ids), 4096):
            batch = ids[start:start+4096]
            z = F.normalize(cls_u[batch].double(), dim=1)
            relative[batch] = (z @ (cp-cn)).numpy()
    return left, pool, relative, dict(boundaries=edges, groups=groups)


def relative_pairs(groups, scores, teacher, shuffle_seed=None):
    # Keep the two branch measurements together during the within-cell permutation.
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    pairs = []
    counts = dict(adjacent=0, teacher_ties=0, missing_centers=0, relative_ties=0, candidates=0, conflicts=0)
    for cell in np.unique(groups[0]*GROUPS+groups[1]):
        ids = np.flatnonzero(groups[0]*GROUPS+groups[1] == cell)
        ids = ids[np.argsort(teacher[ids], kind='stable')]
        a, b = ids[:-1], ids[1:]
        delta = np.diff(scores[:, ids if rng is None else rng.permutation(ids)], axis=1)
        distinct = teacher[a] != teacher[b]
        finite = np.isfinite(delta).all(0)
        nonzero = (delta != 0).all(0)
        candidates = distinct & finite & nonzero
        keep = candidates & ((delta[0] > 0) == (delta[1] > 0))
        reverse = delta[0] < 0
        counts['adjacent'] += len(a)
        for key, mask in [('teacher_ties', ~distinct), ('missing_centers', distinct & ~finite),
                          ('relative_ties', distinct & finite & ~nonzero), ('candidates', candidates),
                          ('conflicts', keep & reverse)]:
            counts[key] += int(mask.sum())
        pairs.append(np.column_stack([np.where(reverse, a, b), np.where(reverse, b, a)])[keep])
    pairs = np.concatenate(pairs)
    counts.update(relations=len(pairs), distinct_u=len(np.unique(pairs)))
    for key, num, den in [('candidate_coverage', 'candidates', 'adjacent'), ('agreement', 'relations', 'candidates'),
                          ('conflict_rate', 'conflicts', 'relations')]:
        counts[key] = counts[num]/counts[den] if counts[den] else None
    return pairs, counts


def rank_weights(arm, labeled, pool, group_l, group_u, labels):
    """Weights for cross products of the common stratified L draws and uniform U draws.

    Each L reference of class y has expected multiplicity b_y / N_y.
    Each U draw already samples regions in proportion to their U mass.
    Unsupported regions contribute zero, without rescaling other regions.
    """
    each = labeled.shape[1] // 2
    positives = int(labels.sum())
    negatives = len(labels)-positives
    if arm == 'local_pn':
        weight = np.zeros((len(labeled), each, each), dtype=np.float32)
    else:
        weight = np.zeros((*labeled.shape, pool.shape[1]), dtype=np.float32)
    offset = np.zeros(len(labeled))
    coverage = []
    for gl, gu in zip(group_l, group_u, strict=True):
        lg, ug = gl[labeled], gu[pool]
        mass = 0.
        for g in range(GROUPS):
            p = int(labels[gl == g].sum())
            n = int((gl == g).sum()) - p
            if not p or not n:
                continue
            fraction = float((gu == g).mean())
            mass += fraction
            if arm == 'local_pn':
                both = (lg[:, :each, None] == g) & (lg[:, None, each:] == g)
                weight += both * (.5*fraction*positives*negatives/(each**2*p*n))
                continue
            pu = arm == 'local_pu' or p <= n
            ref = slice(0, each) if pu else slice(each, 2*each)
            same = (p if pu else n)/(p+n)
            scale = (positives/p if pu else negatives/n) / each
            # R_PN = (R_PU - pi/2)/(1-pi), or (R_UN - (1-pi)/2)/pi.
            coeff = .5 / ((1-same)*pool.shape[1])
            match = (lg[:, ref, None] == g) & (ug[:, None, :] == g)
            weight[:, ref] += match * (coeff*scale)
            offset += (ug == g).sum(1) * (coeff*same/2)
        coverage.append(mass)
    return weight, offset.astype(np.float32), coverage


def objective(arm, s, prior, weight=None, offset=None):
    p, n, u = s[:8], s[8:16], s[16:]
    risks = bce_risks(p, n, u if arm == 'pnu' else u[:0], prior)
    pn = risks['pn']
    if arm == 'pn':
        return pn, pn.detach()*0
    if arm == 'pnu':
        return .5*(pn+risks['nnnu']), risks['nnnu']
    if arm == 'ssl':
        aux = F.binary_cross_entropy_with_logits(u, weight)
    elif arm in RELATIVE:
        aux = F.softplus(u[1::2]-u[::2]).mean()
    elif arm == 'local_pn':
        aux = ((n[None, :]-p[:, None]).sigmoid()*weight).sum()
    elif arm == 'global_pu':
        aux = ((u[None, :]-p[:, None]).sigmoid().mean()-prior/2)/(1-prior)
    else:
        if arm not in LOCAL:
            raise ValueError(arm)
        diff = torch.cat((u[None, :]-p[:, None], n[:, None]-u[None, :]))
        aux = (diff.sigmoid()*weight).sum()-offset
    return pn+.5*aux, aux
