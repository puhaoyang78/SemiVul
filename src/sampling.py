"""Epoch plans shared by preflight, training and result verification."""
from math import ceil

import numpy as np


def cycles(ids, count, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(ids) for _ in range(ceil(count/len(ids)))])[:count]


def covered_cycles(ids, draws, epochs, seed):
    """Keep a continuous no-replacement stream, including across padded epoch ends."""
    if not len(ids) or draws < len(ids):
        raise ValueError('Cannot cover an empty or oversized class')
    rng = np.random.default_rng(seed)
    order = rng.permutation(ids)
    cursor = 0
    result = np.empty((epochs, draws), dtype=np.int64)
    for row in result:
        # Finish the current cycle. In the next cycle visit the missing IDs first,
        # so that the first len(ids) draws of this epoch are also a permutation.
        n = len(ids)-cursor
        row[:n] = order[cursor:]
        order = np.concatenate((rng.permutation(order[:cursor]), rng.permutation(order[cursor:])))
        while n+len(ids) <= draws:
            row[n:n+len(ids)] = order
            n += len(ids)
            order = rng.permutation(ids)
        cursor = draws-n
        row[n:] = order[:cursor]
    return result


def balanced(positive, negative, per_class, epochs, seed, pool=None):
    steps = ceil(max(len(positive),len(negative))/per_class)
    draws = steps*per_class
    groups = [covered_cycles(ids,draws,epochs,seed+i).reshape(epochs,steps,per_class)
              for i,ids in enumerate((positive,negative))]
    if pool is not None:
        groups.append(cycles(pool,epochs*2*draws,seed+2).reshape(epochs,steps,2*per_class))
    batches = np.concatenate(groups,axis=2)
    records = []
    for epoch, batch in enumerate(batches,1):
        p,n = (len(np.unique(group[epoch-1])) for group in groups[:2])
        if (p,n) != (len(positive),len(negative)):
            raise ValueError(f'Incomplete labeled coverage at epoch {epoch}')
        records.append(dict(epoch=epoch, updates=steps, positive=p, negative=n,
                            draws_per_class=draws, majority_padding=draws-max(p,n),
                            covered=p+n, coverage=(p+n)/(len(positive)+len(negative))))
    return batches, records


def pnu_batches(labels, pool, seed):
    positive = sorted(i for i,y in labels.items() if y==1)
    negative = sorted(i for i,y in labels.items() if y==0)
    if not pool or labels.keys() & set(pool):
        raise ValueError('Expected a nonempty disjoint unlabeled pool')
    return balanced(positive,negative,8,4,seed,sorted(pool))
