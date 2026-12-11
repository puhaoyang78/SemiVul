from collections import Counter, deque


def risk_deciles(scores):
    """Assign equal-frequency bins ordered by (risk, sample ID)."""
    ordered = sorted(scores, key=lambda i: (scores[i], i))
    size, remainder = divmod(len(ordered), 10)
    if size == 0:
        raise ValueError('Risk deciles require at least ten samples')
    bins, boundaries = {}, []
    start = 0
    for band in range(10):
        if band:
            first = ordered[start]
            boundaries.append((scores[first], first))
        end = start + size + (band < remainder)
        bins.update((i, band) for i in ordered[start:end])
        start = end
    return bins, boundaries


def confident_candidates(order, score_batch, threshold, chunk=512):
    for start in range(0, len(order), chunk):
        ids = order[start:start + chunk]
        for scanned, (i, p) in enumerate(zip(ids, score_batch(ids), strict=True), start + 1):
            if max(p, 1 - p) >= threshold:
                yield scanned, i, int(p >= .5), float(p)


def capped_confident(order, score_batch, threshold, cap, chunk=512):
    """Scan a seeded unlabeled order, accepting only sufficiently certain labels."""
    labels, probabilities = {}, {}
    for scanned, i, label, p in confident_candidates(order, score_batch, threshold, chunk):
        labels[i], probabilities[i] = label, p
        if len(labels) == cap:
            return labels, probabilities, scanned
    return labels, probabilities, len(order)


def complementary_confident(order, score_batch, threshold, bins, reviewed, quotas):
    """Select from the least-covered bin with a candidate of an available class."""
    size = Counter(bins.values())
    covered = Counter(bins[i] for i in reviewed)
    remaining = Counter(quotas)
    budget = sum(quotas.values())
    queues = {band: deque() for band in size}
    available = set(size)
    candidates = confident_candidates(order, score_batch, threshold)
    labels, probabilities = {}, {}
    scanned = 0
    while available and len(labels) < budget:
        band = min(available, key=lambda b: (covered[b] / size[b], b))
        queue = queues[band]
        while queue and not remaining[queue[0][1]]:
            queue.popleft()
        if not queue:
            for scanned, i, label, p in candidates:
                if remaining[label]:
                    queues[bins[i]].append((i, label, p))
                    if bins[i] == band:
                        break
            else:
                available.remove(band)
                scanned = len(order)
                continue
        i, label, p = queue.popleft()
        labels[i], probabilities[i] = label, p
        remaining[label] -= 1
        covered[band] += 1
    return labels, probabilities, scanned
