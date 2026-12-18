"""Group risk estimation and joint logit calibration from fold-excluded predictions."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def risk_boundaries(scores, groups):
    """Use boundaries between distinct scores nearest the desired group sizes."""
    values, counts = np.unique(scores, return_counts=True)
    if len(values) < groups:
        raise ValueError(f'Need {groups} distinct teacher scores, got {len(values)}')
    cumulative = counts.cumsum()[:-1]
    boundaries = []
    lower = 0
    for i in range(1, groups):
        upper = len(values) - groups + i
        closest = lower + np.abs(cumulative[lower:upper] - i * len(scores) / groups).argmin()
        boundaries.append(float((np.float64(values[closest]) + values[closest + 1]) / 2))
        lower = closest + 1
    return boundaries


def group_ids(scores, boundaries):
    return np.searchsorted(boundaries, scores, side='right')


def group_risk(scores, heldout_scores, labels, groups):
    boundaries = risk_boundaries(scores, groups)
    selected = group_ids(scores, boundaries)
    heldout = group_ids(heldout_scores, boundaries)
    n = np.bincount(selected, minlength=groups)
    mean = np.bincount(selected, weights=scores, minlength=groups) / n
    support = np.bincount(heldout, minlength=groups)
    error_sum = np.bincount(heldout, weights=labels - heldout_scores, minlength=groups)
    errors = np.divide(error_sum, support, out=np.zeros(groups), where=support > 0)
    raw = mean + errors
    return dict(boundaries=boundaries, count=n.tolist(), support=support.tolist(), teacher_mean=mean.tolist(),
                error=[float(e) if size else None for e, size in zip(errors, support, strict=True)],
                raw_target=raw.tolist(), target=raw.clip(0, 1).tolist())


def objective(logits, assignments, counts, targets, weights, delta):
    shift = np.sum([delta[i, group] for i, group in enumerate(assignments)], axis=0)
    calibrated = logits + shift
    p = expit(calibrated)
    means = np.stack([np.bincount(group, weights=p, minlength=delta.shape[1]) / n
                      for group, n in zip(assignments, counts, strict=True)])
    gap = means - targets
    kl = np.mean(p * shift - np.logaddexp(0, calibrated) + np.logaddexp(0, logits))
    sample_grad = p * (1 - p) * (
        shift / len(logits) + np.sum([v[group] for v, group in zip(2 * weights * gap / counts, assignments, strict=True)], axis=0))
    gradient = np.stack([np.bincount(group, weights=sample_grad, minlength=delta.shape[1]) for group in assignments])
    return float(kl + (weights * gap**2).sum()), gradient, means, float(kl)


def fit_offsets(logits, assignments, risks):
    logits = np.asarray(logits, dtype=np.float64)
    counts = np.asarray([r['count'] for r in risks])
    targets = np.asarray([r['target'] for r in risks])
    support = np.asarray([r['support'] for r in risks])
    weights = support / support.sum()
    shape = counts.shape
    if (not np.isfinite(logits).all() or np.any(counts == 0)
            or not np.array_equal(counts, [np.bincount(g, minlength=shape[1]) for g in assignments])):
        raise ValueError('Invalid or misaligned logit calibration groups')

    def loss(flat):
        value, gradient, _, _ = objective(logits, assignments, counts, targets, weights, flat.reshape(shape))
        return value, gradient.ravel()

    zero = np.zeros(shape)
    before, _, initial_means, _ = objective(logits, assignments, counts, targets, weights, zero)
    result = minimize(loss, zero.ravel(), jac=True, method='L-BFGS-B',
                      options={'maxiter': 200, 'ftol': 1e-13, 'gtol': 1e-8})
    if not result.success or not np.isfinite(result.x).all() or result.fun > before + 1e-12:
        raise ValueError(f'Logit calibration failed: {result.message}')
    delta = result.x.reshape(shape)
    after, _, means, kl = objective(logits, assignments, counts, targets, weights, delta)
    return delta.tolist(), dict(updates=result.nit, objective_before=before, objective_after=after, kl=kl,
                                p_before=initial_means.tolist(), p_after=means.tolist(), weights=weights.tolist())


def calibrated_probability(logits, scores, boundaries, offsets):
    shift = sum(np.asarray(delta)[group_ids(scores[name], bins)]
                for (name, bins), delta in zip(boundaries.items(), offsets, strict=True))
    return expit(logits + shift)
