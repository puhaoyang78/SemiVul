import numpy as np
from sklearn.metrics import auc, confusion_matrix, f1_score, matthews_corrcoef, precision_recall_curve
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, roc_curve


CLASSIFICATION_METRICS = ('mcc', 'f1', 'precision', 'recall', 'roc_auc', 'pr_auc')
FPR_BPS = (10, 50, 100, 500)
REVIEW_BUDGETS = (50, 100, 200)


def validation_threshold(labels, scores, *, maximize_f1=False):
    order = np.argsort(-scores, kind='stable')
    sorted_scores = scores[order]
    ends = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
    tp = np.cumsum(np.asarray(labels)[order])[ends].astype(float)
    fp = ends + 1 - tp
    positives = sum(labels)
    negatives = len(labels) - positives
    fn, tn = positives - tp, negatives - fp
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(tp * tn - fp * fn, denominator, out=np.zeros_like(tp), where=denominator > 0)
    objective = 2*tp/(2*tp+fp+fn) if maximize_f1 else mcc
    best = np.flatnonzero(objective == objective.max())
    return float(sorted_scores[ends[min(best, key=lambda i: abs(sorted_scores[ends[i]] - 0.5))]])


def label_metrics(labels, predicted):
    return {'accuracy': accuracy_score(labels, predicted), 'mcc': matthews_corrcoef(labels, predicted),
            'f1': f1_score(labels, predicted, zero_division=0),
            'precision': precision_score(labels, predicted, zero_division=0),
            'recall': recall_score(labels, predicted, zero_division=0),
            'confusion_matrix': confusion_matrix(labels, predicted, labels=[0, 1]).tolist()}


def evaluate(labels, scores, threshold):
    precision, recall, _ = precision_recall_curve(labels, scores)
    return {**label_metrics(labels, scores >= threshold), 'pr_auc': auc(recall, precision),
            'roc_auc': roc_auc_score(labels, scores)}


def evaluate_fixed(labels, scores, threshold, low_threshold):
    result = evaluate(labels, scores, threshold)
    truth = np.asarray(labels, dtype=bool)
    low = scores >= low_threshold
    result['recall_at_1pct_fpr'] = float(low[truth].mean())
    result['fpr_at_1pct_fpr'] = float(low[~truth].mean())
    return result


def fpr_threshold(labels, scores, basis_points):
    negative = np.sort(scores[np.asarray(labels) == 0])[::-1]
    allowed = len(negative) * basis_points // 10000
    return float(np.nextafter(negative[allowed], np.inf))


def evaluate_splits(valid_labels, valid_scores, test_labels, test_scores):
    threshold = validation_threshold(valid_labels, valid_scores)
    low_threshold = fpr_threshold(valid_labels, valid_scores, 100)
    return {'threshold': threshold, 'low_fpr_threshold': low_threshold,
            'valid': evaluate_fixed(valid_labels, valid_scores, threshold, low_threshold),
            'test': evaluate_fixed(test_labels, test_scores, threshold, low_threshold)}


def evaluate_valid_test(rows, valid, test, probabilities):
    return evaluate_splits([rows[i].label for i in valid], probabilities[:len(valid)],
                           [rows[i].label for i in test], probabilities[len(valid):])


def budgeted_ranking(labels, scores):
    labels = np.asarray(labels, dtype=bool)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    fp_counts = np.rint(fpr * negatives).astype(int)
    metrics = {}
    for bps in FPR_BPS:
        limit = bps / 10000
        i = np.searchsorted(fp_counts, negatives * bps // 10000, side='right') - 1
        metrics[f'roc_recall_{bps}bp'] = tpr[i]
        if bps in (100, 500):
            end_recall = np.interp(limit, fpr[i:i + 2], tpr[i:i + 2])
            metrics[f'partial_auc_{bps}bp'] = np.trapezoid(np.r_[tpr[:i + 1], end_recall], np.r_[fpr[:i + 1], limit])
    ranked = np.sort(scores)[::-1]
    for k in REVIEW_BUDGETS:
        boundary = ranked[min(k, len(scores)) - 1]
        above, tied = scores > boundary, scores == boundary
        slots = min(k, len(scores)) - above.sum()
        expected_tp = (above & labels).sum() + slots * (tied & labels).sum() / tied.sum()
        metrics[f'top_{k}_recall'] = expected_tp / positives
    return metrics


def measures(labels, scores, threshold):
    y = np.asarray(labels)
    p = np.asarray(scores, dtype=np.float64)
    if p.shape != y.shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid probabilities')
    result = evaluate(y, p, threshold)
    rank = budgeted_ranking(y, p)
    tn, fp, fn, tp = np.ravel(result['confusion_matrix']).tolist()
    return dict(n=len(y), positives=int(y.sum()), threshold=threshold,
                **{k: float(result[k]) for k in CLASSIFICATION_METRICS},
                hits_100=float(rank['top_100_recall'] * y.sum()),
                recall_fpr_1pct=float(rank['roc_recall_100bp']),
                tn=tn, fp=fp, fn=fn, tp=tp, predicted_positive_rate=float((p >= threshold).mean()))
