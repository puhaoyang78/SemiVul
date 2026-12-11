from collections import Counter, defaultdict

import numpy as np
from sklearn.metrics import auc, confusion_matrix, f1_score, matthews_corrcoef, precision_recall_curve
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, roc_curve


CLASSIFICATION_METRICS = ('mcc', 'f1', 'precision', 'recall', 'roc_auc', 'pr_auc')
METRICS = ('mcc', 'f1', 'precision', 'recall', 'pr_auc')
CWE_GROUPS = ('unseen', 'sparse', 'frequent', 'unknown')
FPR_BPS = (10, 50, 100, 500)
REVIEW_BUDGETS = (50, 100, 200)


def validation_threshold(labels, scores):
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
    best = np.flatnonzero(mcc == mcc.max())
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


def operating_point(labels, scores, threshold):
    truth = np.asarray(labels, dtype=bool)
    predicted = scores >= threshold
    return {'fpr': float(predicted[~truth].mean()), 'recall': float(predicted[truth].mean()),
            'alert_rate': float(predicted.mean())}


def cwe_group(row, initial_cwes):
    if not row.cwes:
        return 'unknown'
    count = min(initial_cwes[cwe] for cwe in row.cwes)
    if count == 0:
        return 'unseen'
    return 'sparse' if count <= 2 else 'frequent'


def coverage(rows, positive_ids, initial_cwes):
    counts = Counter(cwe for i in positive_ids for cwe in rows[i].cwes)
    groups = Counter(cwe_group(rows[i], initial_cwes) for i in positive_ids)
    return {'known_positives': len(positive_ids) - groups['unknown'], 'unknown_positives': groups['unknown'],
            'cwe_counts': dict(sorted(counts.items())), 'distinct_cwes': len(counts),
            'new_cwes': sorted(counts.keys() - initial_cwes.keys()),
            'positive_groups': {name: groups[name] for name in CWE_GROUPS}}


def pseudo_summary(rows, selected, initial_cwes):
    by_label = defaultdict(list)
    for i, label in selected.items():
        by_label[label].append(i)
    correct = {label: sum(rows[i].label == label for i in by_label[label]) for label in (0, 1)}
    true_positive_ids = [i for i in by_label[1] if rows[i].label == 1]
    return {'samples': len(selected), 'accuracy': sum(correct.values()) / len(selected),
            'by_predicted_class': {label: {'samples': len(by_label[label]), 'correct': correct[label],
                                            'accuracy': correct[label] / len(by_label[label])} for label in (0, 1)},
            'true_labels': dict(Counter(rows[i].label for i in selected)),
            'correct_pseudo_positive_coverage': coverage(rows, true_positive_ids, initial_cwes)}


def test_cwe_recall(rows, ids, scores, threshold, initial_cwes):
    totals, hits = Counter(), Counter()
    for i, score in zip(ids, scores, strict=True):
        if rows[i].label == 1:
            group = cwe_group(rows[i], initial_cwes)
            totals[group] += 1
            hits[group] += int(score >= threshold)
    return {group: {'positives': totals[group], 'detected': hits[group],
                    'recall': hits[group] / totals[group] if totals[group] else None} for group in CWE_GROUPS}
