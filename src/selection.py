from collections import Counter
from random import Random

import numpy as np


def confidence_selection(probabilities, threshold, cap):
    prediction = probabilities >= .5
    confidence = np.maximum(probabilities, 1 - probabilities)
    eligible = np.flatnonzero(confidence >= threshold)
    selected = eligible[np.argsort(-confidence[eligible], kind='stable')[:cap]]
    return prediction, confidence, selected


def select_pseudo_labels(predictions, quotas, seed, *, confidence=False):
    """Select using only teacher probabilities and pseudo-labels, by predicted class."""
    selected = {}
    for label, quota in sorted(quotas.items()):
        indices = [i for i, (predicted, _) in predictions.items() if predicted == label]
        Random(seed + label).shuffle(indices)
        if confidence:
            indices.sort(key=lambda i: predictions[i][1], reverse=True)
        if len(indices) < quota:
            raise ValueError(f"Predicted class {label}: {len(indices)} available, {quota} required")
        selected.update(dict.fromkeys(indices[:quota], label))
    return selected


def select_oracles(predictions, rows, initial, quotas, seed):
    correct = {i: prediction for i, prediction in predictions.items() if rows[i].label == prediction[0]}
    oracle_correct = select_pseudo_labels(correct, quotas, seed)
    oracle_diverse = {i: label for i, label in oracle_correct.items() if label == 0}
    coverage = Counter(cwe for i, label in initial.items() if label == 1 for cwe in rows[i].cwes)
    remaining = [i for i, (label, _) in correct.items() if label == 1]
    Random(seed + 1).shuffle(remaining)

    for _ in range(quotas[1]):
        # The shuffled order breaks ties. Recompute after each addition so the
        # sampler continues to favor initially scarce and newly covered CWEs.
        def priority(i):
            counts = [coverage[cwe] for cwe in rows[i].cwes]
            return sum(count == 0 for count in counts), max((1 / (1 + count) for count in counts), default=0)

        i = max(remaining, key=priority)
        remaining.remove(i)
        oracle_diverse[i] = 1
        coverage.update(rows[i].cwes)
    return oracle_correct, oracle_diverse
