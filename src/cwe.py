from collections import Counter

import torch
from torch.nn import functional as F
from transformers import RobertaForSequenceClassification


def type_supervision(rows, labeled, minimum_support):
    counts = Counter(cwe for i, label in labeled.items() if label for cwe in rows[i].cwes)
    heads = sorted(cwe for cwe, count in counts.items() if count >= minimum_support)
    named = set(heads)
    if counts.keys() - named:
        heads.append('Other')
    if not heads:
        raise ValueError('No known CWE was observed among labeled positives')
    targets = {}
    for i, label in labeled.items():
        if not label:
            targets[i] = [0] * len(heads)
            continue
        known = set(rows[i].cwes)
        if known - named:
            known.add('Other')
        targets[i] = [1 if head in known else -1 for head in heads]
    return heads, counts, targets


class CWEClassifier(RobertaForSequenceClassification):
    """Share the CodeBERT encoder and classifier features across type heads."""

    def __init__(self, config, cwe_specific=None, cwe_weight=None):
        super().__init__(config)
        if cwe_specific is not None:
            config.cwe_specific = cwe_specific
        if cwe_weight is not None:
            config.cwe_weight = cwe_weight

    def forward(self, labels=None, cwe_targets=None, **kwargs):
        result = super().forward(**kwargs)
        if self.config.cwe_specific:
            type_logits = result.logits
            score = type_logits.amax(dim=-1)
            result.logits = torch.stack((torch.zeros_like(score), score), dim=-1)
        else:
            type_logits = result.logits[:, 2:]
            result.logits = result.logits[:, :2]
        if labels is not None:
            with torch.autocast(result.logits.device.type, enabled=False):
                logits = result.logits.float()
                binary = F.binary_cross_entropy_with_logits(logits[:, 1] - logits[:, 0], labels.float())
                annotated = cwe_targets == 1
                benign = cwe_targets == 0
                pos = (F.softplus(-type_logits.float()) * annotated).sum() / annotated.sum().clamp_min(1)
                neg = (F.softplus(type_logits.float()) * benign).sum() / benign.sum().clamp_min(1)
                active = annotated.any().float() + benign.any().float()
                result.loss = binary + self.config.cwe_weight * (pos + neg) / active.clamp_min(1)
        return result
