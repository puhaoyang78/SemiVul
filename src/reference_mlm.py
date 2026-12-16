"""Shared masked-token recovery with lightweight function references."""
import torch
from torch.nn import functional as F


def aggregate(query, refs, temperature):
    query = F.normalize(query.float(), dim=-1)
    keys = F.normalize(refs.float(), dim=-1)
    score = (query[:, None, :] * keys).sum(-1) * temperature
    return (score.softmax(-1)[..., None] * refs.float()).sum(1)


def recovery_cost(head, states, targets, anchors, functions, context=None, *, accuracy=False):
    """Recover the target tokens and return per-function losses and optional hits."""
    if context is not None:
        states = states + context[anchors].to(states.dtype)
    logits = head(states).float()
    values = F.cross_entropy(logits, targets, reduction='none')
    cost = values.new_zeros(functions)
    cost = cost.index_add(0, anchors, values)
    if accuracy:
        hits = cost.new_zeros(cost.shape).index_add(0, anchors, (logits.argmax(1)==targets).float())
        return cost, hits
    return cost
