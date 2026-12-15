"""Line-level dependency prediction and propagation from CodeBERT states."""
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F
from transformers import RobertaForMaskedLM, RobertaForSequenceClassification
from transformers.modeling_outputs import SequenceClassifierOutput


def pool_lines(states, line_ids):
    width = max(1, int(line_ids.max()) + 1)
    index = line_ids.clamp_min(0)
    active = line_ids >= 0
    counts = states.new_zeros((len(states), width)).scatter_add_(1, index, active.to(states.dtype))
    sums = states.new_zeros((len(states), width, states.shape[-1]))
    sums.scatter_add_(1, index.unsqueeze(-1).expand_as(states), states * active.unsqueeze(-1))
    return sums / counts.clamp_min(1).unsqueeze(-1), counts > 0


def propagate(adjacency, state):
    for _ in range(3):
        state = torch.maximum(state, (adjacency * state.unsqueeze(-2)).amax(dim=-1))
        yield state


class Dependence(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.query = nn.Linear(hidden, 128)
        self.key = nn.Linear(hidden, 128)

    def forward(self, lines, live):
        # Rows are destinations, columns are sources.
        logits = (self.query(lines) @ self.key(lines).transpose(-2, -1)).float() / sqrt(128)
        valid = live.unsqueeze(-1) & live.unsqueeze(-2)
        valid &= ~torch.eye(lines.shape[1], dtype=torch.bool, device=lines.device)
        return logits, valid


def selected_mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


def supervision_loss(logits, valid, direct, seeds):
    # Keep the seed's outgoing edges, exclude the seed as a destination.
    valid = valid & ~seeds.bool().unsqueeze(-1)
    edge_loss = selected_mean(F.binary_cross_entropy_with_logits(logits, direct, reduction='none'), valid)
    predicted = propagate(logits.sigmoid() * valid, seeds)
    reference = propagate(direct * valid, seeds)
    reachable = valid.any(dim=-1) & seeds.bool().any(dim=-1, keepdim=True)
    reach_loss = torch.stack([
        selected_mean(F.binary_cross_entropy(p, y, reduction='none'), reachable)
        for p, y in zip(predicted, reference, strict=True)
    ]).mean()
    return edge_loss, reach_loss


class LPDPForMLM(RobertaForMaskedLM):
    def __init__(self, config):
        super().__init__(config)
        self.lpdp = Dependence(config.hidden_size)
        self.lpdp.apply(self._init_weights)


class LPDPForClassification(RobertaForSequenceClassification):
    def __init__(self, config):
        super().__init__(config)
        self.lpdp = Dependence(config.hidden_size)
        self.line_query = nn.Linear(config.hidden_size, config.hidden_size)
        self.classifier = nn.Linear(2 * config.hidden_size, config.num_labels)
        for layer in (self.lpdp, self.line_query, self.classifier):
            layer.apply(self._init_weights)

    def forward(self, input_ids, attention_mask, line_ids):
        states = self.roberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        cls = states[:, 0]
        lines, live = pool_lines(states, line_ids)
        logits, valid = self.lpdp(lines, live)
        score = (lines * self.line_query(cls).unsqueeze(1)).sum(-1).float() / sqrt(cls.shape[-1])
        seed = score.masked_fill(~live, -1.e4).softmax(dim=-1) * live
        trajectories = list(propagate(logits.sigmoid() * valid, seed))
        weight = trajectories[-1]
        pooled = (lines.float() * weight.unsqueeze(-1)).sum(dim=1) / weight.sum(dim=-1, keepdim=True).clamp_min(1.e-6)
        return SequenceClassifierOutput(logits=self.classifier(torch.cat((cls, pooled.to(cls.dtype)), dim=-1)))
