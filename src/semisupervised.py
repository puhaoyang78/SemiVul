"""Core operations for the PILOT and SSVD text baselines."""

import numpy as np
import torch
from math import ceil
from torch import nn
from torch.nn import functional as F
from transformers import RobertaForSequenceClassification
from transformers.modeling_outputs import SequenceClassifierOutput

from baselines.SSVD.LineVul_SSVD.RobertaModel import RobertaForClassification
from baselines.SSVD.LineVul_SSVD.sampler import AugmentedDataSelector, get_IG_acquisition
from baselines.SSVD.nrce import NRCE
from src.model import batches, optimize, supervised_contrastive_loss


class PilotModel(RobertaForSequenceClassification):
    """Official PILOT head using the first and last contextual CLS vectors."""

    def __init__(self, config, pilot_mixed=None):
        super().__init__(config)
        config.pilot_mixed = getattr(config, 'pilot_mixed', False) if pilot_mixed is None else pilot_mixed
        self.classifier = nn.Linear(config.hidden_size, 1)
        self._init_weights(self.classifier)
        if config.pilot_mixed:
            self.contrast_mix = nn.Parameter(torch.tensor(0.5))
        if pilot_mixed:
            config.pilot_contrast_initial = 0.5

    def _init_weights(self, module):
        super()._init_weights(module)
        # Loading CodeBERT materializes newly added parameters after __init__.
        if module is self and hasattr(self, 'contrast_mix'):
            nn.init.constant_(self.contrast_mix, 0.5)

    def forward(self, input_ids, attention_mask=None, labels=None, output_hidden_states=False):
        output = self.roberta(input_ids, attention_mask=attention_mask, output_hidden_states=True)
        vectors = output.hidden_states[1][:, 0] + output.hidden_states[-1][:, 0]
        positive = self.classifier(vectors).squeeze(-1).float()
        logits = torch.stack((torch.zeros_like(positive), positive), dim=1)
        loss = None
        if labels is not None:
            loss = F.binary_cross_entropy_with_logits(positive, labels.float())
            if self.config.pilot_mixed:
                with torch.autocast(positive.device.type, enabled=False):
                    norm = F.normalize(vectors.float(), dim=-1)
                    sim = norm @ norm.T / 0.1
                    different = labels[:, None] != labels
                    pos = ~different & ~torch.eye(len(labels), dtype=torch.bool, device=labels.device)
                    # Each NT-Xent pair has its own denominator with all negatives.
                    log_neg = torch.logsumexp(sim.masked_fill(~different, -1e4), 1)
                    ntxent = torch.logaddexp(sim, log_neg[:, None]) - sim
                    ntxent = ntxent.masked_fill(~pos, 0).sum() / pos.sum().clamp_min(1)
                    supcon = supervised_contrastive_loss(vectors, labels, 0.1)
                    loss = loss + (1 - self.contrast_mix) * ntxent + self.contrast_mix * supcon
        return SequenceClassifierOutput(loss=loss, logits=logits,
                                        hidden_states=(vectors,) if output_hidden_states else None)


class SSVDModel(RobertaForClassification):
    """Expose the released LineVul head to SemiVul's shared trainer and scorer."""

    def __init__(self, config):
        config.hidden_dropout_prob = config.attention_probs_dropout_prob = 0.3
        config.classifier_dropout = 0.5
        super().__init__(config, output_hidden_states=True, output_attentions=False)

    def forward(self, input_ids, attention_mask=None, labels=None, output_hidden_states=False):
        output = super().forward(input_ids, attention_mask=attention_mask)
        logits = output['logits']
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits,
                                        hidden_states=(output['hidden_state'],) if output_hidden_states else None)


@torch.inference_mode()
def pilot_distances(model, tokenizer, inputs, anchors, pool, batch_size, device, bf16):
    model.eval()
    vectors = {}
    for ids, batch in batches(tokenizer, inputs, anchors + pool, batch_size, device):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            cls = model(**batch, output_hidden_states=True).hidden_states[0]
        vectors.update(zip(ids, cls.float().cpu().numpy(), strict=True))
    positive = torch.from_numpy(np.stack([vectors.pop(i) for i in anchors])).to(device)
    k = max(1, round(0.30 * len(positive)))
    mean_distances, sum_distances = [], []
    for start in range(0, len(pool), 256):
        query = torch.from_numpy(np.stack([vectors.pop(i) for i in pool[start:start + 256]])).to(device)
        distance, indices = torch.cdist(query, positive).topk(k, largest=False, sorted=False)
        memberships = torch.zeros((len(query), len(positive)), device=device)
        memberships.scatter_(1, indices, 1 / k)
        centroid = memberships @ positive
        sum_distances.append(distance.sum(1).cpu().numpy())
        mean_distances.append((query - centroid).abs().sum(1).cpu().numpy())
    return np.concatenate(sum_distances), np.concatenate(mean_distances)


@torch.inference_mode()
def ssvd_mc(model, tokenizer, inputs, pool, batch_size, device, bf16, passes):
    model.train()
    position = {i: j for j, i in enumerate(pool)}
    draws = np.empty((passes, len(pool), 2), dtype=np.float32)
    for ids, batch in batches(tokenizer, inputs, pool, batch_size, device):
        col = [position[i] for i in ids]
        for i in range(passes):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                logits = model(**batch).logits
            draws[i, col] = logits.float().softmax(-1).cpu().numpy()
    prediction = (draws.argmax(axis=2).sum(axis=0) > passes / 2).astype(np.int8)
    return prediction, draws[:, :, 1].mean(0), draws


def ssvd_select(draws, prediction, pool, finished):
    """Use the released class-conditional information gain sampler."""
    sampler = AugmentedDataSelector(None, 0.25, len(pool), 1, sampling_scheme='IG_class')
    sampler.finished_ids = np.asarray(sorted(finished), dtype=np.int64)
    eligible = ~np.isin(pool, sampler.finished_ids)
    if not np.any(eligible & (prediction == 0)) or not np.any(eligible & (prediction == 1)):
        return np.empty(0, dtype=np.int64), get_IG_acquisition(draws)
    chosen, information_gain = sampler._IG_sampling(draws, prediction, np.asarray(pool))
    return chosen, information_gain


def ssvd_triplet(vectors, targets, real, variance):
    # Vectorized MetricLoss.SSVD_trp from the release. Each masked sum is
    # divided by the batch size, as in the released loss.
    size = len(targets)
    squared = (vectors[:, None] - vectors).square().mean(-1)
    same = targets[:, None] == targets
    mismatch = (1 - squared.clamp_min(1e-20).sqrt()).clamp_min(0).square()
    from_real = real[None, :]
    real_distance = ((squared * same + mismatch * ~same) * from_real).sum(1) / size
    reliable = -0.1 * (variance + 1e-10).log()
    real_distance = real_distance * torch.where(real, 1., reliable)
    pseudo_distance = []
    for mask, distance in ((same & ~from_real, squared), (~same & ~from_real, mismatch)):
        group_variance = (mask * variance).sum(1) / mask.sum(1).clamp_min(1)
        weight = -0.1 * ((group_variance + variance) / 2 + 1e-10).log()
        pseudo_distance.append((mask * distance).sum(1) * weight / size)
    labeled_match = (squared * (same & from_real)).sum(1) / size * reliable
    extra = torch.where(real, pseudo_distance[0], labeled_match)
    return (torch.where(real, 0.3, 0.7) * real_distance
            + torch.where(real, 0.7, 0.3) * (pseudo_distance[0] + pseudo_distance[1]) + 0.1 * extra).sum()


def train_ssvd(model, tokenizer, inputs, real, pseudo, config, device, name):
    """Run NRCE plus the noise-robust triplet student objective."""
    rng = np.random.default_rng(config['seed'])
    labeled = list(real)
    pseudo_ids, pseudo_y, pseudo_var = map(np.asarray, zip(*pseudo, strict=True))
    # Both sampled classes are expected by the release's class-balanced NRCE.
    counts = np.bincount(pseudo_y, minlength=2).clip(min=1)
    real_size, pseudo_size = 6, 26
    batches_per_epoch = ceil(len(pseudo_ids) / pseudo_size)
    epochs = ceil(config['steps'] / batches_per_epoch)

    def loader():
        for _ in range(epochs):
            order = rng.permutation(len(pseudo_ids))
            for start in range(0, len(order), pseudo_size):
                trusted = rng.choice(labeled, size=real_size, replace=False).tolist()
                picked = order[start:start + pseudo_size]
                ids = trusted + pseudo_ids[picked].tolist()
                batch = tokenizer.pad({'input_ids': [inputs[i] for i in ids]}, padding=True, pad_to_multiple_of=8,
                                      return_tensors='pt').to(device)
                targets = torch.as_tensor([real[i] for i in trusted] + pseudo_y[picked].tolist(), device=device)
                variance = torch.as_tensor(np.r_[np.zeros(real_size), pseudo_var[picked]], device=device).float()
                yield batch, targets, variance

    def objective(model, data):
        batch, targets, variance = data
        result = model(**batch, output_hidden_states=True)
        vectors = result.hidden_states[0]
        with torch.autocast(device.type, enabled=False):
            logits = result.logits.float()
            selected = targets[real_size:]
            classification = NRCE(logits[real_size:], selected, 0.9999, counts, 0.1)
            classification += 0.1 * F.cross_entropy(logits[:real_size], targets[:real_size])
            contrast = ssvd_triplet(vectors.float(), targets, torch.arange(len(targets), device=device) < real_size,
                                    variance)
            return classification + 0.75 * contrast

    torch.manual_seed(config['seed'])
    model = optimize(model, loader(), objective,
                     {**config, 'steps': epochs * batches_per_epoch, 'accumulation_steps': batches_per_epoch,
                      'learning_rate': 5e-5, 'weight_decay': 1e-8, 'constant_lr': True, 'clip_grad': False},
                     device, name)
    return model, epochs
