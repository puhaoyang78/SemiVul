import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, RandomSampler
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def tokenize(rows, model_path, max_length):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    inputs = []
    for start in range(0, len(rows), 256):
        inputs.extend(tokenizer([row.code for row in rows[start:start + 256]],
                                max_length=max_length, truncation=True)["input_ids"])
    return tokenizer, inputs


def supervised_contrastive_loss(vectors, labels, temperature):
    normalized = F.normalize(vectors.float(), dim=1)
    similarities = normalized @ normalized.T / temperature
    others = ~torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positives = others & (labels[:, None] == labels)
    per_anchor = positives.sum(dim=1)
    # Anchors with no other example of their class contribute no loss.
    valid = per_anchor > 0
    if len(labels) < 2:
        return similarities.sum() * 0
    log_norm = torch.logsumexp(similarities.masked_fill(~others, -torch.inf), dim=1)
    positive_mean = similarities.masked_fill(~positives, 0).sum(dim=1) / per_anchor.clamp_min(1)
    return ((log_norm - positive_mean) * valid).sum() / valid.sum().clamp_min(1)


def train(model_path, tokenizer, inputs, labels, config, device, run_name, *, checkpoints=None, pseudo_labels=None,
          pseudo_weights=None, model_class=AutoModelForSequenceClassification, model_options=None):
    seed = config['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = model_class.from_pretrained(model_path, num_labels=2, local_files_only=True, **(model_options or {}))
    model.to(device).train()
    ids = sorted(labels)
    if pseudo_labels:
        if labels.keys() & pseudo_labels.keys():
            raise ValueError('Real and pseudo label sets overlap')
        # Equal-size arms use the same sampler positions for real and pseudo data.
        ids.extend(sorted(pseudo_labels))
        labels = labels | pseudo_labels
    if pseudo_weights is not None:
        if (not pseudo_labels or pseudo_weights.keys() != pseudo_labels.keys() or not config.get('binary_bce')
                or any(not np.isfinite(w) or w <= 0 for w in pseudo_weights.values())):
            raise ValueError('Positive finite weights are required for exactly the BCE pseudo-labels')
    generator = torch.Generator().manual_seed(seed)
    steps = config['steps']
    batch_size = config['batch_size']
    sampler = RandomSampler(ids, num_samples=steps * batch_size, generator=generator)

    def collate(indices):
        batch = tokenizer.pad({'input_ids': [inputs[i] for i in indices]},
                              padding=True, pad_to_multiple_of=8, return_tensors='pt')
        batch['labels'] = torch.tensor([labels[i] for i in indices])
        if pseudo_weights is not None:
            batch['loss_weights'] = torch.tensor([pseudo_weights.get(i, 1.) for i in indices], dtype=torch.float32)
        return batch.to(device)

    if config.get('length_buckets'):
        # Shuffle examples before forming local length buckets and shuffle the
        # resulting batches so sequence length does not set the update order.
        source_order = list(sampler)
        groups = []
        window = 32 * batch_size
        for start in range(0, len(source_order), window):
            group = sorted(source_order[start:start + window], key=lambda j: len(inputs[ids[j]]))
            groups.extend(group[i:i + batch_size] for i in range(0, len(group), batch_size))
        batch_order = torch.randperm(len(groups), generator=generator).tolist()
        loader = DataLoader(ids, batch_sampler=[groups[i] for i in batch_order], collate_fn=collate,
                            generator=generator)
    else:
        loader = DataLoader(ids, batch_size=batch_size, sampler=sampler, collate_fn=collate, generator=generator)
    binary_bce = config.get('binary_bce', False)
    supcon_weight = config.get('supcon_weight', 0.0)
    if supcon_weight and not binary_bce:
        raise ValueError('SupCon teacher training requires the explicit BCE objective')
    def objective(model, batch):
        weights = batch.pop('loss_weights', None)
        if not binary_bce:
            return model(**batch).loss
        targets = batch.pop('labels')
        output = model(**batch, output_hidden_states=bool(supcon_weight))
        # Keep BCE and its optional representation objective in float32.
        with torch.autocast(device.type, enabled=False):
            logits = output.logits.float()
            loss = F.binary_cross_entropy_with_logits(logits[:, 1] - logits[:, 0], targets.float(),
                                                       reduction='none' if weights is not None else 'mean')
            if weights is not None:
                loss = (loss * weights).mean()
            if supcon_weight:
                loss = loss + supcon_weight * supervised_contrastive_loss(output.hidden_states[-1][:, 0], targets,
                                                                          config['supcon_temperature'])
        return loss

    return optimize(model, loader, objective, config, device, run_name, checkpoints)


def optimize(model, loader, objective, config, device, run_name, checkpoints=None):
    steps = config['steps']
    accumulation = config.get('accumulation_steps', 1)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    schedule = (get_linear_schedule_with_warmup(optimizer, config['warmup_steps'], steps)
                if not config.get('constant_lr') else None)
    loss_sum = torch.zeros((), device=device)
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader, 1):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config['bf16']):
            loss = objective(model, batch)
        group_size = min(accumulation, steps - ((step - 1) // accumulation) * accumulation)
        (loss / group_size).backward()
        if step % accumulation == 0 or step == steps:
            if config.get('clip_grad', True):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if schedule is not None:
                schedule.step()
        if checkpoints and step in checkpoints:
            model.save_pretrained(checkpoints[step])
        loss_sum += loss.detach()
        if step % 25 == 0 or step == steps:
            mean_loss = loss_sum.item() / ((step - 1) % 25 + 1)
            if not np.isfinite(mean_loss):
                raise FloatingPointError(f'{run_name} has non-finite loss at step {step}')
            print(f'{run_name} {step}/{steps} loss={mean_loss:.4f}', flush=True)
            loss_sum.zero_()
    return model


def batches(tokenizer, inputs, indices, batch_size, device):
    # Group similarly sized sequences to reduce dynamic padding. Restore the
    # caller's original sample order before returning scores.
    order = sorted(indices, key=lambda i: len(inputs[i]))
    for start in range(0, len(order), batch_size):
        ids = order[start:start + batch_size]
        batch = tokenizer.pad({'input_ids': [inputs[i] for i in ids]},
                              padding=True, pad_to_multiple_of=8, return_tensors='pt').to(device)
        yield ids, batch


@torch.inference_mode()
def predict(model, tokenizer, inputs, indices, batch_size, device, bf16):
    model.eval()
    scores = {}
    for ids, batch in batches(tokenizer, inputs, indices, batch_size, device):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            logits = model(**batch).logits
        scores.update(zip(ids, logits.float().softmax(dim=-1)[:, 1].cpu().tolist(), strict=True))
    return np.asarray([scores[i] for i in indices])


@torch.inference_mode()
def embed(encoder, tokenizer, inputs, indices, batch_size, device, bf16):
    encoder.eval()
    vectors = {}
    for ids, batch in batches(tokenizer, inputs, indices, batch_size, device):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            cls = encoder(**batch).last_hidden_state[:, 0]
        vectors.update(zip(ids, cls.float().cpu().numpy(), strict=True))
    return np.stack([vectors[i] for i in indices])
