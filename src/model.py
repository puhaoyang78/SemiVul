import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, RandomSampler
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def length_groups(order, length, batch_size):
    groups = []
    window = 32 * batch_size
    for start in range(0, len(order), window):
        group = sorted(order[start:start + window], key=length)
        groups.extend(group[i:i + batch_size] for i in range(0, len(group), batch_size))
    return groups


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
          pseudo_weights=None, model_class=AutoModelForSequenceClassification, model_options=None, cwe_targets=None,
          pseudo_order=None):
    seed = config['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    options = {'num_labels': 2, **(model_options or {})}
    model = model_class.from_pretrained(model_path, local_files_only=True, **options)
    model.to(device).train()
    ids = sorted(labels)
    if pseudo_order is not None and (not pseudo_labels or len(pseudo_order) != len(pseudo_labels)
                                     or set(pseudo_order) != pseudo_labels.keys()):
        raise ValueError('Explicit pseudo-label order must list all assigned rows once')
    if pseudo_labels:
        if labels.keys() & pseudo_labels.keys():
            raise ValueError('Real and pseudo label sets overlap')
        # Equal-size arms use the same sampler positions for real and pseudo data.
        ids.extend(sorted(pseudo_labels) if pseudo_order is None else pseudo_order)
        labels = labels | pseudo_labels
    if pseudo_weights is not None:
        if (not pseudo_labels or pseudo_weights.keys() != pseudo_labels.keys() or not config.get('binary_bce')
                or any(not np.isfinite(w) or w <= 0 for w in pseudo_weights.values())):
            raise ValueError('Positive finite weights are required for exactly the BCE pseudo-labels')
    if cwe_targets is not None and (pseudo_labels or cwe_targets.keys() != labels.keys()):
        raise ValueError('CWE targets are required for exactly the human-labeled rows')
    generator = torch.Generator().manual_seed(seed)
    steps = config['steps']
    batch_size = config['batch_size']
    sampler = RandomSampler(ids, num_samples=steps * batch_size, generator=generator)

    def collate(indices):
        batch = tokenizer.pad({'input_ids': [inputs[i] for i in indices]},
                              padding=True, pad_to_multiple_of=8, return_tensors='pt')
        batch['labels'] = torch.tensor([labels[i] for i in indices])
        if cwe_targets is not None:
            batch['cwe_targets'] = torch.tensor([cwe_targets[i] for i in indices], dtype=torch.int8)
        if pseudo_weights is not None:
            batch['loss_weights'] = torch.tensor([pseudo_weights.get(i, 1.) for i in indices], dtype=torch.float32)
        return batch.to(device)

    if config.get('length_buckets'):
        # Shuffle examples before forming local length buckets and shuffle the
        # resulting batches so sequence length does not set the update order.
        groups = length_groups(list(sampler), lambda j: len(inputs[ids[j]]), batch_size)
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
        if not binary_bce or cwe_targets is not None:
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


def adamw_schedule(parameters, config):
    optimizer = torch.optim.AdamW(parameters, lr=config['learning_rate'], weight_decay=config['weight_decay'])
    schedule = (get_linear_schedule_with_warmup(optimizer, config['warmup_steps'], config['steps'])
                if not config.get('constant_lr') else None)
    return optimizer, schedule


def optimize(model, loader, objective, config, device, run_name, checkpoints=None, *, grad_norms=None,
             clip_modules=None):
    steps = config['steps']
    accumulation = config.get('accumulation_steps', 1)
    model.train()
    optimizer, schedule = adamw_schedule(model.parameters(), config)
    loss_sum = torch.zeros((), device=device)
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader, 1):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config['bf16']):
            loss = objective(model, batch)
        group_size = min(accumulation, steps - ((step - 1) // accumulation) * accumulation)
        (loss / group_size).backward()
        if step % accumulation == 0 or step == steps:
            if config.get('clip_grad', True):
                modules = (model,) if clip_modules is None else clip_modules
                norms = [torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0) for module in modules]
                if grad_norms is not None:
                    norm = norms[0] if len(norms) == 1 else torch.linalg.vector_norm(torch.stack(norms))
                    grad_norms.append(norm.detach())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if schedule is not None:
                schedule.step()
        if checkpoints and step in checkpoints:
            checkpoint = checkpoints[step]
            if callable(checkpoint):
                checkpoint(step, model)
            else:
                model.save_pretrained(checkpoint)
        loss_sum += loss.detach()
        if step % 25 == 0 or step == steps:
            mean_loss = loss_sum.item() / ((step - 1) % 25 + 1)
            if not np.isfinite(mean_loss):
                raise FloatingPointError(f'{run_name} has non-finite loss at step {step}')
            print(f'{run_name} {step}/{steps} loss={mean_loss:.4f}', flush=True)
            loss_sum.zero_()
    return model


def pad_inputs(tokenizer, inputs, indices):
    records = [inputs[i] for i in indices]
    if isinstance(records[0], dict):
        batch = tokenizer.pad({'input_ids': [record['input_ids'] for record in records]},
                              padding=True, pad_to_multiple_of=8, return_tensors='pt')
        width = batch['input_ids'].shape[1]
        if tokenizer.padding_side != 'right':
            raise ValueError('Aligned line IDs require right padding')
        batch['line_ids'] = torch.tensor([r['line_ids'] + [-1] * (width - len(r['line_ids']))
                                          for r in records])
        return batch
    return tokenizer.pad({'input_ids': records}, padding=True, pad_to_multiple_of=8, return_tensors='pt')


def batches(tokenizer, inputs, indices, batch_size, device):
    # Group similarly sized sequences to reduce dynamic padding. Restore the
    # caller's original sample order before returning scores.
    order = sorted(indices, key=lambda i: len(inputs[i]['input_ids'] if isinstance(inputs[i], dict) else inputs[i]))
    for start in range(0, len(order), batch_size):
        ids = order[start:start + batch_size]
        batch = pad_inputs(tokenizer, inputs, ids).to(device)
        yield ids, batch


@torch.inference_mode()
def predict(model, tokenizer, inputs, indices, batch_size, device, bf16, *, multiclass=False, cls_features=None,
            logit_margin=False):
    model.eval()

    def scores(logits):
        logits = logits.float()
        if logit_margin:
            return logits[:, 1] - logits[:, 0]
        p = logits.softmax(dim=-1)
        return p if multiclass else p[:, 1]

    if cls_features is not None:
        result = []
        for start in range(0, len(indices), batch_size):
            features = torch.stack([cls_features[i] for i in indices[start:start+batch_size]]).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                logits = model.classifier(features.unsqueeze(1))
            result.append(scores(logits).double().cpu().numpy())
        return np.concatenate(result)
    result = {}
    for ids, batch in batches(tokenizer, inputs, indices, batch_size, device):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            logits = model(**batch).logits
        result.update(zip(ids, scores(logits).cpu().tolist(), strict=True))
    return np.asarray([result[i] for i in indices])


@torch.inference_mode()
def embed(encoder, tokenizer, inputs, indices, batch_size, device, bf16):
    encoder.eval()
    vectors = {}
    for ids, batch in batches(tokenizer, inputs, indices, batch_size, device):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            cls = encoder(**batch).last_hidden_state[:, 0]
        vectors.update(zip(ids, cls.float().cpu().numpy(), strict=True))
    return np.stack([vectors[i] for i in indices])
