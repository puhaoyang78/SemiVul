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


def train(model_path, tokenizer, inputs, labels, config, device, run_name, *, checkpoints=None):
    seed = config['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=2, local_files_only=True)
    model.to(device).train()
    ids = sorted(labels)
    generator = torch.Generator().manual_seed(seed)
    steps = config['steps']
    batch_size = config['batch_size']
    sampler = RandomSampler(ids, num_samples=steps * batch_size, generator=generator)

    def collate(indices):
        batch = tokenizer.pad({'input_ids': [inputs[i] for i in indices]},
                              padding=True, pad_to_multiple_of=8, return_tensors='pt')
        batch['labels'] = torch.tensor([labels[i] for i in indices])
        return batch.to(device)

    loader = DataLoader(ids, batch_size=batch_size, sampler=sampler, collate_fn=collate, generator=generator)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    schedule = get_linear_schedule_with_warmup(optimizer, config['warmup_steps'], steps)
    binary_bce = config.get('binary_bce', False)
    supcon_weight = config.get('supcon_weight', 0.0)
    if supcon_weight and not binary_bce:
        raise ValueError('SupCon teacher training requires the explicit BCE objective')
    loss_sum = torch.zeros((), device=device)
    for step, batch in enumerate(loader, 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config['bf16']):
            if binary_bce:
                targets = batch.pop('labels')
                output = model(**batch, output_hidden_states=bool(supcon_weight))
            else:
                loss = model(**batch).loss
        if binary_bce:
            logits = output.logits.float()
            loss = F.binary_cross_entropy_with_logits(logits[:, 1] - logits[:, 0], targets.float())
            if supcon_weight:
                loss = loss + supcon_weight * supervised_contrastive_loss(output.hidden_states[-1][:, 0], targets,
                                                                          config['supcon_temperature'])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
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
