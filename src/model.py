"""Shared CodeBERT tokenization, optimization and inference."""
import random

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def initialize(path, seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return AutoModelForSequenceClassification.from_pretrained(path, num_labels=2, local_files_only=True).to(device)


def tokenize(rows, model_path, max_length=512):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    inputs = []
    for start in range(0, len(rows), 256):
        inputs.extend(tokenizer([row.code for row in rows[start:start+256]],
                                max_length=max_length, truncation=True)['input_ids'])
    return tokenizer, inputs


def pad(tokenizer, inputs, ids, device):
    return tokenizer.pad({'input_ids': [inputs[i] for i in ids]}, padding=True, pad_to_multiple_of=8,
                         return_tensors='pt').to(device)


def schedule(model, cfg):
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    return optimizer, get_linear_schedule_with_warmup(optimizer, cfg['warmup_steps'], cfg['steps'])


def update(model, loss, optimizer, scheduler):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()


@torch.inference_mode()
def encode(model, tokenizer, inputs, indices, batch_size, device, bf16, *, cls=False):
    model.eval()
    order = sorted(range(len(indices)), key=lambda j: len(inputs[indices[j]]))
    result = torch.empty((len(order), model.config.hidden_size) if cls else (len(order),))
    for start in range(0, len(order), batch_size):
        positions = order[start:start+batch_size]
        batch = pad(tokenizer, inputs, [indices[j] for j in positions], device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            if cls:
                values = model.roberta(**batch).last_hidden_state[:, 0].float()
            else:
                values = model(**batch).logits.float().softmax(-1)[:, 1]
        result[positions] = values.cpu()
    if not torch.isfinite(result).all():
        raise FloatingPointError('Non-finite encoder output')
    return result


def predict(model, tokenizer, inputs, indices, batch_size, device, bf16):
    return encode(model, tokenizer, inputs, indices, batch_size, device, bf16).double().numpy()
