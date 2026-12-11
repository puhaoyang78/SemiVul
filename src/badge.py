import torch

from src.model import batches


@torch.inference_mode()
def binary_gradient_embeddings(model, tokenizer, inputs, scores, batch_size, device, bf16):
    model.eval()
    positions = {i: k for k, i in enumerate(scores)}
    p = torch.tensor(list(scores.values()), dtype=torch.float32, device=device)
    residual = p - (p > .5).to(p.dtype)
    # The two classifier rows have opposite gradients. Distances between
    # their concatenations are twice the squared distances in this matrix.
    gradients = torch.empty((len(scores), model.classifier.out_proj.in_features), device=device)
    for ids, batch in batches(tokenizer, inputs, list(scores), batch_size, device):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            cls = model.roberta(**batch).last_hidden_state[:, 0]
            features = model.classifier.dense(cls).tanh()
        loc = torch.tensor([positions[i] for i in ids], device=device)
        gradients[loc] = features.float() * residual[loc, None]
    return gradients


def badge_centers(gradients, budget, seed):
    if not 0 < budget <= len(gradients):
        raise ValueError('BADGE budget is outside the candidate pool')
    generator = torch.Generator(device=gradients.device).manual_seed(seed)
    norms = gradients.square().sum(1)
    chosen = torch.zeros(len(gradients), dtype=torch.bool, device=gradients.device)
    distances = torch.full_like(norms, torch.inf)
    center = int(norms.argmax())
    selected = []
    for _ in range(budget):
        selected.append(center)
        chosen[center] = True
        if len(selected) == budget:
            break
        squared = (norms + norms[center] - 2 * (gradients @ gradients[center])).clamp_min_(0)
        distances = torch.minimum(distances, squared)
        distances[chosen] = 0
        weights = distances if distances.sum().item() > 0 else (~chosen).float()
        center = int(torch.multinomial(weights, 1, generator=generator))
    return selected
