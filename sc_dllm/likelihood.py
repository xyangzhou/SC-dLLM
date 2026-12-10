"""Same-position likelihood for the first masked continuation token."""

from collections import defaultdict

import torch
from torch.nn import functional as F


@torch.no_grad()
def score_sc_dllm_first_token(model, requests):
    """Score pairs of token-ID lists using native block padding and visible tails."""
    tokenizer_mask, eos = 151665, 151645
    device = model.device
    groups = defaultdict(list)
    for index, (prefix, target) in enumerate(requests):
        size = len(prefix) + len(target)
        if not prefix or not target or size > 4096:
            raise ValueError("Likelihood requires a prefix and target within 4096 tokens")
        padded = size + 32 - size % 32
        ids = list(prefix) + list(target) + [eos] + [tokenizer_mask] * (padded - size - 1)
        ids[len(prefix)] = tokenizer_mask
        groups[padded].append((index, len(prefix), target[0], ids))
    scores = [None] * len(requests)
    for group in groups.values():
        ids = torch.tensor([item[3] for item in group], device=device)
        positions = torch.tensor([item[1] for item in group], device=device)
        labels = torch.tensor([item[2] for item in group], device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(ids).logits[torch.arange(len(group), device=device), positions]
            losses = F.cross_entropy(logits.float(), labels, reduction="none")
        for item, loss in zip(group, losses.tolist()):
            scores[item[0]] = -loss
    return scores
