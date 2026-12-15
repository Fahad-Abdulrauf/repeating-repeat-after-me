"""Masked next-token loss for packed synthetic examples."""

import torch.nn.functional as F


def masked_cross_entropy(targets, logits, mask):
    vocab_size = logits.size(-1)
    losses = F.cross_entropy(
        logits.reshape(-1, vocab_size), targets.reshape(-1), reduction="none"
    )
    weights = mask.reshape(-1).to(losses.dtype)
    return (losses * weights).sum() / weights.sum().clamp_min(1)
