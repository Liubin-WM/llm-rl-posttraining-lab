"""Sequence-group advantages and a masked token-level GRPO objective."""
import math

import torch
from torch import Tensor


def group_advantages(rewards: Tensor, eps: float = 1e-6) -> Tensor:
    """Standardize rewards across completions of each prompt using population variance."""
    if rewards.ndim != 2 or rewards.size(1) < 2 or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Expected [groups, completions >= 2] and a positive finite epsilon")
    rewards = rewards.detach().float()
    return (rewards - rewards.mean(-1, keepdim=True)) / (rewards.std(-1, keepdim=True, correction=0) + eps)


def grpo_loss(
    policy: Tensor, previous: Tensor, reference: Tensor,
    advantages: Tensor, mask: Tensor, *, clip: float = 0.2, beta: float = 0.04,
) -> Tensor:
    """Average clipped surrogate and reverse-KL estimator per nonempty completion."""
    if policy.ndim != 3 or not policy.shape == previous.shape == reference.shape == mask.shape:
        raise ValueError("Log probabilities and mask must share [groups, completions, tokens]")
    if advantages.shape != policy.shape[:2] or mask.dtype != torch.bool:
        raise ValueError("Advantages require one value per completion and mask must be boolean")
    if not 0 <= clip < 1 or not math.isfinite(beta) or beta < 0:
        raise ValueError("Clip must be in [0, 1) and beta finite and nonnegative")
    lengths = mask.sum(-1)
    valid = lengths > 0
    if not valid.any():
        raise ValueError("At least one completion must contain an unmasked token")
    current = policy.float().masked_fill(~mask, 0)
    old = previous.detach().float().masked_fill(~mask, 0)
    advantage = advantages.detach().float().unsqueeze(-1).masked_fill(~mask, 0)
    ratio = (current - old).exp()
    clipped = ratio.clamp(1 - clip, 1 + clip)
    loss = -torch.minimum(ratio * advantage, clipped * advantage)
    if beta:
        log_ref_ratio = reference.detach().float().masked_fill(~mask, 0) - current
        loss = loss + beta * (torch.expm1(log_ref_ratio) - log_ref_ratio)
    return (loss.masked_fill(~mask, 0).sum(-1)[valid] / lengths[valid]).mean()
