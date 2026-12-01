from __future__ import annotations

import math
from typing import List, Sequence, Union

import torch
import torch.nn.functional as F

from decisiongym.rollout import Episode


def returns_to_go(rewards: Sequence[float], gamma: float = 1.0) -> List[float]:
    """Compute discounted return-to-go for one episode."""

    running = 0.0
    out: List[float] = []
    for r in reversed(rewards):
        running = float(r) + gamma * running
        out.append(running)
    out.reverse()
    return out


def _normalize(values: List[List[float]]) -> List[List[float]]:
    flat = [v for ep in values for v in ep]
    if not flat:
        return values
    mean = sum(flat) / len(flat)
    var = sum((v - mean) ** 2 for v in flat) / len(flat)
    scale = max(math.sqrt(var), 1e-6)
    return [[(v - mean) / scale for v in ep] for ep in values]


def rloo_advantages(
    episodes: Sequence[Episode],
    *,
    gamma: float = 1.0,
    normalize: bool = True,
) -> List[List[float]]:
    """Step-level leave-one-out advantages over a group of episodes."""

    if len(episodes) < 2:
        raise ValueError("RLOO requires at least two episodes per group")
    rtgs = [returns_to_go([s.reward for s in ep.steps], gamma=gamma) for ep in episodes]
    max_len = max((len(r) for r in rtgs), default=0)
    advs: List[List[float]] = [[0.0] * len(r) for r in rtgs]

    for t in range(max_len):
        active = [i for i, r in enumerate(rtgs) if t < len(r)]
        if len(active) < 2:
            continue
        total = sum(rtgs[i][t] for i in active)
        denom = len(active) - 1
        for i in active:
            baseline = (total - rtgs[i][t]) / denom
            advs[i][t] = rtgs[i][t] - baseline

    return _normalize(advs) if normalize else advs


def grpo_advantages(
    episodes: Sequence[Episode],
    *,
    gamma: float = 1.0,
) -> List[List[float]]:
    """Step-level group-normalized (GRPO) advantages over a group of episodes."""

    if len(episodes) < 2:
        raise ValueError("GRPO requires at least two episodes per group")
    rtgs = [returns_to_go([s.reward for s in ep.steps], gamma=gamma) for ep in episodes]
    max_len = max((len(r) for r in rtgs), default=0)
    advs: List[List[float]] = [[0.0] * len(r) for r in rtgs]

    for t in range(max_len):
        active = [i for i, r in enumerate(rtgs) if t < len(r)]
        if len(active) < 2:
            continue
        vals = [rtgs[i][t] for i in active]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        std = math.sqrt(var)
        if std < 1e-6:
            continue
        for i in active:
            advs[i][t] = (rtgs[i][t] - mean) / std

    return advs


def clipped_policy_loss(
    logits: torch.Tensor,
    option_indices: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    *,
    clip_ratio: float = 0.2,
) -> torch.Tensor:
    """PPO-clipped policy gradient loss for discrete System-1 decisions."""

    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("logits must have shape [batch, num_actions]")
    if not 0.0 < clip_ratio < 1.0:
        raise ValueError("clip_ratio must be in (0, 1)")
    option_indices = option_indices.to(device=logits.device, dtype=torch.long)
    new_log_probs = (
        F.log_softmax(logits, dim=-1)
        .gather(dim=-1, index=option_indices[:, None])
        .squeeze(-1)
    )
    old_log_probs = old_log_probs.detach().to(device=logits.device, dtype=logits.dtype)
    advantages = advantages.detach().to(device=logits.device, dtype=logits.dtype)
    ratios = (new_log_probs - old_log_probs).exp()
    unclipped = ratios * advantages
    clipped = ratios.clamp(1.0 - clip_ratio, 1.0 + clip_ratio) * advantages
    return -torch.minimum(unclipped, clipped).mean()


def categorical_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Mean Shannon entropy of categorical distributions from logits."""

    log_probs = F.log_softmax(logits, dim=-1)
    return -(log_probs.exp() * log_probs).sum(dim=-1).mean()


def kl_divergence(logits: torch.Tensor, ref_logits: torch.Tensor) -> torch.Tensor:
    """Forward KL(ref || policy) over decision logits."""

    ref_probs = F.softmax(
        ref_logits.detach().to(device=logits.device, dtype=logits.dtype), dim=-1
    )
    return F.kl_div(F.log_softmax(logits, dim=-1), ref_probs, reduction="batchmean")


def brier_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Multiclass Brier loss for calibrated decision training."""

    probs = F.softmax(logits, dim=-1)
    targets = targets.to(device=logits.device, dtype=logits.dtype)
    return (probs - targets).square().sum(dim=-1).mean()


def ce_loss(
    logits: torch.Tensor,
    targets: Union[torch.Tensor, Sequence[int]],
) -> torch.Tensor:
    """Cross-entropy loss supporting either hard class indices or soft distributions."""

    if not isinstance(targets, torch.Tensor):
        targets = torch.tensor(targets, device=logits.device)
    else:
        targets = targets.to(device=logits.device)
    if targets.ndim == 1:
        return F.cross_entropy(logits, targets.long())
    if targets.ndim == 2:
        log_probs = F.log_softmax(logits, dim=-1)
        return -(targets.to(dtype=logits.dtype) * log_probs).sum(dim=-1).mean()
    raise ValueError("targets must be 1D class indices or 2D probability distributions")


__all__ = [
    "brier_loss",
    "categorical_entropy",
    "ce_loss",
    "clipped_policy_loss",
    "grpo_advantages",
    "kl_divergence",
    "returns_to_go",
    "rloo_advantages",
]
