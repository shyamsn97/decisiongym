from __future__ import annotations

try:
    import torch
    import torch.nn.functional as F
except ImportError as error:  # pragma: no cover - optional training dependency
    raise RuntimeError("training losses require PyTorch") from error


def rloo_loss(
    logits: torch.Tensor,
    selected_options: torch.Tensor,
    advantages: torch.Tensor,
) -> torch.Tensor:
    """On-policy REINFORCE loss with caller-computed leave-one-out advantages."""

    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("logits must have shape [batch, options]")
    batch_size = logits.shape[0]
    if selected_options.shape != (batch_size,):
        raise ValueError("selected_options must have shape [batch]")
    if advantages.shape != (batch_size,):
        raise ValueError("advantages must have shape [batch]")
    selected_options = selected_options.to(device=logits.device, dtype=torch.long)
    if bool(
        ((selected_options < 0) | (selected_options >= logits.shape[1])).any().item()
    ):
        raise ValueError("selected option is outside the logits")
    selected_log_probabilities = F.log_softmax(logits, dim=-1).gather(
        dim=-1,
        index=selected_options[:, None],
    )
    return -(
        advantages.detach().to(device=logits.device, dtype=logits.dtype)
        * selected_log_probabilities.squeeze(-1)
    ).mean()


def clipped_policy_loss(
    logits: torch.Tensor,
    selected_options: torch.Tensor,
    old_log_probabilities: torch.Tensor,
    advantages: torch.Tensor,
    *,
    clip_ratio: float = 0.2,
) -> torch.Tensor:
    """PPO-clipped policy loss with caller-computed advantages."""

    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("logits must have shape [batch, options]")
    batch_size = logits.shape[0]
    expected = (batch_size,)
    if selected_options.shape != expected:
        raise ValueError("selected_options must have shape [batch]")
    if old_log_probabilities.shape != expected:
        raise ValueError("old_log_probabilities must have shape [batch]")
    if advantages.shape != expected:
        raise ValueError("advantages must have shape [batch]")
    if not 0.0 < clip_ratio < 1.0:
        raise ValueError("clip_ratio must be between zero and one")
    selected_options = selected_options.to(device=logits.device, dtype=torch.long)
    if bool(
        ((selected_options < 0) | (selected_options >= logits.shape[1])).any().item()
    ):
        raise ValueError("selected option is outside the logits")
    new_log_probabilities = F.log_softmax(logits, dim=-1).gather(
        dim=-1,
        index=selected_options[:, None],
    )
    old_log_probabilities = old_log_probabilities.detach().to(
        device=logits.device,
        dtype=logits.dtype,
    )
    advantages = advantages.detach().to(
        device=logits.device,
        dtype=logits.dtype,
    )
    ratios = (new_log_probabilities.squeeze(-1) - old_log_probabilities).exp()
    unclipped = ratios * advantages
    clipped = ratios.clamp(1.0 - clip_ratio, 1.0 + clip_ratio) * advantages
    return -torch.minimum(unclipped, clipped).mean()


def categorical_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Mean entropy of a batch of categorical decision distributions."""

    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("logits must have shape [batch, options]")
    log_probabilities = F.log_softmax(logits, dim=-1)
    probabilities = log_probabilities.exp()
    return -(probabilities * log_probabilities).sum(dim=-1).mean()


def brier_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Mean multiclass Brier loss for hard or soft target distributions."""

    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("logits must have shape [batch, options]")
    if targets.shape != logits.shape:
        raise ValueError("targets must match logits")
    targets = targets.to(device=logits.device, dtype=logits.dtype)
    if not bool(torch.isfinite(targets).all().item()) or bool(
        (targets < 0).any().item()
    ):
        raise ValueError("targets must be finite and non-negative")
    if not bool(
        torch.allclose(
            targets.sum(dim=-1),
            torch.ones(logits.shape[0], device=logits.device, dtype=logits.dtype),
            rtol=1e-5,
            atol=1e-6,
        )
    ):
        raise ValueError("each target distribution must sum to one")
    probabilities = F.softmax(logits, dim=-1)
    return (probabilities - targets).square().sum(dim=-1).mean()


def forward_kl_loss(
    logits: torch.Tensor,
    reference_logits: torch.Tensor,
) -> torch.Tensor:
    """Compute KL(reference || trainable) over decision probabilities."""

    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("logits must have shape [batch, options]")
    if reference_logits.shape != logits.shape:
        raise ValueError("reference_logits must match logits")
    reference_probabilities = F.softmax(
        reference_logits.detach().to(device=logits.device, dtype=logits.dtype),
        dim=-1,
    )
    return F.kl_div(
        F.log_softmax(logits, dim=-1),
        reference_probabilities,
        reduction="batchmean",
    )


__all__ = [
    "brier_loss",
    "categorical_entropy",
    "clipped_policy_loss",
    "forward_kl_loss",
    "rloo_loss",
]
