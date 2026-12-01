from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Union

import torch

from decisiongym.policy import DecisionPolicy
from decisiongym.train.losses import brier_loss, ce_loss
from decisiongym.wrapper import DecisionInput


@dataclass(frozen=True)
class SFTExample:
    """One supervised decision example (hard option index or soft distribution)."""

    input: DecisionInput
    target: Union[int, Sequence[float]]


class SFTTrainer:
    """Supervised finetuning trainer (cross-entropy or Brier) for DecisionPolicy."""

    def __init__(
        self,
        policy: DecisionPolicy,
        *,
        lr: float = 1e-5,
        loss_type: str = "ce",
        batch_size: int = 8,
        max_grad_norm: float = 1.0,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> None:
        if loss_type not in ("ce", "brier"):
            raise ValueError("loss_type must be 'ce' or 'brier'")
        self.policy = policy
        self.loss_type = loss_type
        self.batch_size = batch_size
        self.max_grad_norm = max_grad_norm
        params = list(policy.parameters())
        self.optimizer = optimizer or (
            torch.optim.AdamW(params, lr=lr) if params else None
        )

    def fit(
        self,
        examples: Sequence[SFTExample],
        *,
        epochs: int = 1,
        on_epoch: Optional[Callable[[Dict[str, float]], None]] = None,
    ) -> List[Dict[str, float]]:
        if not examples:
            raise ValueError("examples cannot be empty")
        if self.optimizer is None:
            raise RuntimeError("policy has no trainable parameters")

        history: List[Dict[str, float]] = []
        for epoch in range(epochs):
            self.policy.train()
            loss_sum = 0.0
            correct = 0
            total = 0

            for start in range(0, len(examples), self.batch_size):
                chunk = examples[start : start + self.batch_size]
                inputs = [ex.input for ex in chunk]
                logits = self.policy.logits(inputs).float()
                device = logits.device

                if isinstance(chunk[0].target, int):
                    hard = torch.tensor(
                        [int(ex.target) for ex in chunk],
                        device=device,
                        dtype=torch.long,
                    )
                    if self.loss_type == "brier":
                        one_hot = torch.nn.functional.one_hot(
                            hard, num_classes=logits.shape[1]
                        ).float()
                        loss = brier_loss(logits, one_hot)
                    else:
                        loss = ce_loss(logits, hard)
                    target_classes = hard
                else:
                    soft = torch.tensor(
                        [list(ex.target) for ex in chunk],
                        device=device,
                        dtype=torch.float32,
                    )
                    loss = (
                        brier_loss(logits, soft)
                        if self.loss_type == "brier"
                        else ce_loss(logits, soft)
                    )
                    target_classes = soft.argmax(dim=-1)

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.policy.parameters()),
                    max_norm=self.max_grad_norm,
                )
                self.optimizer.step()

                loss_sum += float(loss.detach().cpu()) * len(chunk)
                correct += int((logits.argmax(dim=-1) == target_classes).sum().item())
                total += len(chunk)

            metrics = {
                "epoch": float(epoch),
                "loss": loss_sum / total,
                "accuracy": correct / total,
            }
            history.append(metrics)
            if on_epoch is not None:
                on_epoch(metrics)

        return history


__all__ = ["SFTExample", "SFTTrainer"]
