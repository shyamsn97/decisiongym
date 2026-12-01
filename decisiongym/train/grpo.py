from __future__ import annotations

from typing import List, Sequence

from decisiongym.rollout import Episode
from decisiongym.train.base import GroupPolicyTrainer
from decisiongym.train.losses import grpo_advantages


class GRPOTrainer(GroupPolicyTrainer):
    """Clipped GRPO trainer with adaptive KL and entropy control."""

    def compute_advantages(self, episodes: Sequence[Episode]) -> List[List[float]]:
        return grpo_advantages(episodes, gamma=self.config.gamma)


__all__ = ["GRPOTrainer"]
