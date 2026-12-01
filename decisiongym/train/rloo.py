from __future__ import annotations

from typing import List, Sequence

from decisiongym.rollout import Episode
from decisiongym.train.base import GroupPolicyTrainer
from decisiongym.train.losses import rloo_advantages


class RLOOTrainer(GroupPolicyTrainer):
    """Clipped PPO-style RLOO trainer with adaptive KL and entropy control."""

    def compute_advantages(self, episodes: Sequence[Episode]) -> List[List[float]]:
        return rloo_advantages(episodes, gamma=self.config.gamma, normalize=True)


__all__ = ["RLOOTrainer"]
