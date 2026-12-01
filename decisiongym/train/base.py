from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import gymnasium as gym
import torch

from decisiongym.policy import DecisionPolicy
from decisiongym.rollout import Episode, Step, rollout_group
from decisiongym.train.losses import (
    categorical_entropy,
    clipped_policy_loss,
    kl_divergence,
)

EnvFactory = Callable[[], gym.Env]
EnvSpec = Union[EnvFactory, Mapping[str, EnvFactory]]


@dataclass
class RLConfig:
    """Hyperparameters for group-based RL training (RLOO / GRPO)."""

    lr: float = 1e-6
    clip_ratio: float = 0.2
    kl_coef: float = 0.05
    kl_target: Optional[float] = 0.05
    max_kl_coef: float = 2.0
    entropy_coef: float = 0.02
    entropy_target: Optional[float] = 1.0
    max_entropy_coef: float = 1.0
    update_epochs: int = 2
    micro_batch_size: int = 8
    gamma: float = 1.0
    max_grad_norm: float = 1.0
    temperature: float = 1.0
    checkpoint_every: int = 10
    checkpoint_dir: Optional[Union[str, Path]] = None


class GroupPolicyTrainer(ABC):
    """Shared training loop for critic-free group RL algorithms (RLOO, GRPO)."""

    def __init__(
        self,
        policy: DecisionPolicy,
        config: Optional[RLConfig] = None,
        *,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> None:
        self.policy = policy
        self.config = config or RLConfig()
        params = list(policy.parameters())
        self.optimizer = optimizer or (
            torch.optim.AdamW(params, lr=self.config.lr) if params else None
        )
        self.kl_coef = self.config.kl_coef
        self.entropy_coef = self.config.entropy_coef

    @abstractmethod
    def compute_advantages(self, episodes: Sequence[Episode]) -> List[List[float]]:
        """Compute per-step advantages for a group of episodes from one game."""

    def _update_step(
        self,
        samples: Sequence[Tuple[Step, float]],
    ) -> Dict[str, float]:
        if not samples or self.optimizer is None:
            return {
                "actor_loss": 0.0,
                "mean_entropy": math.nan,
                "mean_kl": math.nan,
                "grad_norm": 0.0,
            }

        cfg = self.config
        total = len(samples)
        last_actor = 0.0
        last_entropy = 0.0
        last_kl = 0.0
        last_grad_norm = 0.0

        # Group samples by action count so each micro-batch has uniform [B, K] logits.
        by_action_count: Dict[int, List[Tuple[Step, float]]] = {}
        for item in samples:
            k = len(item[0].input.actions)
            by_action_count.setdefault(k, []).append(item)

        chunks: List[List[Tuple[Step, float]]] = []
        for group in by_action_count.values():
            for start in range(0, len(group), cfg.micro_batch_size):
                chunks.append(group[start : start + cfg.micro_batch_size])

        for _ in range(cfg.update_epochs):
            self.optimizer.zero_grad(set_to_none=True)
            self.policy.train()
            actor_sum = 0.0
            entropy_sum = 0.0
            kl_sum = 0.0

            for chunk in chunks:
                inputs = [step.input for step, _ in chunk]
                logits = self.policy.logits(inputs).float() / cfg.temperature
                device = logits.device

                option_indices = torch.tensor(
                    [step.option_index for step, _ in chunk],
                    device=device,
                    dtype=torch.long,
                )
                old_log_probs = torch.tensor(
                    [step.old_log_prob for step, _ in chunk],
                    device=device,
                    dtype=torch.float32,
                )
                advs = torch.tensor(
                    [adv for _, adv in chunk],
                    device=device,
                    dtype=torch.float32,
                )

                pg_loss = clipped_policy_loss(
                    logits,
                    option_indices,
                    old_log_probs,
                    advs,
                    clip_ratio=cfg.clip_ratio,
                )
                entropy = categorical_entropy(logits)

                has_ref = all(step.ref_logits is not None for step, _ in chunk)
                if has_ref and self.kl_coef > 0.0:
                    ref_logits = (
                        torch.tensor(
                            [step.ref_logits for step, _ in chunk],
                            device=device,
                            dtype=torch.float32,
                        )
                        / cfg.temperature
                    )
                    kl = kl_divergence(logits, ref_logits)
                else:
                    kl = torch.zeros((), device=device, dtype=logits.dtype)

                weight = len(chunk) / total
                loss = weight * (
                    pg_loss + self.kl_coef * kl - self.entropy_coef * entropy
                )
                loss.backward()

                actor_sum += weight * float(pg_loss.detach().cpu())
                entropy_sum += weight * float(entropy.detach().cpu())
                kl_sum += weight * float(kl.detach().cpu())

            grad_norm = torch.nn.utils.clip_grad_norm_(
                list(self.policy.parameters()),
                max_norm=cfg.max_grad_norm,
            )
            self.optimizer.step()
            last_actor = actor_sum
            last_entropy = entropy_sum
            last_kl = kl_sum
            last_grad_norm = float(grad_norm.detach().cpu())

        self._adapt_coefficients(last_kl, last_entropy)
        return {
            "actor_loss": last_actor,
            "mean_entropy": last_entropy,
            "mean_kl": last_kl,
            "grad_norm": last_grad_norm,
            "kl_coef": self.kl_coef,
            "entropy_coef": self.entropy_coef,
        }

    def _adapt_coefficients(self, measured_kl: float, measured_entropy: float) -> None:
        cfg = self.config
        if cfg.kl_target is not None and cfg.kl_target > 0.0:
            if measured_kl > cfg.kl_target:
                self.kl_coef = min(
                    cfg.max_kl_coef,
                    self.kl_coef * min(2.0, measured_kl / cfg.kl_target),
                )
            elif measured_kl < cfg.kl_target / 2.0:
                self.kl_coef = max(cfg.kl_coef, self.kl_coef / 1.25)

        if cfg.entropy_target is not None and cfg.entropy_target > 0.0:
            if measured_entropy < cfg.entropy_target:
                self.entropy_coef = min(
                    cfg.max_entropy_coef,
                    self.entropy_coef
                    * min(2.0, cfg.entropy_target / max(measured_entropy, 1e-6)),
                )
            elif measured_entropy > cfg.entropy_target * 1.2:
                self.entropy_coef = max(cfg.entropy_coef, self.entropy_coef / 1.1)

    def train_iteration(
        self,
        envs: EnvSpec,
        *,
        iteration: int = 0,
        group_size: int = 8,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Collect one rollout group per game and run a policy update."""

        env_map: Dict[str, EnvFactory] = (
            dict(envs) if isinstance(envs, Mapping) else {"env": envs}
        )
        per_game: Dict[str, Dict[str, Any]] = {}
        all_samples: List[Tuple[Step, float]] = []

        for game_idx, (name, factory) in enumerate(env_map.items()):
            episodes = rollout_group(
                factory,
                self.policy,
                group_size=group_size,
                seed=seed + iteration * 100 + game_idx,
                temperature=self.config.temperature,
                compute_ref_logits=self.kl_coef > 0.0,
                env_name=name,
            )
            advs = self.compute_advantages(episodes)
            for ep, ep_advs in zip(episodes, advs):
                for step, adv in zip(ep.steps, ep_advs):
                    all_samples.append((step, adv))

            returns = [ep.total_return for ep in episodes]
            unique = len({ep.action_sequence for ep in episodes})
            per_game[name] = {
                "mean_return": sum(returns) / len(returns),
                "min_return": min(returns),
                "max_return": max(returns),
                "unique_trajectories": unique,
                "steps": sum(len(ep.steps) for ep in episodes),
            }

        update_metrics = self._update_step(all_samples)
        return {
            "iteration": iteration,
            "games": per_game,
            "mean_return": sum(g["mean_return"] for g in per_game.values())
            / len(per_game),
            **update_metrics,
        }

    def fit(
        self,
        envs: EnvSpec,
        *,
        iterations: int = 50,
        group_size: int = 8,
        seed: int = 42,
        on_step: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> List[Dict[str, Any]]:
        """Run `iterations` of online group RL training across one or more games."""

        history: List[Dict[str, Any]] = []
        ckpt_dir = (
            Path(self.config.checkpoint_dir) if self.config.checkpoint_dir else None
        )

        for iteration in range(iterations):
            metrics = self.train_iteration(
                envs,
                iteration=iteration,
                group_size=group_size,
                seed=seed,
            )
            history.append(metrics)
            if on_step is not None:
                on_step(metrics)
            if ckpt_dir is not None and (
                (iteration + 1) % self.config.checkpoint_every == 0
                or iteration + 1 == iterations
            ):
                self.policy.save(ckpt_dir / f"step-{iteration + 1}")

        return history


__all__ = ["EnvFactory", "EnvSpec", "GroupPolicyTrainer", "RLConfig"]
