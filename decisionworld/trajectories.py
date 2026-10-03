from __future__ import annotations

from dataclasses import dataclass, field
from typing import (
    Any,
    Iterator,
    Mapping,
    Optional,
    Sequence,
)
from uuid import uuid4

import gymnasium as gym

from decisionworld.policy import AsyncPolicy, SyncPolicy
from decisionworld.runtime import rollout
from decisionworld.serialization import to_json_tree


@dataclass(frozen=True)
class TransitionRecord:
    """Serializable transition from any Gymnasium environment."""

    env_id: str
    run_id: str
    episode_id: str
    step: int
    observation: Any
    action: Any
    reward: float
    next_observation: Any
    terminated: bool
    truncated: bool
    info: Mapping[str, Any] = field(default_factory=dict)
    policy_info: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Mapping[str, Any]:
        return to_json_tree(
            {
                "env_id": self.env_id,
                "run_id": self.run_id,
                "episode_id": self.episode_id,
                "step": self.step,
                "observation": self.observation,
                "action": self.action,
                "reward": self.reward,
                "next_observation": self.next_observation,
                "terminated": self.terminated,
                "truncated": self.truncated,
                "info": self.info,
                "policy_info": self.policy_info,
            }
        )


@dataclass(frozen=True)
class EpisodeRecord:
    """One complete generic Gymnasium trajectory."""

    env_id: str
    run_id: str
    episode_id: str
    transitions: Sequence[TransitionRecord]

    @property
    def total_return(self) -> float:
        return sum(item.reward for item in self.transitions)

    @property
    def terminated(self) -> bool:
        return bool(self.transitions and self.transitions[-1].terminated)

    @property
    def truncated(self) -> bool:
        return bool(self.transitions and self.transitions[-1].truncated)


def collect_episode(
    env: gym.Env,
    policy: SyncPolicy,
    *,
    env_id: str,
    run_id: str,
    episode_id: Optional[str] = None,
    seed: Optional[int] = None,
    reset_options: Optional[Mapping[str, Any]] = None,
) -> EpisodeRecord:
    """Collect one episode with a synchronous DecisionWorld policy."""

    resolved_episode_id = episode_id or str(uuid4())
    policy.reset(seed=seed, options=reset_options)
    observation, info = env.reset(seed=seed, options=reset_options)
    transitions = []
    step = 0
    while True:
        decision = policy.act(observation, info=info)
        next_observation, reward, terminated, truncated, step_info = env.step(
            decision.action
        )
        transitions.append(
            TransitionRecord(
                env_id=env_id,
                run_id=run_id,
                episode_id=resolved_episode_id,
                step=step,
                observation=observation,
                action=decision.action,
                reward=float(reward),
                next_observation=next_observation,
                terminated=bool(terminated),
                truncated=bool(truncated),
                info=step_info,
                policy_info=decision.info,
            )
        )
        if terminated or truncated:
            break
        observation, info = next_observation, step_info
        step += 1
    return EpisodeRecord(env_id, run_id, resolved_episode_id, tuple(transitions))


async def collect_episode_async(
    env: gym.Env,
    policy: AsyncPolicy,
    *,
    env_id: str,
    run_id: str,
    episode_id: Optional[str] = None,
    seed: Optional[int] = None,
    reset_options: Optional[Mapping[str, Any]] = None,
) -> EpisodeRecord:
    """Collect one episode with an asynchronous DecisionWorld policy."""

    resolved_episode_id = episode_id or str(uuid4())
    transitions = []
    step = 0
    async for transition in rollout(
        env,
        policy,
        seed=seed,
        reset_options=reset_options,
    ):
        transitions.append(
            TransitionRecord(
                env_id=env_id,
                run_id=run_id,
                episode_id=resolved_episode_id,
                step=step,
                observation=transition.observation,
                action=transition.decision.action,
                reward=transition.reward,
                next_observation=transition.next_observation,
                terminated=transition.terminated,
                truncated=transition.truncated,
                info=transition.info,
                policy_info=transition.decision.info,
            )
        )
        step += 1
    return EpisodeRecord(env_id, run_id, resolved_episode_id, tuple(transitions))


def iter_transition_dicts(
    episodes: Sequence[EpisodeRecord],
) -> Iterator[Mapping[str, Any]]:
    for episode in episodes:
        for transition in episode.transitions:
            yield transition.to_dict()


__all__ = [
    "EpisodeRecord",
    "TransitionRecord",
    "collect_episode",
    "collect_episode_async",
    "iter_transition_dicts",
]
