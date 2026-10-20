from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence, Tuple
from uuid import uuid4

import gymnasium as gym

from decisionworld.policy import AsyncPolicy, PolicyTrace, SyncPolicy
from decisionworld.runtime import rollout
from decisionworld.serialization import to_json_tree
from decisionworld.wrappers import RecordedEpisode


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


@dataclass(frozen=True)
class TrainingEpisode:
    """A recorded environment episode paired with its policy traces."""

    group_id: str
    episode: RecordedEpisode
    policy_traces: Tuple[PolicyTrace, ...]

    def __post_init__(self) -> None:
        if not self.group_id:
            raise ValueError("group_id cannot be empty")
        if len(self.episode.transitions) != len(self.policy_traces):
            raise ValueError("every transition requires one policy trace")

    @property
    def total_return(self) -> float:
        return self.episode.total_return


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


async def collect_training_episode_async(
    env: gym.Env,
    policy: AsyncPolicy,
    *,
    group_id: str,
    env_seed: Optional[int] = None,
    policy_seed: Optional[int] = None,
    reset_options: Optional[Mapping[str, Any]] = None,
) -> TrainingEpisode:
    """Run one wrapped environment and pair its episode with policy traces."""

    pop_episode = getattr(env, "pop_episode", None)
    if not callable(pop_episode):
        raise TypeError("training collection requires an EpisodeRecorder wrapper")
    policy.reset(seed=policy_seed, options=reset_options)
    observation, info = env.reset(seed=env_seed, options=reset_options)
    traces = []
    while True:
        decision = await policy.act(observation, info=info)
        trace = decision.info.get("training")
        if not isinstance(trace, PolicyTrace):
            raise TypeError("policy decision is missing a PolicyTrace in 'training'")
        traces.append(trace)
        observation, _, terminated, truncated, info = env.step(decision.action)
        if terminated or truncated:
            break
    episode = pop_episode()
    if not isinstance(episode, RecordedEpisode):
        raise TypeError("EpisodeRecorder returned an invalid episode")
    return TrainingEpisode(group_id, episode, tuple(traces))


async def collect_training_group_async(
    env_factory: Callable[[], gym.Env],
    policy_factory: Callable[[], AsyncPolicy],
    *,
    env_seed: int,
    group_size: int,
    reset_options: Optional[Mapping[str, Any]] = None,
) -> Tuple[TrainingEpisode, ...]:
    """Collect an RLOO group from identically seeded environments."""

    if group_size < 2:
        raise ValueError("RLOO collection requires at least two episodes")
    group_id = str(uuid4())

    async def collect_one(index: int) -> TrainingEpisode:
        env = env_factory()
        policy = policy_factory()
        try:
            return await collect_training_episode_async(
                env,
                policy,
                group_id=group_id,
                env_seed=env_seed,
                policy_seed=env_seed + index + 1,
                reset_options=reset_options,
            )
        finally:
            try:
                await policy.aclose()
            finally:
                env.close()

    return tuple(
        await asyncio.gather(*(collect_one(index) for index in range(group_size)))
    )


def iter_transition_dicts(
    episodes: Sequence[EpisodeRecord],
) -> Iterator[Mapping[str, Any]]:
    for episode in episodes:
        for transition in episode.transitions:
            yield transition.to_dict()


__all__ = [
    "EpisodeRecord",
    "TrainingEpisode",
    "TransitionRecord",
    "collect_episode",
    "collect_episode_async",
    "collect_training_episode_async",
    "collect_training_group_async",
    "iter_transition_dicts",
]
