from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Generic, Mapping, Optional, Sequence, Tuple, TypeVar
from uuid import uuid4

import gymnasium as gym

from decisionworld.serialization import to_json_tree

ActionT = TypeVar("ActionT")


@dataclass(frozen=True)
class ActionSpec(Generic[ActionT]):
    """Semantic description of one concrete Gym action."""

    action: ActionT
    description: str


@dataclass(frozen=True)
class DecisionSpec(Generic[ActionT]):
    """Instructions and labeled actions exposed to a decision policy."""

    instructions: str
    actions: Mapping[str, ActionSpec[ActionT]]

    @property
    def criteria(self) -> Mapping[str, str]:
        return {label: option.description for label, option in self.actions.items()}

    def decode(self, label: str) -> ActionT:
        try:
            return self.actions[label].action
        except KeyError as error:
            raise ValueError(f"unknown decision label {label!r}") from error


class DecisionWrapper(gym.Wrapper):
    """Attach semantic decision metadata without changing environment behavior."""

    def __init__(
        self,
        env: gym.Env,
        *,
        instructions: str,
        actions: Mapping[str, ActionSpec[Any]],
    ) -> None:
        super().__init__(env)
        if not instructions.strip():
            raise ValueError("decision instructions cannot be empty")
        if len(actions) < 2:
            raise ValueError("a decision requires at least two actions")
        normalized = dict(actions)
        if any(not label for label in normalized):
            raise ValueError("decision labels cannot be empty")
        for label, option in normalized.items():
            if not env.action_space.contains(option.action):
                raise ValueError(f"decision action {label!r} is outside action_space")
        self.decision_spec = DecisionSpec(instructions, normalized)


class ActionHistory(gym.Wrapper):
    """Expose recent actions through ``info`` without changing observations."""

    def __init__(
        self,
        env: gym.Env,
        *,
        size: int,
        encode: Callable[[Any], Any] = to_json_tree,
    ) -> None:
        super().__init__(env)
        if size <= 0:
            raise ValueError("action history size must be positive")
        self.size = size
        self.encode = encode
        self._actions: list[Any] = []

    def reset(self, **kwargs):
        self._actions.clear()
        observation, info = self.env.reset(**kwargs)
        return observation, self._with_history(info)

    def step(self, action):
        encoded = self.encode(action)
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._actions.append(encoded)
        del self._actions[: -self.size]
        return (
            observation,
            reward,
            terminated,
            truncated,
            self._with_history(info),
        )

    def _with_history(self, info: Mapping[str, Any]) -> dict[str, Any]:
        output = dict(info)
        namespace = dict(output.get("decisionworld", {}))
        namespace["action_history"] = to_json_tree(self._actions)
        output["decisionworld"] = namespace
        return output


def _no_episode_metrics(
    transitions: Sequence[RecordedTransition],
) -> Mapping[str, Any]:
    return {}


@dataclass(frozen=True)
class RecordedTransition:
    """One environment-side transition captured by an episode wrapper."""

    observation: Any
    info: Mapping[str, Any]
    action: Any
    reward: float
    next_observation: Any
    next_info: Mapping[str, Any]
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class RecordedEpisode:
    """Completed environment episode with wrapper-computed statistics."""

    episode_id: str
    transitions: Tuple[RecordedTransition, ...]
    total_return: float
    length: int
    metrics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.episode_id:
            raise ValueError("episode_id cannot be empty")
        if self.length != len(self.transitions):
            raise ValueError("episode length must match its transitions")


class EpisodeRecorder(gym.Wrapper):
    """Record generic transitions and completed-episode statistics."""

    def __init__(
        self,
        env: gym.Env,
        *,
        metrics: Callable[
            [Sequence[RecordedTransition]], Mapping[str, Any]
        ] = _no_episode_metrics,
    ) -> None:
        super().__init__(env)
        self.metrics = metrics
        self._observation: Any = None
        self._info: Mapping[str, Any] = {}
        self._transitions: list[RecordedTransition] = []
        self._completed: Optional[RecordedEpisode] = None

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self._observation = observation
        self._info = dict(info)
        self._transitions = []
        self._completed = None
        return observation, info

    def step(self, action):
        if self._observation is None:
            raise RuntimeError("reset() must be called before step()")
        next_observation, reward, terminated, truncated, info = self.env.step(action)
        next_info = dict(info)
        self._transitions.append(
            RecordedTransition(
                observation=self._observation,
                info=self._info,
                action=action,
                reward=float(reward),
                next_observation=next_observation,
                next_info=next_info,
                terminated=bool(terminated),
                truncated=bool(truncated),
            )
        )
        self._observation = next_observation
        self._info = next_info
        if terminated or truncated:
            total_return = sum(item.reward for item in self._transitions)
            episode_metrics = dict(self.metrics(tuple(self._transitions)))
            reserved = {"return", "length"} & set(episode_metrics)
            if reserved:
                raise ValueError(
                    f"episode metrics cannot replace reserved keys: {sorted(reserved)!r}"
                )
            self._completed = RecordedEpisode(
                episode_id=str(uuid4()),
                transitions=tuple(self._transitions),
                total_return=total_return,
                length=len(self._transitions),
                metrics=episode_metrics,
            )
            next_info = dict(next_info)
            next_info["episode"] = {
                "return": total_return,
                "length": len(self._transitions),
                **episode_metrics,
            }
            self._info = next_info
        return (
            next_observation,
            float(reward),
            bool(terminated),
            bool(truncated),
            next_info,
        )

    def pop_episode(self) -> RecordedEpisode:
        if self._completed is None:
            raise RuntimeError("the episode has not finished")
        episode = self._completed
        self._completed = None
        return episode


__all__ = [
    "ActionHistory",
    "ActionSpec",
    "DecisionSpec",
    "DecisionWrapper",
    "EpisodeRecorder",
    "RecordedEpisode",
    "RecordedTransition",
]
