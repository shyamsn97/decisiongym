from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Generic, Mapping, TypeVar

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


__all__ = [
    "ActionHistory",
    "ActionSpec",
    "DecisionSpec",
    "DecisionWrapper",
]
