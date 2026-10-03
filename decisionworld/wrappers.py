from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Generic, Mapping, TypeVar

import gymnasium as gym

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


__all__ = ["ActionSpec", "DecisionSpec", "DecisionWrapper"]
