from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Sequence

import gymnasium as gym

from decisionworld.mario.types import EditAction, EditObservation
from decisionworld.serialization import to_json_tree

StatusProvider = Callable[[], Mapping[str, Any]]


class MarioGenerationContext(gym.Wrapper):
    """Track generation rollout context outside the generation policy."""

    def __init__(
        self,
        env: gym.Env[EditObservation, EditAction],
        *,
        status: Optional[StatusProvider] = None,
        phases: Sequence[str] = ("setup", "build", "challenge", "recovery"),
        recovery_deaths: int = 2,
    ) -> None:
        super().__init__(env)
        if not phases or any(not phase for phase in phases):
            raise ValueError("phases must contain non-empty names")
        if recovery_deaths <= 0:
            raise ValueError("recovery_deaths must be positive")
        self.status = status or dict
        self.phases = tuple(phases)
        self.recovery_deaths = recovery_deaths
        self._step_count = 0

    def reset(self, **kwargs):
        self._step_count = 0
        observation, info = self.env.reset(**kwargs)
        return observation, self._with_context(info)

    def step(self, action: EditAction):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1
        return (
            observation,
            reward,
            terminated,
            truncated,
            self._with_context(info),
        )

    def _with_context(self, info: Mapping[str, Any]) -> dict[str, Any]:
        output = dict(info)
        namespace = dict(output.get("decisionworld", {}))
        status = dict(self.status())
        recent_deaths = status.get("recent_deaths", 0)
        recovery = (
            isinstance(recent_deaths, (int, float))
            and recent_deaths >= self.recovery_deaths
        )
        namespace["generation"] = {
            "pacing_phase": (
                "recovery"
                if recovery
                else self.phases[self._step_count % len(self.phases)]
            ),
            "status": to_json_tree(status),
        }
        output["decisionworld"] = namespace
        return output


__all__ = ["MarioGenerationContext"]
