from __future__ import annotations

from abc import ABC, abstractmethod
from typing import (
    Any,
    Dict,
    Generic,
    Mapping,
    Optional,
    Protocol,
    Tuple,
    TypeVar,
    runtime_checkable,
)

import gymnasium as gym  # pyright: ignore[reportMissingImports]
from gymnasium.spaces import Space

ObservationT = TypeVar("ObservationT")
ActionT = TypeVar("ActionT")
StateT = TypeVar("StateT")
ExportT_co = TypeVar("ExportT_co", covariant=True)
SnapshotT_co = TypeVar("SnapshotT_co", covariant=True)
ArtifactT = TypeVar("ArtifactT")

Info = Dict[str, Any]
ResetResult = Tuple[ObservationT, Info]
StepResult = Tuple[ObservationT, float, bool, bool, Info]


class DecisionEnv(
    gym.Env[ObservationT, ActionT],
    ABC,
    Generic[ObservationT, ActionT],
):
    """Gym environment base with shared lifecycle and validation."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        observation_space: Space[ObservationT],
        action_space: Space[ActionT],
        *,
        render_mode: Optional[str] = None,
        validate: bool = True,
    ) -> None:
        super().__init__()
        supported = self.metadata.get("render_modes", [])
        if render_mode is not None and render_mode not in supported:
            raise ValueError(
                f"unsupported render mode {render_mode!r}; expected one of {supported!r}"
            )
        self.observation_space = observation_space
        self.action_space = action_space
        self.render_mode = render_mode
        self.validate = validate
        self.episode_step = 0
        self.reset_seed: Optional[int] = None
        self._has_reset = False
        self._closed = False

    def reset(self, *, seed=None, options=None) -> Tuple[ObservationT, Info]:
        if self._closed:
            raise RuntimeError("environment is closed")
        super().reset(seed=seed)
        self.reset_seed = seed
        self.episode_step = 0
        self._before_reset()
        observation, info = self._reset(dict(options or {}))
        self._validate_observation(observation)
        if not isinstance(info, Mapping):
            raise TypeError("reset info must be a mapping")
        self._has_reset = True
        return observation, dict(info)

    def step(self, action: ActionT) -> Tuple[ObservationT, float, bool, bool, Info]:
        if self._closed:
            raise RuntimeError("environment is closed")
        if not self._has_reset:
            raise RuntimeError("reset() must be called before step()")
        if self.validate and not self.action_space.contains(action):
            raise ValueError(f"action is outside action_space: {action!r}")
        transition = self._step(action)
        if not isinstance(transition, tuple) or len(transition) != 5:
            raise TypeError("step must return a five-item tuple")
        observation, reward, terminated, truncated, info = transition
        self._validate_observation(observation)
        if not isinstance(info, Mapping):
            raise TypeError("step info must be a mapping")
        self.episode_step += 1
        return (
            observation,
            float(reward),
            bool(terminated),
            bool(truncated),
            dict(info),
        )

    def _before_reset(self) -> None:
        pass

    def _validate_observation(self, observation: ObservationT) -> None:
        if self.validate and not self.observation_space.contains(observation):
            raise ValueError("observation is outside observation_space")

    @staticmethod
    def _with_decisionworld_info(
        info: Mapping[str, Any],
        **values: Any,
    ) -> Info:
        output = dict(info)
        namespace = dict(output.get("decisionworld", {}))
        namespace.update(values)
        output["decisionworld"] = namespace
        return output

    @abstractmethod
    def _reset(self, options: Mapping[str, Any]) -> Tuple[ObservationT, Info]:
        raise NotImplementedError

    @abstractmethod
    def _step(self, action: ActionT) -> Tuple[ObservationT, float, bool, bool, Info]:
        raise NotImplementedError

    def close(self) -> None:
        self._closed = True


class StatefulEnv(
    DecisionEnv[ObservationT, ActionT],
    Generic[StateT, ObservationT, ActionT],
):
    """Gym environment backed by injected mutable state."""

    def __init__(
        self,
        state: StateT,
        observation_space: Space[ObservationT],
        action_space: Space[ActionT],
        **kwargs: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **kwargs)
        self.state = state


class ArtifactEnv(
    DecisionEnv[ObservationT, ActionT],
    Generic[ObservationT, ActionT, ArtifactT],
):
    """Environment whose episode produces a reusable artifact."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._artifact: Optional[ArtifactT] = None

    def _before_reset(self) -> None:
        self._artifact = None

    def _publish_artifact(
        self,
        artifact: ArtifactT,
        info: Mapping[str, Any],
        *,
        artifact_id: Optional[str] = None,
    ) -> Info:
        self._artifact = artifact
        values: Dict[str, Any] = {"artifact": artifact}
        if artifact_id is not None:
            values["artifact_id"] = artifact_id
        return self._with_decisionworld_info(info, **values)

    def export(self) -> ArtifactT:
        if self._artifact is None:
            raise RuntimeError("episode has not produced an artifact")
        return self._artifact


class EditableEnv(
    ArtifactEnv[ObservationT, ActionT, ArtifactT],
    Generic[StateT, ObservationT, ActionT, ArtifactT],
):
    """Artifact-producing environment backed by shared mutable state."""

    def __init__(
        self,
        state: StateT,
        observation_space: Space[ObservationT],
        action_space: Space[ActionT],
        **kwargs: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **kwargs)
        self.state = state


@runtime_checkable
class Exportable(Protocol[ExportT_co]):
    """Capability for an environment that can export reusable output."""

    def export(self) -> ExportT_co:
        pass


@runtime_checkable
class Snapshotable(Protocol[SnapshotT_co]):
    """Capability for an object that can capture its current state."""

    def snapshot(self) -> SnapshotT_co:
        pass
