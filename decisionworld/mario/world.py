from __future__ import annotations

from typing import Any, Callable, Generic, Mapping, Optional, TypeVar, Union

import numpy as np
from gymnasium.spaces import Space
from numpy.typing import ArrayLike

from decisionworld.mario.level import RollingLevel
from decisionworld.mario.spaces import (
    make_edit_action_space,
    make_edit_observation_space,
    make_play_action_space,
    make_play_observation_space,
)
from decisionworld.mario.types import (
    EditAction,
    EditObservation,
    MarioConfig,
    PlayAction,
)
from decisionworld.world import EditableEnv, StatefulEnv

ObservationT = TypeVar("ObservationT")
ActionT = TypeVar("ActionT")


class MarioEnvBase(
    StatefulEnv[RollingLevel, ObservationT, ActionT],
    Generic[ObservationT, ActionT],
):
    """Shared base for independent Mario views over one rolling world state."""

    def __init__(
        self,
        state: RollingLevel,
        observation_space: Space[Any],
        action_space: Space[Any],
    ) -> None:
        super().__init__(state, observation_space, action_space)
        self.config = state.config


class MarioPlayEnvironment(
    MarioEnvBase[ObservationT, PlayAction],
    Generic[ObservationT],
):
    """Player-facing adapter around a concrete Mario engine backend."""

    def __init__(
        self,
        backend: Any,
        level: Union[RollingLevel, ArrayLike],
        *,
        config: Optional[MarioConfig] = None,
        observation_space: Optional[Space[Any]] = None,
    ) -> None:
        state = (
            level
            if isinstance(level, RollingLevel)
            else RollingLevel(level, config or MarioConfig())
        )
        backend_space = getattr(backend, "observation_space", None)
        resolved_observation_space = (
            observation_space
            if observation_space is not None
            else (
                backend_space
                if backend_space is not None
                else make_play_observation_space(state.config)
            )
        )
        super().__init__(
            state,
            resolved_observation_space,
            make_play_action_space(),
        )
        self.backend = backend

    def _reset(self, options):
        options = dict(options)
        supplied = options.pop("level", None)
        if supplied is not None:
            self.state = RollingLevel(supplied, self.config)
        return self.backend.reset(
            self.state,
            seed=self.reset_seed,
            options=options,
        )

    def _step(self, action):
        return self.backend.step(action)

    def close(self):
        self.backend.close()
        super().close()


class MarioGenerationEnvironment(
    EditableEnv[
        RollingLevel,
        EditObservation,
        EditAction,
        np.ndarray,
    ]
):
    """Generator-facing environment over one rolling level store."""

    def __init__(
        self,
        level: RollingLevel,
        *,
        player_state: Optional[Callable[[], Mapping[str, Any]]] = None,
        max_patches: Optional[int] = None,
    ) -> None:
        super().__init__(
            level,
            make_edit_observation_space(level.config),
            make_edit_action_space(level.config),
        )
        self.config = level.config
        self.player_state = player_state or self._default_player
        self.max_patches = max_patches
        self.patches = 0
        self._artifact = self.state.snapshot()

    def _default_player(self) -> Mapping[str, Any]:
        return {
            "chunk_x": np.int64(self.state.furthest_player_chunk),
            "position": np.zeros(2, dtype=np.float32),
            "velocity": np.zeros(2, dtype=np.float32),
            "power": np.int64(0),
            "on_ground": np.int64(1),
        }

    def _observation(self) -> EditObservation:
        frontier = self.state.frontier_column
        width = min(frontier, self.config.context_width)
        start = frontier - width
        chunk, offset = divmod(start, self.config.chunk_width)
        window = self.state.read(chunk, offset, width)
        if width < self.config.context_width:
            padding = np.zeros(
                (self.config.level_height, self.config.context_width - width),
                dtype=np.int64,
            )
            window = np.concatenate((padding, window), axis=1)
        target_chunk, target_offset = self.state.frontier
        return {
            "level_window": window,
            "target_chunk": np.int64(target_chunk),
            "target_offset": np.int64(target_offset),
            "player": self.player_state(),
            "playing": np.int64(1),
        }

    def _reset(self, options):
        self.patches = 0
        self._artifact = self.state.snapshot()
        return self._observation(), {"seed": self.reset_seed}

    def _step(self, action):
        self.state.append_at(
            int(action["target_chunk"]),
            int(action["target_offset"]),
            action["tiles"],
        )
        self.patches += 1
        terminated = self.max_patches is not None and self.patches >= self.max_patches
        artifact = self.state.snapshot()
        self._artifact = artifact
        info = self._publish_artifact(artifact, {}) if terminated else {}
        return self._observation(), 0.0, terminated, False, info
