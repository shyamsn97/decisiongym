from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Mapping, Optional, Tuple

import gymnasium as gym
import numpy as np

from decisionworld.serialization import to_json_tree
from decisionworld.world import DecisionEnv


class VizDoomAction(IntEnum):
    FORWARD = 0
    TURN_LEFT = 1
    TURN_RIGHT = 2
    STRAFE_LEFT = 3
    STRAFE_RIGHT = 4
    SHOOT = 5
    RETREAT = 6


ACTION_CRITERIA = {
    "forward": "Move forward toward the current objective.",
    "turn_left": "Turn left to search or aim.",
    "turn_right": "Turn right to search or aim.",
    "strafe_left": "Strafe left while keeping aim.",
    "strafe_right": "Strafe right while keeping aim.",
    "shoot": "Fire at a visible hostile target.",
    "retreat": "Move backward from immediate danger.",
}
# Backends translate these symbolic button names into their local button order.
ACTION_MACROS: Mapping[VizDoomAction, Mapping[str, bool]] = {
    VizDoomAction.FORWARD: {"MOVE_FORWARD": True},
    VizDoomAction.TURN_LEFT: {"TURN_LEFT": True},
    VizDoomAction.TURN_RIGHT: {"TURN_RIGHT": True},
    VizDoomAction.STRAFE_LEFT: {"MOVE_LEFT": True},
    VizDoomAction.STRAFE_RIGHT: {"MOVE_RIGHT": True},
    VizDoomAction.SHOOT: {"ATTACK": True},
    VizDoomAction.RETREAT: {"MOVE_BACKWARD": True},
}


@dataclass(frozen=True)
class VizDoomScenario:
    config: str
    wad: Optional[str] = None
    map_name: Optional[str] = None
    seed: int = 0


class ObservationEncoder(ABC):
    space: gym.Space

    @abstractmethod
    def encode(self, state: Mapping[str, Any]) -> Any:
        raise NotImplementedError


class SymbolicEncoder(ObservationEncoder):
    def __init__(self) -> None:
        self.space = gym.spaces.Dict(
            {
                "health": gym.spaces.Box(0, np.inf, shape=(), dtype=np.float32),
                "ammo": gym.spaces.Box(0, np.inf, shape=(), dtype=np.float32),
                "position": gym.spaces.Box(
                    -np.inf, np.inf, shape=(3,), dtype=np.float32
                ),
                "heading": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
            }
        )

    def encode(self, state):
        variables = state.get("variables", state)
        return {
            "health": np.float32(variables.get("health", 0)),
            "ammo": np.float32(variables.get("ammo", 0)),
            "position": np.asarray(
                variables.get("position", (0, 0, 0)),
                dtype=np.float32,
            ),
            "heading": np.float32(variables.get("heading", 0)),
        }


class TextEncoder(ObservationEncoder):
    def __init__(self, max_length: int = 4096) -> None:
        self.space = gym.spaces.Text(max_length=max_length)
        self.max_length = max_length

    def encode(self, state):
        variables = to_json_tree(state.get("variables", state))
        text = "; ".join(f"{key}={value}" for key, value in sorted(variables.items()))
        return text[: self.max_length]


class PixelEncoder(ObservationEncoder):
    def __init__(self, shape: Tuple[int, int, int]) -> None:
        self.space = gym.spaces.Box(0, 255, shape=shape, dtype=np.uint8)

    def encode(self, state):
        frame = np.asarray(state["frame"], dtype=np.uint8)
        if frame.shape != self.space.shape:
            raise ValueError(
                f"expected frame shape {self.space.shape}, got {frame.shape}"
            )
        return frame


class VizDoomEnvironment(DecisionEnv[Any, int]):
    """Dependency-free adapter; a backend supplies actual VizDoom bindings."""

    def __init__(
        self,
        backend: Any,
        scenario: VizDoomScenario,
        encoder: ObservationEncoder,
        *,
        macro_ticks: int = 4,
    ) -> None:
        self.backend = backend
        self.default_scenario = scenario
        self.encoder = encoder
        self.macro_ticks = macro_ticks
        super().__init__(
            encoder.space,
            gym.spaces.Discrete(len(VizDoomAction)),
        )

    def _reset(self, options):
        supplied = (options or {}).get("level", self.default_scenario)
        scenario = supplied
        state, info = self.backend.reset(
            scenario,
            seed=scenario.seed if self.reset_seed is None else self.reset_seed,
        )
        return self.encoder.encode(state), info

    def _step(self, action):
        macro = ACTION_MACROS[VizDoomAction(int(action))]
        state, reward, terminated, truncated, info = self.backend.step(
            macro,
            ticks=self.macro_ticks,
        )
        return (
            self.encoder.encode(state),
            float(reward),
            bool(terminated),
            bool(truncated),
            info,
        )

    def close(self):
        self.backend.close()
        super().close()


__all__ = [
    "ACTION_CRITERIA",
    "ACTION_MACROS",
    "ObservationEncoder",
    "PixelEncoder",
    "SymbolicEncoder",
    "TextEncoder",
    "VizDoomAction",
    "VizDoomEnvironment",
    "VizDoomScenario",
]
