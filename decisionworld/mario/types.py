from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import TypedDict, Union

import numpy as np
from numpy.typing import NDArray


class PlayerAction(IntEnum):
    NOOP = 0
    LEFT = 1
    RIGHT = 2
    JUMP = 3
    LEFT_JUMP = 4
    RIGHT_JUMP = 5


PLAYER_ACTION_CRITERIA = {
    "noop": "Press nothing only when movement would immediately be unsafe.",
    "left": "Move left to retreat from an immediate hazard.",
    "right": "Move right when the next several cells ahead are clearly open.",
    "jump": "Jump vertically when horizontal movement is currently unsafe.",
    "left_jump": "Retreat left while jumping over an immediate hazard.",
    "right_jump": (
        "Advance right while jumping over an enemy, pipe, wall, gap, or "
        "uncertain obstacle."
    ),
}

PLAYER_ACTION_IDS = {
    name: action for name, action in zip(PLAYER_ACTION_CRITERIA, PlayerAction)
}


class PlayerObservation(TypedDict):
    chunk_x: np.int64
    position: NDArray[np.float32]
    velocity: NDArray[np.float32]
    power: np.int64
    on_ground: np.int64


class PlayObservation(TypedDict):
    player: PlayerObservation
    viewport: tuple[str, ...]
    tick: np.int64


class EditObservation(TypedDict):
    level_window: NDArray[np.int64]
    target_chunk: np.int64
    target_offset: np.int64
    player: PlayerObservation
    playing: np.int64


class EditAction(TypedDict):
    target_chunk: np.int64
    target_offset: np.int64
    tiles: NDArray[np.int64]


PlayAction = Union[int, np.int64]
MarioLevel = NDArray[np.int64]


@dataclass(frozen=True)
class MarioConfig:
    level_height: int = 14
    viewport_width: int = 21
    context_width: int = 32
    batch_width: int = 8
    chunk_width: int = 64
    chunks_behind: int = 2
    chunks_ahead: int = 4
    num_tiles: int = 26

    def __post_init__(self) -> None:
        positive_fields = (
            "level_height",
            "viewport_width",
            "context_width",
            "batch_width",
            "chunk_width",
            "chunks_ahead",
            "num_tiles",
        )
        for field_name in positive_fields:
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be positive")

        if self.chunks_behind < 0:
            raise ValueError("chunks_behind cannot be negative")
