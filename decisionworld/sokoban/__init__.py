from __future__ import annotations

from dataclasses import dataclass
from typing import Any, FrozenSet, Mapping, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np

from decisionworld.grid import GridAction, Point, in_bounds, move, render_grid
from decisionworld.world import DecisionEnv


@dataclass(frozen=True)
class SokobanLevel:
    width: int
    height: int
    walls: FrozenSet[Point]
    targets: FrozenSet[Point]
    boxes: FrozenSet[Point]
    player: Point

    @classmethod
    def parse(cls, rows: Sequence[str]) -> "SokobanLevel":
        width = max(map(len, rows))
        walls = set()
        targets = set()
        boxes = set()
        player = None
        for y, row in enumerate(rows):
            for x, value in enumerate(row.ljust(width)):
                point = (x, y)
                if value == "#":
                    walls.add(point)
                if value in ".*+":
                    targets.add(point)
                if value in "$*":
                    boxes.add(point)
                if value in "@+":
                    player = point
        if player is None or len(boxes) != len(targets):
            raise ValueError("sokoban needs a player and one target per box")
        return cls(
            width,
            len(rows),
            frozenset(walls),
            frozenset(targets),
            frozenset(boxes),
            player,
        )


DEFAULT_LEVEL = SokobanLevel.parse(
    (
        "######",
        "# .  #",
        "# $  #",
        "#  @ #",
        "######",
    )
)


def _transition(
    level: SokobanLevel,
    player: Point,
    boxes: FrozenSet[Point],
    action: GridAction,
) -> Optional[Tuple[Point, FrozenSet[Point]]]:
    target = move(player, action)
    if not in_bounds(target, level.width, level.height) or target in level.walls:
        return None
    if target not in boxes:
        return target, boxes
    pushed = move(target, action)
    if (
        not in_bounds(pushed, level.width, level.height)
        or pushed in level.walls
        or pushed in boxes
    ):
        return None
    next_boxes = set(boxes)
    next_boxes.remove(target)
    next_boxes.add(pushed)
    return target, frozenset(next_boxes)


def _corner_deadlock(level: SokobanLevel, boxes: FrozenSet[Point]) -> bool:
    for box in boxes - level.targets:
        x, y = box
        horizontal = (x - 1, y) in level.walls or (x + 1, y) in level.walls
        vertical = (x, y - 1) in level.walls or (x, y + 1) in level.walls
        if horizontal and vertical:
            return True
    return False


def render(level: SokobanLevel, player: Point, boxes: FrozenSet[Point]):
    return render_grid(
        level.width,
        level.height,
        (
            (level.walls, "#"),
            (level.targets, "."),
            (boxes, "$"),
            ((player,), "@"),
        ),
        empty=" ",
    )


class SokobanEnvironment(DecisionEnv[Mapping[str, Any], int]):
    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        level: SokobanLevel = DEFAULT_LEVEL,
        max_steps: int = 200,
        *,
        render_mode: Optional[str] = None,
    ):
        self.default_level = level
        self.max_steps = max_steps
        super().__init__(
            gym.spaces.Dict(
                {
                    "player": gym.spaces.MultiDiscrete([level.width, level.height]),
                    "board": gym.spaces.Box(
                        low=0,
                        high=6,
                        shape=(level.height, level.width),
                        dtype=np.uint8,
                    ),
                }
            ),
            gym.spaces.Discrete(4),
            render_mode=render_mode,
        )
        self._set_level(level)

    def _set_level(self, level):
        self.level = level
        self.player = level.player
        self.boxes = level.boxes
        self.steps = 0

    def _observation(self):
        board = np.zeros((self.level.height, self.level.width), dtype=np.uint8)
        for x, y in self.level.walls:
            board[y, x] = 1
        for x, y in self.level.targets:
            board[y, x] = 2
        for x, y in self.boxes:
            board[y, x] = 5 if (x, y) in self.level.targets else 3
        player_x, player_y = self.player
        board[player_y, player_x] = 6 if self.player in self.level.targets else 4
        return {
            "player": np.asarray(self.player, dtype=np.int64),
            "board": board,
        }

    def _reset(self, options):
        level = self.default_level
        if options and "level" in options:
            level = options["level"]
        if (
            level.width != self.default_level.width
            or level.height != self.default_level.height
        ):
            raise ValueError("reset level must match the configured Sokoban shape")
        self._set_level(level)
        return self._observation(), {}

    def _step(self, action):
        state = _transition(
            self.level,
            self.player,
            self.boxes,
            GridAction(int(action)),
        )
        if state is not None:
            self.player, self.boxes = state
        self.steps += 1
        success = self.boxes == self.level.targets
        deadlock = _corner_deadlock(self.level, self.boxes)
        return (
            self._observation(),
            1.0 if success else -1.0 if deadlock else -0.01,
            success or deadlock,
            self.steps >= self.max_steps,
            {"success": success, "deadlock": deadlock},
        )

    def render(self):
        if self.render_mode == "ansi":
            return "\n".join(render(self.level, self.player, self.boxes))
        return None


__all__ = [
    "DEFAULT_LEVEL",
    "SokobanEnvironment",
    "SokobanLevel",
    "render",
]
