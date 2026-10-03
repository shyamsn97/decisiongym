from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

import gymnasium as gym
import numpy as np

from decisionworld.grid import GridAction, Point, move
from decisionworld.world import ArtifactEnv, DecisionEnv


@dataclass(frozen=True)
class MazeLevel:
    rows: Tuple[str, ...]
    start: Point
    goal: Point

    @property
    def width(self) -> int:
        return len(self.rows[0])

    @property
    def height(self) -> int:
        return len(self.rows)

    def __post_init__(self) -> None:
        if not self.rows or not self.rows[0]:
            raise ValueError("maze cannot be empty")
        if any(len(row) != self.width for row in self.rows):
            raise ValueError("maze rows must have equal width")
        if self.rows[self.start[1]][self.start[0]] == "#":
            raise ValueError("maze start cannot be a wall")
        if self.rows[self.goal[1]][self.goal[0]] == "#":
            raise ValueError("maze goal cannot be a wall")


def generate_maze(width: int, height: int, *, seed: int = 0) -> MazeLevel:
    """Generate a connected odd-sized perfect maze with depth-first carving."""

    if width < 5 or height < 5 or width % 2 == 0 or height % 2 == 0:
        raise ValueError("maze dimensions must be odd and at least 5")
    rng = random.Random(seed)
    cells = [["#" for _ in range(width)] for _ in range(height)]
    start = (1, 1)
    cells[1][1] = "."
    stack = [start]
    while stack:
        x, y = stack[-1]
        choices = []
        for dx, dy in ((0, -2), (2, 0), (0, 2), (-2, 0)):
            nx, ny = x + dx, y + dy
            if 0 < nx < width - 1 and 0 < ny < height - 1:
                if cells[ny][nx] == "#":
                    choices.append((nx, ny, dx, dy))
        if not choices:
            stack.pop()
            continue
        nx, ny, dx, dy = rng.choice(choices)
        cells[y + dy // 2][x + dx // 2] = "."
        cells[ny][nx] = "."
        stack.append((nx, ny))
    goal = (width - 2, height - 2)
    return MazeLevel(tuple("".join(row) for row in cells), start, goal)


class MazeGenerationEnvironment(ArtifactEnv[Mapping[str, Any], int, MazeLevel]):
    """A one-step generator that selects among reproducible maze candidates."""

    def __init__(
        self,
        width: int = 9,
        height: int = 9,
        candidate_count: int = 4,
    ) -> None:
        if candidate_count < 2:
            raise ValueError("candidate_count must be at least two")
        self.width = width
        self.height = height
        self.candidate_count = candidate_count
        super().__init__(
            gym.spaces.Dict(
                {
                    "candidate_seeds": gym.spaces.Box(
                        low=0,
                        high=np.iinfo(np.int64).max,
                        shape=(candidate_count,),
                        dtype=np.int64,
                    )
                }
            ),
            gym.spaces.Discrete(candidate_count),
        )
        self._seeds = tuple(range(candidate_count))

    def _reset(self, options):
        base = 0 if self.reset_seed is None else int(self.reset_seed)
        self._seeds = tuple(base + index for index in range(self.candidate_count))
        return {"candidate_seeds": np.asarray(self._seeds, dtype=np.int64)}, {}

    def _step(self, action):
        index = int(action)
        selected = generate_maze(
            self.width,
            self.height,
            seed=self._seeds[index],
        )
        observation = {"candidate_seeds": np.asarray(self._seeds, dtype=np.int64)}
        info = self._publish_artifact(
            selected,
            {"selected_seed": self._seeds[index]},
            artifact_id=f"maze-seed-{self._seeds[index]}",
        )
        return observation, 0.0, True, False, info


class MazeEnvironment(DecisionEnv[Mapping[str, Any], int]):
    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        level: Optional[MazeLevel] = None,
        max_steps: int = 512,
        *,
        render_mode: Optional[str] = None,
    ):
        self.default_level = level or generate_maze(9, 9)
        self.max_steps = max_steps
        self.level = self.default_level
        self.position = self.level.start
        self.steps = 0
        super().__init__(
            gym.spaces.Dict(
                {
                    "position": gym.spaces.MultiDiscrete(
                        [self.level.width, self.level.height]
                    ),
                    "board": gym.spaces.Box(
                        low=0,
                        high=3,
                        shape=(self.level.height, self.level.width),
                        dtype=np.uint8,
                    ),
                }
            ),
            gym.spaces.Discrete(4),
            render_mode=render_mode,
        )

    def _observation(self) -> Mapping[str, Any]:
        board = np.zeros((self.level.height, self.level.width), dtype=np.uint8)
        for y, row in enumerate(self.level.rows):
            for x, value in enumerate(row):
                if value == "#":
                    board[y, x] = 1
        gx, gy = self.level.goal
        px, py = self.position
        board[gy, gx] = 2
        board[py, px] = 3
        return {
            "position": np.asarray(self.position, dtype=np.int64),
            "board": board,
        }

    def _render_rows(self) -> Tuple[str, ...]:
        rows = [list(row) for row in self.level.rows]
        gx, gy = self.level.goal
        px, py = self.position
        rows[gy][gx] = "G"
        rows[py][px] = "*"
        return tuple("".join(row) for row in rows)

    def _reset(self, options):
        if options and "level" in options:
            supplied = options["level"]
            if (
                supplied.width != self.default_level.width
                or supplied.height != self.default_level.height
            ):
                raise ValueError("reset level must match the configured maze shape")
            self.level = supplied
        else:
            self.level = self.default_level
        self.position = self.level.start
        self.steps = 0
        return self._observation(), {}

    def _step(self, action):
        candidate = move(self.position, GridAction(int(action)))
        if (
            0 <= candidate[1] < self.level.height
            and 0 <= candidate[0] < self.level.width
            and self.level.rows[candidate[1]][candidate[0]] != "#"
        ):
            self.position = candidate
        self.steps += 1
        success = self.position == self.level.goal
        return (
            self._observation(),
            1.0 if success else -0.01,
            success,
            self.steps >= self.max_steps,
            {"success": success},
        )

    def render(self):
        if self.render_mode == "ansi":
            return "\n".join(self._render_rows())
        return None


__all__ = [
    "MazeEnvironment",
    "MazeGenerationEnvironment",
    "MazeLevel",
    "generate_maze",
]
