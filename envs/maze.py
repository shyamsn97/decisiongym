from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np

from decisiongym import DecisionWrapper
from envs.grid import GridAction, Point, move, neighbors, render_grid_rgb

MAZE_ACTIONS = {
    0: "Move up",
    1: "Move right",
    2: "Move down",
    3: "Move left",
}

MAZE_PALETTE = {
    0: (230, 232, 238),  # open
    1: (40, 44, 54),  # wall
    2: (245, 195, 55),  # goal
    3: (65, 145, 245),  # player
}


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


def generate_maze(width: int = 9, height: int = 9, *, seed: int = 0) -> MazeLevel:
    """Generate a connected odd-sized perfect maze via depth-first carving."""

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
            if 0 < nx < width - 1 and 0 < ny < height - 1 and cells[ny][nx] == "#":
                choices.append((nx, ny, dx, dy))
        if not choices:
            stack.pop()
            continue
        nx, ny, dx, dy = rng.choice(choices)
        cells[y + dy // 2][x + dx // 2] = "."
        cells[ny][nx] = "."
        stack.append((nx, ny))
    return MazeLevel(
        tuple("".join(row) for row in cells), start, (width - 2, height - 2)
    )


class MazeEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "ansi"]}

    def __init__(
        self,
        level: Optional[MazeLevel] = None,
        *,
        max_steps: int = 100,
        render_mode: Optional[str] = "rgb_array",
    ) -> None:
        super().__init__()
        self.default_level = level or generate_maze(9, 9)
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.level = self.default_level
        self.position = self.level.start
        self.steps = 0
        self.observation_space = gym.spaces.Dict(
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
        )
        self.action_space = gym.spaces.Discrete(4)

    def _board(self) -> np.ndarray:
        board = np.zeros((self.level.height, self.level.width), dtype=np.uint8)
        for y, row in enumerate(self.level.rows):
            for x, ch in enumerate(row):
                if ch == "#":
                    board[y, x] = 1
        gx, gy = self.level.goal
        px, py = self.position
        board[gy, gx] = 2
        board[py, px] = 3
        return board

    def _obs(self) -> Dict[str, Any]:
        return {
            "position": np.asarray(self.position, dtype=np.int64),
            "board": self._board(),
        }

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        super().reset(seed=seed)
        self.level = (options or {}).get("level", self.default_level)
        self.position = self.level.start
        self.steps = 0
        return self._obs(), {}

    def step(
        self, action: int
    ) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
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
            self._obs(),
            1.0 if success else -0.01,
            success,
            self.steps >= self.max_steps,
            {"success": success},
        )

    def render(self):
        if self.render_mode == "rgb_array":
            return render_grid_rgb(self._board(), MAZE_PALETTE, tile_size=18)
        if self.render_mode == "ansi":
            rows = [list(r) for r in self.level.rows]
            gx, gy = self.level.goal
            px, py = self.position
            rows[gy][gx] = "G"
            rows[py][px] = "*"
            return "\n".join("".join(r) for r in rows)
        return None


def maze_teacher_probs(level: MazeLevel, position: Point) -> List[float]:
    """Shortest-path soft teacher distribution over [UP, RIGHT, DOWN, LEFT]."""

    distances: Dict[Point, int] = {level.goal: 0}
    queue = deque([level.goal])
    while queue:
        pt = queue.popleft()
        for _, cand in neighbors(pt, level.width, level.height):
            if level.rows[cand[1]][cand[0]] != "#" and cand not in distances:
                distances[cand] = distances[pt] + 1
                queue.append(cand)
    values = [
        (
            0.0
            if distances.get(move(position, action)) is None
            else 1.0 / (1.0 + distances[move(position, action)])
        )
        for action in GridAction
    ]
    total = sum(values)
    return [0.25] * 4 if total == 0 else [v / total for v in values]


def make_maze_env(
    *,
    width: int = 9,
    height: int = 9,
    level_seed: int = 0,
    level: Optional[MazeLevel] = None,
    max_steps: int = 100,
    image_size: Optional[Tuple[int, int]] = (168, 168),
) -> DecisionWrapper:
    """Create a multimodal procedural Maze env wrapped with DecisionWrapper."""

    resolved = level or generate_maze(width, height, seed=level_seed)
    base = MazeEnv(level=resolved, max_steps=max_steps, render_mode="rgb_array")
    return DecisionWrapper(
        base,
        instruction=(
            "You are navigating a maze. The blue square is you, dark squares "
            "are walls, and the yellow square is the goal. Reach the goal."
        ),
        actions=MAZE_ACTIONS,
        image_size=image_size,
    )


__all__ = [
    "MAZE_ACTIONS",
    "MazeEnv",
    "MazeLevel",
    "generate_maze",
    "make_maze_env",
    "maze_teacher_probs",
]
