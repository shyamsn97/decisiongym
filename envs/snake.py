from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np

from decisiongym import DecisionWrapper
from envs.grid import (
    GridAction,
    Point,
    in_bounds,
    move,
    neighbors,
    render_grid_ascii,
    render_grid_rgb,
)

SNAKE_ACTIONS = {
    0: "Move up",
    1: "Move right",
    2: "Move down",
    3: "Move left",
}

SNAKE_PALETTE = {
    0: (24, 28, 36),
    1: (64, 180, 96),
    2: (120, 240, 140),
    3: (235, 75, 75),
}


@dataclass(frozen=True)
class SnakeLevel:
    width: int
    height: int
    snake: Tuple[Point, ...]
    food: Point


class SnakeEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "ansi"]}

    def __init__(
        self,
        level: Optional[SnakeLevel] = None,
        *,
        max_steps: int = 200,
        render_mode: Optional[str] = "rgb_array",
    ) -> None:
        super().__init__()
        self.default_level = level or SnakeLevel(
            9,
            9,
            ((4, 4), (3, 4), (2, 4)),
            (7, 7),
        )
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.observation_space = gym.spaces.Dict(
            {
                "head": gym.spaces.MultiDiscrete(
                    [self.default_level.width, self.default_level.height]
                ),
                "food": gym.spaces.MultiDiscrete(
                    [self.default_level.width, self.default_level.height]
                ),
                "board": gym.spaces.Box(
                    low=0,
                    high=3,
                    shape=(self.default_level.height, self.default_level.width),
                    dtype=np.uint8,
                ),
            }
        )
        self.action_space = gym.spaces.Discrete(4)
        self._set_level(self.default_level)

    def _set_level(self, level: SnakeLevel) -> None:
        self.level = level
        self.snake: deque[Point] = deque(level.snake)
        self.food = level.food
        self.steps = 0
        self.score = 0

    def _board(self) -> np.ndarray:
        board = np.zeros((self.level.height, self.level.width), dtype=np.uint8)
        for x, y in tuple(self.snake)[1:]:
            board[y, x] = 1
        hx, hy = self.snake[0]
        fx, fy = self.food
        board[hy, hx] = 2
        board[fy, fx] = 3
        return board

    def _obs(self) -> Dict[str, Any]:
        return {
            "head": np.asarray(self.snake[0], dtype=np.int64),
            "food": np.asarray(self.food, dtype=np.int64),
            "board": self._board(),
        }

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        super().reset(seed=seed)
        level = (options or {}).get("level", self.default_level)
        self._set_level(level)
        return self._obs(), {}

    def _new_food(self) -> Point:
        free = [
            (x, y)
            for y in range(self.level.height)
            for x in range(self.level.width)
            if (x, y) not in self.snake
        ]
        if not free:
            return self.snake[0]
        return free[int(self.np_random.integers(len(free)))]

    def step(
        self, action: int
    ) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        target = move(self.snake[0], GridAction(int(action)))
        grows = target == self.food
        occupied = set(self.snake if grows else tuple(self.snake)[:-1])
        dead = (
            not in_bounds(target, self.level.width, self.level.height)
            or target in occupied
        )
        self.steps += 1
        if dead:
            return (
                self._obs(),
                -1.0,
                True,
                False,
                {"score": self.score, "success": False},
            )
        self.snake.appendleft(target)
        reward = -0.01
        if grows:
            reward = 1.0
            self.score += 1
            self.food = self._new_food()
        else:
            self.snake.pop()
        won = len(self.snake) == self.level.width * self.level.height
        return (
            self._obs(),
            reward,
            won,
            self.steps >= self.max_steps,
            {"score": self.score, "success": won},
        )

    def render(self):
        if self.render_mode == "rgb_array":
            return render_grid_rgb(self._board(), SNAKE_PALETTE, tile_size=18)
        if self.render_mode == "ansi":
            return "\n".join(
                render_grid_ascii(
                    self.level.width,
                    self.level.height,
                    (
                        (tuple(self.snake)[1:], "o"),
                        ((self.snake[0],), "H"),
                        ((self.food,), "*"),
                    ),
                )
            )
        return None


def _reachable_area(
    width: int,
    height: int,
    start: Point,
    blocked: Sequence[Point],
) -> int:
    blocked_set = set(blocked)
    seen = {start}
    queue = deque([start])
    while queue:
        pt = queue.popleft()
        for _, nxt in neighbors(pt, width, height):
            if nxt not in blocked_set and nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return len(seen)


def snake_teacher_probs(
    level: SnakeLevel,
    snake: Sequence[Point],
    food: Point,
) -> List[float]:
    """Soft teacher distribution over [UP, RIGHT, DOWN, LEFT] for SFT."""

    scores: List[float] = []
    for action in GridAction:
        target = move(snake[0], action)
        occupied = set(snake[:-1])
        if not in_bounds(target, level.width, level.height) or target in occupied:
            scores.append(-100.0)
            continue
        area = _reachable_area(
            level.width, level.height, target, tuple(occupied - {target})
        )
        dist = abs(target[0] - food[0]) + abs(target[1] - food[1])
        scores.append(area / (level.width * level.height) - 0.05 * dist)
    maximum = max(scores)
    weights = [math.exp(s - maximum) if s > -50.0 else 0.0 for s in scores]
    total = sum(weights) or 1.0
    return [w / total for w in weights]


def make_snake_env(
    *,
    level: Optional[SnakeLevel] = None,
    max_steps: int = 200,
    image_size: Optional[Tuple[int, int]] = (168, 168),
) -> DecisionWrapper:
    """Create a multimodal Snake env wrapped with DecisionWrapper."""

    base = SnakeEnv(level=level, max_steps=max_steps, render_mode="rgb_array")
    return DecisionWrapper(
        base,
        instruction=(
            "You are playing Snake. The bright green square is your head, "
            "green squares are your body, and the red square is food. "
            "Move toward the food without hitting walls or your body."
        ),
        actions=SNAKE_ACTIONS,
        image_size=image_size,
    )


__all__ = [
    "SNAKE_ACTIONS",
    "SnakeEnv",
    "SnakeLevel",
    "make_snake_env",
    "snake_teacher_probs",
]
