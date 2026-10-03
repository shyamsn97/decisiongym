from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

import gymnasium as gym
import numpy as np

from decisionworld.grid import GridAction, Point, in_bounds, move, render_grid
from decisionworld.world import DecisionEnv


@dataclass(frozen=True)
class SnakeLevel:
    width: int
    height: int
    snake: Tuple[Point, ...]
    food: Point


class SnakeEnvironment(DecisionEnv[Mapping[str, Any], int]):
    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        level: Optional[SnakeLevel] = None,
        *,
        max_steps: int = 500,
        render_mode: Optional[str] = None,
    ) -> None:
        self.default_level = level or SnakeLevel(
            9,
            9,
            ((4, 4), (3, 4), (2, 4)),
            (7, 7),
        )
        self.max_steps = max_steps
        super().__init__(
            gym.spaces.Dict(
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
                        shape=(
                            self.default_level.height,
                            self.default_level.width,
                        ),
                        dtype=np.uint8,
                    ),
                }
            ),
            gym.spaces.Discrete(4),
            render_mode=render_mode,
        )
        self._set_level(self.default_level)

    def _set_level(self, level: SnakeLevel) -> None:
        self.level = level
        self.snake = deque(level.snake)
        self.food = level.food
        self.steps = 0
        self.score = 0

    def _observation(self) -> Mapping[str, Any]:
        board = np.zeros((self.level.height, self.level.width), dtype=np.uint8)
        for x, y in tuple(self.snake)[1:]:
            board[y, x] = 1
        head_x, head_y = self.snake[0]
        food_x, food_y = self.food
        board[head_y, head_x] = 2
        board[food_y, food_x] = 3
        return {
            "head": np.asarray(self.snake[0], dtype=np.int64),
            "food": np.asarray(self.food, dtype=np.int64),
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
            raise ValueError("reset level must match the configured snake shape")
        self._set_level(level)
        return self._observation(), {}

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

    def _step(self, action):
        target = move(self.snake[0], GridAction(int(action)))
        grows = target == self.food
        occupied = set(self.snake if grows else tuple(self.snake)[:-1])
        dead = (
            not in_bounds(
                target,
                self.level.width,
                self.level.height,
            )
            or target in occupied
        )
        self.steps += 1
        if dead:
            return self._observation(), -1.0, True, False, {"success": False}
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
            self._observation(),
            reward,
            won,
            self.steps >= self.max_steps,
            {"score": self.score, "success": won},
        )

    def render(self):
        if self.render_mode == "ansi":
            return "\n".join(
                render_grid(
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


__all__ = [
    "SnakeEnvironment",
    "SnakeLevel",
]
