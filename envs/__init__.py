from __future__ import annotations

from typing import Any, Callable, Dict

from decisiongym import DecisionWrapper
from envs.grid import GridAction, render_grid_rgb
from envs.gym_presets import make_cartpole_env, make_gym_env
from envs.mario import MARIO_ACTIONS, MarioEnv, PlayerAction, make_mario_env
from envs.maze import (
    MazeEnv,
    MazeLevel,
    generate_maze,
    make_maze_env,
    maze_teacher_probs,
)
from envs.snake import SnakeEnv, SnakeLevel, make_snake_env, snake_teacher_probs
from envs.sokoban import (
    DEFAULT_LEVEL as DEFAULT_SOKOBAN_LEVEL,
    SokobanEnv,
    SokobanLevel,
    make_sokoban_env,
    sokoban_teacher_probs,
)

ENV_REGISTRY: Dict[str, Callable[..., DecisionWrapper]] = {
    "snake": make_snake_env,
    "maze": make_maze_env,
    "sokoban": make_sokoban_env,
    "mario": make_mario_env,
    "cartpole": make_cartpole_env,
}


def make_env(name: str, **kwargs: Any) -> DecisionWrapper:
    """Create a registered DecisionWrapper environment by name."""

    key = name.strip().lower()
    if key not in ENV_REGISTRY:
        available = ", ".join(sorted(ENV_REGISTRY))
        raise KeyError(f"Unknown env {name!r}. Available: {available}")
    return ENV_REGISTRY[key](**kwargs)


__all__ = [
    "DEFAULT_SOKOBAN_LEVEL",
    "ENV_REGISTRY",
    "GridAction",
    "MARIO_ACTIONS",
    "MarioEnv",
    "MazeEnv",
    "MazeLevel",
    "PlayerAction",
    "SnakeEnv",
    "SnakeLevel",
    "SokobanEnv",
    "SokobanLevel",
    "generate_maze",
    "make_cartpole_env",
    "make_env",
    "make_gym_env",
    "make_mario_env",
    "make_maze_env",
    "make_snake_env",
    "make_sokoban_env",
    "maze_teacher_probs",
    "render_grid_rgb",
    "snake_teacher_probs",
    "sokoban_teacher_probs",
]
