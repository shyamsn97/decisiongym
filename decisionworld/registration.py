from __future__ import annotations

import gymnasium as gym

ENVIRONMENTS = {
    "DecisionWorld/Maze-v0": "decisionworld.maze:MazeEnvironment",
    "DecisionWorld/MazeGeneration-v0": ("decisionworld.maze:MazeGenerationEnvironment"),
    "DecisionWorld/Snake-v0": "decisionworld.snake:SnakeEnvironment",
    "DecisionWorld/Sokoban-v0": "decisionworld.sokoban:SokobanEnvironment",
}


def register_envs() -> None:
    """Register self-contained DecisionWorld environments with Gymnasium."""

    for env_id, entry_point in ENVIRONMENTS.items():
        if env_id not in gym.registry:
            gym.register(id=env_id, entry_point=entry_point)


__all__ = ["ENVIRONMENTS", "register_envs"]
