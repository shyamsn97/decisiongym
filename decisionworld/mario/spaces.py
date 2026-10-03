from __future__ import annotations

import gymnasium as gym
import numpy as np

from decisionworld.mario.types import MarioConfig, PlayerAction


def make_unbounded_counter_space() -> gym.spaces.Box:
    """Return a scalar int64 space for practical unbounded coordinates."""

    return gym.spaces.Box(
        low=np.int64(0),
        high=np.iinfo(np.int64).max,
        shape=(),
        dtype=np.int64,
    )


def make_player_space(config: MarioConfig) -> gym.spaces.Dict:
    return gym.spaces.Dict(
        {
            "chunk_x": make_unbounded_counter_space(),
            "position": gym.spaces.Box(
                low=np.array([0.0, 0.0], dtype=np.float32),
                high=np.array(
                    [config.chunk_width, config.level_height],
                    dtype=np.float32,
                ),
                dtype=np.float32,
            ),
            "velocity": gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(2,),
                dtype=np.float32,
            ),
            "power": gym.spaces.Discrete(3),
            "on_ground": gym.spaces.Discrete(2),
        }
    )


_ASCII = "".join(chr(code) for code in range(32, 127))


def make_viewport_space(config: MarioConfig) -> gym.spaces.Tuple:
    """A full-height ASCII frame. The middle column is Mario's column."""

    row = gym.spaces.Text(
        min_length=config.viewport_width,
        max_length=config.viewport_width,
        charset=_ASCII,
    )
    return gym.spaces.Tuple(tuple(row for _ in range(config.level_height)))


def make_play_observation_space(config: MarioConfig) -> gym.spaces.Dict:
    return gym.spaces.Dict(
        {
            "player": make_player_space(config),
            "viewport": make_viewport_space(config),
            "tick": make_unbounded_counter_space(),
        }
    )


def make_play_action_space() -> gym.spaces.Discrete:
    return gym.spaces.Discrete(len(PlayerAction))


def make_edit_observation_space(config: MarioConfig) -> gym.spaces.Dict:
    return gym.spaces.Dict(
        {
            "level_window": gym.spaces.MultiDiscrete(
                np.full(
                    (config.level_height, config.context_width),
                    config.num_tiles,
                    dtype=np.int64,
                ),
                dtype=np.int64,
            ),
            "target_chunk": make_unbounded_counter_space(),
            "target_offset": gym.spaces.Discrete(config.chunk_width),
            "player": make_player_space(config),
            "playing": gym.spaces.Discrete(2),
        }
    )


def make_edit_action_space(config: MarioConfig) -> gym.spaces.Dict:
    return gym.spaces.Dict(
        {
            "target_chunk": make_unbounded_counter_space(),
            "target_offset": gym.spaces.Discrete(config.chunk_width),
            "tiles": gym.spaces.MultiDiscrete(
                np.full(
                    (config.level_height, config.batch_width),
                    config.num_tiles,
                    dtype=np.int64,
                ),
                dtype=np.int64,
            ),
        }
    )
