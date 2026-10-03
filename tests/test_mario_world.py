import gymnasium as gym
import numpy as np

from decisionworld.mario import (
    MarioConfig,
    MarioGenerationEnvironment,
    MarioPlayEnvironment,
    PlayerAction,
    RollingLevel,
)


def player_observation(config):
    return {
        "player": {
            "chunk_x": np.int64(0),
            "position": np.zeros(2, dtype=np.float32),
            "velocity": np.zeros(2, dtype=np.float32),
            "power": np.int64(0),
            "on_ground": np.int64(1),
        },
        "viewport": tuple(
            "-" * config.viewport_width for _ in range(config.level_height)
        ),
        "tick": np.int64(0),
    }


class Backend:
    def __init__(self, config):
        self.config = config
        self.state = None
        self.closed = False

    def reset(self, state, *, seed=None, options=None):
        self.state = state
        return player_observation(self.config), {
            "seed": seed,
            "options": options,
        }

    def step(self, action):
        return player_observation(self.config), float(action), False, False, {}

    def close(self):
        self.closed = True


def test_play_and_edit_environments_share_injected_state():
    config = MarioConfig()
    state = RollingLevel(
        np.zeros((config.level_height, config.chunk_width), dtype=np.int64),
        config,
    )
    backend = Backend(config)
    play = MarioPlayEnvironment(backend, state)
    edit = MarioGenerationEnvironment(state, max_patches=1)

    assert play.state is state
    assert edit.state is state

    edit_observation, _ = edit.reset()
    tiles = np.ones(
        (config.level_height, config.batch_width),
        dtype=np.int64,
    )
    _, _, terminated, _, _ = edit.step(
        {
            "target_chunk": edit_observation["target_chunk"],
            "target_offset": edit_observation["target_offset"],
            "tiles": tiles,
        }
    )

    assert terminated
    assert state.frontier_column == config.chunk_width + config.batch_width
    play.reset()
    assert backend.state is state


def test_mario_environments_are_ordinary_gym_environments():
    config = MarioConfig()
    state = RollingLevel(
        np.zeros((config.level_height, config.chunk_width), dtype=np.int64),
        config,
    )
    play = MarioPlayEnvironment(Backend(config), state)
    edit = MarioGenerationEnvironment(state)

    assert isinstance(play, gym.Env)
    assert isinstance(edit, gym.Env)
    assert play.action_space.contains(PlayerAction.RIGHT_JUMP)
    assert edit.observation_space.contains(edit.reset()[0])


def test_play_environment_uses_backend_pixel_observation_space():
    config = MarioConfig()
    pixels = np.zeros((240, 256, 3), dtype=np.uint8)

    class PixelBackend(Backend):
        observation_space = gym.spaces.Box(0, 255, shape=pixels.shape, dtype=np.uint8)

        def reset(self, state, *, seed=None, options=None):
            self.state = state
            return pixels, {}

        def step(self, action):
            return pixels, 0.0, False, False, {}

    play = MarioPlayEnvironment(
        PixelBackend(config),
        np.zeros((config.level_height, config.chunk_width), dtype=np.int64),
        config=config,
    )

    observation, _ = play.reset()
    assert play.observation_space is PixelBackend.observation_space
    assert observation is pixels


def test_generation_exports_domain_native_level_array():
    config = MarioConfig()
    state = RollingLevel(
        np.zeros((config.level_height, config.chunk_width), dtype=np.int64),
        config,
    )
    edit = MarioGenerationEnvironment(state)

    output = edit.export()

    assert isinstance(output, np.ndarray)
    assert np.array_equal(output, state.snapshot())


def test_play_can_reset_from_exported_output():
    config = MarioConfig()
    original = np.zeros(
        (config.level_height, config.chunk_width),
        dtype=np.int64,
    )
    replacement = np.ones_like(original)
    backend = Backend(config)
    play = MarioPlayEnvironment(backend, original, config=config)

    play.reset(options={"level": replacement})

    assert np.array_equal(play.state.snapshot(), replacement)
