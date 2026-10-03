import gymnasium as gym
from gymnasium.utils.env_checker import check_env

import decisionworld  # noqa: F401 - registers first-party environments
from decisionworld.maze import MazeEnvironment, MazeGenerationEnvironment
from decisionworld.snake import SnakeEnvironment
from decisionworld.sokoban import SokobanEnvironment


def test_first_party_environments_pass_gym_checker():
    for env in (
        MazeEnvironment(),
        MazeGenerationEnvironment(),
        SnakeEnvironment(),
        SokobanEnvironment(),
    ):
        check_env(env, skip_render_check=False)


def test_registered_environment_uses_standard_wrappers():
    env = gym.make("DecisionWorld/Maze-v0")
    env = gym.wrappers.FlattenObservation(env)
    env = gym.wrappers.RecordEpisodeStatistics(env)

    observation, info = env.reset(seed=4)
    observation, reward, terminated, truncated, info = env.step(1)

    assert len(observation.shape) == 1
    assert env.observation_space.contains(observation)
    assert isinstance(reward, float)
    assert not (terminated and truncated)


def test_all_registered_environments_can_be_created():
    for env_id in (
        "DecisionWorld/Maze-v0",
        "DecisionWorld/MazeGeneration-v0",
        "DecisionWorld/Snake-v0",
        "DecisionWorld/Sokoban-v0",
    ):
        env = gym.make(env_id)
        observation, _ = env.reset(seed=7)
        assert env.observation_space.contains(observation)
        env.close()


def test_first_party_environment_vectorizes():
    env = gym.vector.SyncVectorEnv(
        [
            lambda: gym.make("DecisionWorld/Maze-v0"),
            lambda: gym.make("DecisionWorld/Maze-v0"),
        ]
    )

    observations, infos = env.reset(seed=11)

    assert observations["position"].shape == (2, 2)
    assert env.num_envs == 2


def test_cartpole_frame_stack_remains_ordinary_gym():
    env = gym.make("CartPole-v1")
    env = gym.wrappers.FrameStackObservation(env, stack_size=4)

    observation, _ = env.reset(seed=1)

    assert observation.shape == (4, 4)
    assert env.observation_space.contains(observation)
