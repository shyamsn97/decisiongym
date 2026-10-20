import gymnasium as gym
import pytest

from decisionworld.wrappers import EpisodeRecorder


class CountingEnv(gym.Env):
    observation_space = gym.spaces.Discrete(4)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.value = 0
        return self.value, {"phase": "start"}

    def step(self, action):
        self.value += 1
        return (
            self.value,
            float(action + 1),
            self.value == 2,
            False,
            {"phase": f"step-{self.value}", "progress": self.value},
        )


def test_episode_recorder_captures_transitions_and_statistics():
    env = EpisodeRecorder(
        CountingEnv(),
        metrics=lambda transitions: {
            "max_progress": max(item.next_info["progress"] for item in transitions)
        },
    )
    observation, info = env.reset(seed=3)
    observation, _, terminated, truncated, info = env.step(0)
    assert not terminated
    observation, _, terminated, truncated, info = env.step(1)

    assert terminated and not truncated
    assert info["episode"] == {
        "return": 3.0,
        "length": 2,
        "max_progress": 2,
    }
    episode = env.pop_episode()
    assert episode.total_return == 3.0
    assert episode.length == 2
    assert episode.metrics == {"max_progress": 2}
    assert episode.transitions[0].observation == 0
    assert episode.transitions[0].info == {"phase": "start"}
    assert episode.transitions[0].action == 0
    assert episode.transitions[1].next_observation == 2
    assert episode.transitions[1].next_info["progress"] == 2


def test_episode_recorder_requires_completion_before_pop():
    env = EpisodeRecorder(CountingEnv())
    env.reset()

    with pytest.raises(RuntimeError, match="has not finished"):
        env.pop_episode()
