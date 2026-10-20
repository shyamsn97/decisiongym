import asyncio

import gymnasium as gym

from decisionworld.policy import (
    AsyncPolicy,
    PolicyDecision,
    PolicyInput,
    PolicyTrace,
    SyncPolicy,
)
from decisionworld.trajectories import (
    collect_episode,
    collect_episode_async,
    collect_training_group_async,
)
from decisionworld.wrappers import EpisodeRecorder


class CounterEnv(gym.Env):
    observation_space = gym.spaces.Discrete(4)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.value = 0
        return self.value, {}

    def step(self, action):
        self.value += int(action)
        return self.value, 1.0, self.value >= 2, False, {}


class IncrementPolicy(SyncPolicy[int, int]):
    def __init__(self):
        super().__init__(gym.spaces.Discrete(4), gym.spaces.Discrete(2))

    def act(self, observation, *, info=None):
        return PolicyDecision(1, {"source": "sync"})


class AsyncIncrementPolicy(AsyncPolicy[int, int]):
    def __init__(self):
        super().__init__(gym.spaces.Discrete(4), gym.spaces.Discrete(2))

    async def act(self, observation, *, info=None):
        return PolicyDecision(1, {"source": "async"})


def test_sync_collector_records_generic_episode():
    episode = collect_episode(
        CounterEnv(),
        IncrementPolicy(),
        env_id="Counter-v0",
        run_id="run",
        episode_id="episode",
        seed=7,
    )

    assert episode.total_return == 2.0
    assert episode.terminated
    assert [item.step for item in episode.transitions] == [0, 1]
    assert episode.transitions[0].policy_info == {"source": "sync"}


def test_async_collector_uses_same_transition_schema():
    episode = asyncio.run(
        collect_episode_async(
            CounterEnv(),
            AsyncIncrementPolicy(),
            env_id="Counter-v0",
            run_id="run",
            episode_id="episode",
        )
    )

    assert episode.total_return == 2.0
    assert episode.transitions[-1].to_dict()["terminated"] is True


def test_training_group_uses_recorder_and_distinct_policy_seeds():
    seeds = []

    class TracedPolicy(AsyncPolicy[int, int]):
        def __init__(self):
            super().__init__(gym.spaces.Discrete(4), gym.spaces.Discrete(2))

        def reset(self, *, seed=None, options=None):
            seeds.append(seed)

        async def act(self, observation, *, info=None):
            policy_input = PolicyInput(
                input_ids=(1,),
                answer_token_index=0,
                label_token_ids=(2, 3),
                option_ids=("wait", "increment"),
            )
            return PolicyDecision(
                1,
                {
                    "training": PolicyTrace(
                        policy_input=policy_input,
                        selected_option=1,
                        log_probability=0.0,
                        probabilities=(0.0, 1.0),
                        model_version="model-1",
                    )
                },
            )

    group = asyncio.run(
        collect_training_group_async(
            lambda: EpisodeRecorder(CounterEnv()),
            TracedPolicy,
            env_seed=10,
            group_size=3,
        )
    )

    assert len(group) == 3
    assert len({episode.group_id for episode in group}) == 1
    assert seeds == [11, 12, 13]
    assert all(episode.episode.length == 2 for episode in group)
    assert all(len(episode.policy_traces) == 2 for episode in group)
