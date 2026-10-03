import asyncio

import gymnasium as gym

from decisionworld.policy import AsyncPolicy, PolicyDecision
from decisionworld.runtime import (
    TaggedTransition,
    consume_export,
    merge_rollouts,
    rollout,
)


class CountingPolicy(AsyncPolicy):
    def __init__(self):
        super().__init__(gym.spaces.Discrete(10), gym.spaces.Discrete(1))

    async def act(self, observation, *, info=None):
        return PolicyDecision(0, {"seen": observation})


class CountingPlayEnv(gym.Env):
    observation_space = gym.spaces.Discrete(10)
    action_space = gym.spaces.Discrete(1)

    def __init__(self):
        self.value = 0
        self.level = None

    def reset(self, *, seed=None, options=None):
        self.value = 0
        self.level = (options or {}).get("level")
        return self.value, {}

    def step(self, action):
        self.value += 1
        return self.value, 1.0, self.value == 2, False, {}

    def close(self):
        pass


class CountingGenerationEnv(gym.Env):
    observation_space = gym.spaces.Discrete(10)
    action_space = gym.spaces.Discrete(1)

    def reset(self, *, seed=None, options=None):
        self.value = 0
        return self.value, {}

    def step(self, action):
        self.value += 1
        return self.value, 0.0, self.value == 1, False, {}

    def export(self):
        return {"level": self.value}

    def close(self):
        pass


def test_rollout_yields_complete_transitions():
    async def run():
        values = []
        async for transition in rollout(CountingPlayEnv(), CountingPolicy()):
            values.append((transition.observation, transition.next_observation))
        return values

    assert asyncio.run(run()) == [(0, 1), (1, 2)]


def test_consume_export_returns_environment_output():
    async def run():
        return await consume_export(
            CountingGenerationEnv(),
            CountingPolicy(),
        )

    assert asyncio.run(run()) == {"level": 1}


def test_merge_rollouts_does_not_require_lockstep():
    async def stream(name, count):
        for index in range(count):
            await asyncio.sleep(0)
            yield name, index

    async def run():
        values = []
        async for tagged in merge_rollouts(
            play=stream("play", 3),
            edit=stream("edit", 1),
        ):
            assert isinstance(tagged, TaggedTransition)
            values.append(tagged.source)
        return values

    sources = asyncio.run(run())
    assert sources.count("play") == 3
    assert sources.count("edit") == 1


def test_merge_can_cancel_background_generation_when_play_finishes():
    closed = asyncio.Event()

    async def play():
        yield "play"

    async def edit():
        try:
            while True:
                await asyncio.sleep(0)
                yield "edit"
        finally:
            closed.set()

    async def run():
        values = [
            event
            async for event in merge_rollouts(
                stop_when="play",
                play=play(),
                edit=edit(),
            )
        ]
        await asyncio.wait_for(closed.wait(), timeout=1)
        return values

    assert asyncio.run(run())
