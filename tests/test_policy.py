import asyncio

import gymnasium as gym
import numpy as np
import pytest

from decisionworld.policy import (
    ExecutorAsyncPolicy,
    InlineAsyncPolicy,
    InvalidPolicyActionError,
    Policy,
    PolicyDecision,
    SyncPolicy,
    VisionPolicy,
)
from decisionworld.structured import StructuredAction
from decisionworld.wrappers import ActionSpec, DecisionWrapper


class RecordingPolicy(SyncPolicy[int, int]):
    def __init__(self):
        super().__init__(
            gym.spaces.Discrete(4),
            gym.spaces.Discrete(4),
        )
        self.reset_args = None
        self.closed = False

    def reset(self, *, seed=None, options=None):
        self.reset_args = (seed, options)

    def act(self, observation, *, info=None):
        return PolicyDecision(
            action=observation,
            info={"input_info": info},
        )

    def close(self):
        self.closed = True


class ChoiceClient:
    def __init__(self, choice):
        self.choice = choice
        self.calls = []

    async def choose(self, **kwargs):
        self.calls.append(kwargs)
        return StructuredAction(choice=self.choice)

    async def aclose(self):
        pass


def test_policy_decision_has_independent_default_info():
    first = PolicyDecision(action=1)
    second = PolicyDecision(action=2)

    assert first.info == {}
    assert second.info == {}
    assert first.info is not second.info


def test_invalid_policy_action_error_keeps_action():
    error = InvalidPolicyActionError(99)

    assert error.action == 99
    assert "99" in str(error)


def test_inline_async_policy_forwards_lifecycle_and_decisions():
    policy = RecordingPolicy()
    adapter = InlineAsyncPolicy(policy)

    adapter.reset(seed=7, options={"episode": "test"})
    decision = asyncio.run(adapter.act(2, info={"tick": 3}))
    asyncio.run(adapter.aclose())

    assert adapter.observation_space is policy.observation_space
    assert adapter.action_space is policy.action_space
    assert policy.reset_args == (7, {"episode": "test"})
    assert decision == PolicyDecision(
        action=2,
        info={"input_info": {"tick": 3}},
    )
    assert policy.closed


def test_executor_async_policy_runs_and_forwards_close():
    policy = RecordingPolicy()
    adapter = ExecutorAsyncPolicy(policy)

    decision = asyncio.run(adapter.act(1))
    asyncio.run(adapter.aclose())

    assert decision.action == 1
    assert policy.closed


def test_choice_policy_uses_environment_observation_directly():
    client = ChoiceClient("right")
    policy = Policy(
        gym.spaces.Dict({"x": gym.spaces.Discrete(4)}),
        gym.spaces.Discrete(2),
        client=client,
        instructions="Choose.",
        criteria={"left": "Move left", "right": "Move right"},
        decode={"left": 0, "right": 1}.__getitem__,
    )

    decision = asyncio.run(policy.act({"x": 2}))

    assert decision.action == 1
    assert client.calls[0]["state"] == {"x": 2}


def test_vision_choice_policy_encodes_pixel_observation():
    pytest.importorskip("PIL")
    client = ChoiceClient("jump")
    policy = VisionPolicy(
        gym.spaces.Box(0, 255, shape=(4, 5, 3), dtype=np.uint8),
        gym.spaces.Discrete(2),
        client=client,
        instructions="Choose.",
        criteria={"wait": "Wait", "jump": "Jump"},
        decode={"wait": 0, "jump": 1}.__getitem__,
    )

    decision = asyncio.run(policy.act(np.zeros((4, 5, 3), dtype=np.uint8)))

    assert decision.action == 1
    image = client.calls[0]["state"]
    assert image.messages[0]["content"][0]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )


def test_policy_from_env_reads_decision_wrapper_through_outer_wrappers():
    client = ChoiceClient("right")
    env = DecisionWrapper(
        gym.make("CartPole-v1"),
        instructions="Balance the pole.",
        actions={
            "left": ActionSpec(0, "Push left"),
            "right": ActionSpec(1, "Push right"),
        },
    )
    env = gym.wrappers.RecordEpisodeStatistics(env)
    policy = Policy.from_env(env, client=client)
    observation, info = env.reset(seed=5)

    decision = asyncio.run(policy.act(observation, info=info))

    assert decision.action == 1
    assert client.calls[0]["instructions"] == "Balance the pole."


def test_vision_policy_converts_frame_stack_to_ordered_images():
    pytest.importorskip("PIL")

    class PixelEnv(gym.Env):
        observation_space = gym.spaces.Box(0, 255, shape=(4, 5, 3), dtype=np.uint8)
        action_space = gym.spaces.Discrete(2)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros((4, 5, 3), dtype=np.uint8), {}

        def step(self, action):
            return (
                np.ones((4, 5, 3), dtype=np.uint8),
                0.0,
                False,
                False,
                {},
            )

    client = ChoiceClient("move")
    env = DecisionWrapper(
        PixelEnv(),
        instructions="Choose from the frame history.",
        actions={
            "wait": ActionSpec(0, "Wait"),
            "move": ActionSpec(1, "Move"),
        },
    )
    env = gym.wrappers.FrameStackObservation(env, stack_size=3)
    policy = VisionPolicy.from_env(env, client=client)
    observation, info = env.reset()

    decision = asyncio.run(policy.act(observation, info=info))

    content = client.calls[0]["state"].messages[0]["content"]
    assert decision.action == 1
    assert [item["type"] for item in content] == [
        "image_url",
        "image_url",
        "image_url",
        "text",
    ]
