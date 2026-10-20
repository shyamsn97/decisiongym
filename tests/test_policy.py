import asyncio

import gymnasium as gym
import numpy as np
import pytest

from decisionworld.policy import (
    ActionProposal,
    ActionProposalPolicy,
    CategoricalActionPolicy,
    ExecutorAsyncPolicy,
    GreedyActionPolicy,
    InlineAsyncPolicy,
    InvalidPolicyActionError,
    Policy,
    PolicyDecision,
    PolicyInput,
    PolicyTrace,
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
        return StructuredAction(choice={"action": self.choice})

    async def aclose(self):
        pass


class ProposalPolicy(ActionProposalPolicy[int, int]):
    def __init__(self):
        super().__init__(gym.spaces.Discrete(4), gym.spaces.Discrete(4))
        self.reset_args = None
        self.closed = False

    def reset(self, *, seed=None, options=None):
        self.reset_args = (seed, options)

    async def propose(self, observation, *, info=None):
        return ActionProposal(
            provider_choice={"direction": "left", "speed": "slow"},
            probabilities={
                "direction": {"left": 0.1, "right": 0.9},
                "speed": {"slow": 0.75, "fast": 0.25},
            },
            decode=lambda choice: (
                (2 if choice["direction"] == "right" else 0)
                + (1 if choice["speed"] == "fast" else 0)
            ),
            info={"proposal": observation},
        )

    async def aclose(self):
        self.closed = True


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


def test_greedy_action_policy_selects_modes_and_forwards_lifecycle():
    proposal_policy = ProposalPolicy()
    policy = GreedyActionPolicy(proposal_policy)

    policy.reset(seed=7, options={"episode": 2})
    decision = asyncio.run(policy.act(3))
    asyncio.run(policy.aclose())

    assert decision.action == 2
    assert decision.info["choice"] == {"direction": "right", "speed": "slow"}
    assert decision.info["provider_choice"] == {
        "direction": "left",
        "speed": "slow",
    }
    assert decision.info["selection"] == "greedy"
    assert proposal_policy.reset_args == (7, {"episode": 2})
    assert proposal_policy.closed


def test_categorical_action_policy_is_seeded_and_reports_distribution_stats():
    policy = CategoricalActionPolicy(ProposalPolicy(), temperature=0.8)

    policy.reset(seed=11)
    first = asyncio.run(policy.act(1))
    policy.reset(seed=11)
    second = asyncio.run(policy.act(1))

    assert first.action == second.action
    assert first.info["choice"] == second.info["choice"]
    assert first.info["selection"] == "categorical"
    assert first.info["temperature"] == 0.8
    assert first.info["log_probability"] <= 0
    assert first.info["entropy"] > 0


def test_categorical_action_policy_rejects_invalid_temperature():
    with pytest.raises(ValueError, match="temperature"):
        CategoricalActionPolicy(ProposalPolicy(), temperature=0)


def test_categorical_policy_attaches_trace_from_policy_input():
    class TrainableProposal(ProposalPolicy):
        async def propose(self, observation, *, info=None):
            return ActionProposal(
                provider_choice={"action": "left"},
                probabilities={"action": {"left": 0.25, "right": 0.75}},
                decode=lambda choice: {"left": 0, "right": 1}[choice["action"]],
                info={
                    "policy_input": PolicyInput(
                        input_ids=(10, 11),
                        answer_token_index=1,
                        label_token_ids=(20, 21),
                        option_ids=("left", "right"),
                    ),
                    "model_version": "checkpoint-1",
                },
            )

    policy = CategoricalActionPolicy(TrainableProposal())
    policy.reset(seed=4)
    decision = asyncio.run(policy.act(1))

    trace = decision.info["training"]
    assert isinstance(trace, PolicyTrace)
    assert trace.policy_input.option_ids == ("left", "right")
    assert trace.selected_option == decision.action
    assert trace.probabilities == pytest.approx((0.25, 0.75))
    assert trace.log_probability == pytest.approx(
        np.log(trace.probabilities[trace.selected_option])
    )


def test_policy_input_rejects_mismatched_options():
    with pytest.raises(ValueError, match="equal length"):
        PolicyInput(
            input_ids=(1,),
            answer_token_index=0,
            label_token_ids=(2, 3),
            option_ids=("left",),
        )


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
    assert client.calls[0]["fields"]["action"].instructions == "Balance the pole."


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
