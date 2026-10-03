import asyncio

import numpy as np

from decisionworld import (
    LevelCandidate,
    MarioConfig,
    MarioGenerationPolicy,
    StaticLevelCandidateSource,
    StructuredAction,
    StructuredActionClient,
)
from decisionworld.mario.spaces import (
    make_edit_action_space,
    make_edit_observation_space,
)


class FakeActionClient(StructuredActionClient):
    def __init__(self, choice):
        self.choice = choice
        self.calls = []

    async def choose(self, **kwargs):
        self.calls.append(kwargs)
        return StructuredAction(
            choice=self.choice,
            info={"provider": "fake"},
        )


def make_observation(config):
    return {
        "level_window": np.zeros(
            (config.level_height, config.context_width),
            dtype=np.int64,
        ),
        "target_chunk": np.int64(4),
        "target_offset": np.int64(12),
        "player": {
            "chunk_x": np.int64(3),
            "position": np.array([8.0, 12.0], dtype=np.float32),
            "velocity": np.array([1.0, 0.0], dtype=np.float32),
            "power": np.int64(1),
            "on_ground": np.int64(1),
        },
        "playing": np.int64(1),
    }


def test_generation_policy_asks_jev_to_select_and_preserves_target():
    config = MarioConfig()
    safe = np.zeros(
        (config.level_height, config.batch_width),
        dtype=np.int64,
    )
    challenge = np.ones_like(safe)
    client = FakeActionClient("challenge")
    source = StaticLevelCandidateSource(
        [
            LevelCandidate(
                key="safe",
                tiles=safe,
                description="Flat and safe",
                preview=("-" * config.batch_width,),
                motif="flat",
                difficulty=0.1,
                tags=("recovery",),
            ),
            LevelCandidate(
                key="challenge",
                tiles=challenge,
                description="A small obstacle",
                preview=("XXXXXXXX",),
                motif="obstacle",
                difficulty=0.5,
                tags=("challenge",),
            ),
        ]
    )
    policy = MarioGenerationPolicy(
        make_edit_observation_space(config),
        make_edit_action_space(config),
        client=client,
        source=source,
    )

    decision = asyncio.run(policy.act(make_observation(config)))

    assert decision.action["target_chunk"] == 4
    assert decision.action["target_offset"] == 12
    assert np.array_equal(decision.action["tiles"], challenge)
    assert decision.info["candidate"] == "challenge"
    assert client.calls[0]["criteria"] == {
        "safe": {
            "description": "Flat and safe",
            "preview": ["--------"],
            "motif": "flat",
            "difficulty": 0.1,
            "tags": ["recovery"],
        },
        "challenge": {
            "description": "A small obstacle",
            "preview": ["XXXXXXXX"],
            "motif": "obstacle",
            "difficulty": 0.5,
            "tags": ["challenge"],
        },
    }

    asyncio.run(
        policy.act(
            make_observation(config),
            info={"recent_deaths": 2},
        )
    )
    generation = client.calls[1]["state"]["generation"]
    assert generation["pacing_phase"] == "recovery"
    assert generation["avoid_motifs"] == ["obstacle"]
    assert generation["recent_patches"] == [
        {
            "candidate": "challenge",
            "motif": "obstacle",
            "difficulty": 0.5,
            "tags": ["challenge"],
        }
    ]

    policy.reset()
    asyncio.run(policy.act(make_observation(config)))
    assert client.calls[2]["state"]["generation"] == {
        "pacing_phase": "setup",
        "recent_patches": [],
        "avoid_motifs": [],
    }
