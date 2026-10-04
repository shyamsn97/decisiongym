import asyncio

import numpy as np

from decisionworld import (
    ActionHistory,
    CategoricalActionPolicy,
    GreedyActionPolicy,
    MarioConfig,
    MarioGenerationContext,
    MarioGenerationEnvironment,
    MarioGenerationPolicy,
    MarioSectionGenerationPolicy,
    RollingLevel,
    StructuredAction,
    StructuredActionClient,
    TileClass,
    rasterize_section_action,
)
from decisionworld.mario.spaces import (
    make_edit_action_space,
    make_edit_observation_space,
)


class FakeActionClient(StructuredActionClient):
    def __init__(self, choice, info=None):
        self.choice = choice
        self.info = info or {"provider": "fake"}
        self.calls = []

    async def choose(self, **kwargs):
        self.calls.append(kwargs)
        return StructuredAction(
            choice=self.choice,
            info=self.info,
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


def test_generation_policy_predicts_one_json_tile_mapping_and_preserves_target():
    config = MarioConfig(batch_width=1, context_width=5)
    choice = {
        f"row{row}": "ground" if row >= config.level_height - 2 else "empty"
        for row in range(config.level_height)
    }
    client = FakeActionClient(choice)
    demonstrations = [
        {
            "goal": "Test level",
            "previous_5_columns": ["-----"] * 14,
            "next_column": choice,
        }
    ]
    policy = MarioGenerationPolicy(
        make_edit_observation_space(config),
        make_edit_action_space(config),
        client=client,
        tile_classes={
            "empty": TileClass(0, "Empty sky", "-"),
            "ground": TileClass(1, "Solid ground", "X"),
        },
        demonstrations=demonstrations,
    )

    decision = asyncio.run(policy.act(make_observation(config)))

    assert decision.action["target_chunk"] == 4
    assert decision.action["target_offset"] == 12
    assert decision.action["tiles"].shape == (config.level_height, 1)
    assert decision.action["tiles"][:, 0].tolist() == [0] * 12 + [1, 1]
    assert decision.info["choice"] == choice
    assert set(client.calls[0]["fields"]) == set(choice)
    assert client.calls[0]["fields"]["row0"].criteria == {
        "empty": "Empty sky",
        "ground": "Solid ground",
    }
    assert client.calls[0]["state"]["level_window"][0] == "-----"
    assert client.calls[0]["state"]["tile_legend"] == {
        "empty": {"tile_id": 0, "symbol": "-", "meaning": "Empty sky"},
        "ground": {"tile_id": 1, "symbol": "X", "meaning": "Solid ground"},
    }
    assert client.calls[0]["state"]["guidance"].startswith(
        "Generate the complete next region"
    )
    assert client.calls[0]["state"]["demonstrations"] == demonstrations
    assert client.calls[0]["fields"]["row0"].instructions.startswith(
        "Supply the tile class for row 0, column 0"
    )

    context = {
        "pacing_phase": "recovery",
        "status": {"recent_deaths": 2},
    }
    recent_actions = [
        {
            "tile_window": ["-"] * 12 + ["X", "X"],
        }
    ]
    asyncio.run(
        policy.act(
            make_observation(config),
            info={
                "decisionworld": {
                    "generation": context,
                    "semantic_action_history": recent_actions,
                }
            },
        )
    )
    assert client.calls[1]["state"]["generation"] == context
    assert client.calls[1]["state"]["recent_actions"] == recent_actions
    assert "info" not in client.calls[1]["state"]

    policy.reset()
    asyncio.run(policy.act(make_observation(config)))
    assert client.calls[2]["state"]["generation"] == {}
    assert client.calls[2]["state"]["recent_actions"] == []


def test_generation_context_wrapper_owns_rollout_bookkeeping():
    config = MarioConfig()
    seed = np.zeros((config.level_height, config.batch_width), dtype=np.int64)
    deaths = {"recent_deaths": 0}
    environment = ActionHistory(
        MarioGenerationContext(
            MarioGenerationEnvironment(RollingLevel(seed, config)),
            status=lambda: deaths,
        ),
        size=2,
        encode=lambda _action: {
            "tile_window": ["-"],
        },
    )

    observation, info = environment.reset(seed=3)
    assert info["decisionworld"]["generation"] == {
        "pacing_phase": "setup",
        "status": {"recent_deaths": 0},
    }
    assert info["decisionworld"]["action_history"] == []

    action = {
        "target_chunk": observation["target_chunk"],
        "target_offset": observation["target_offset"],
        "tiles": np.zeros(
            (config.level_height, config.batch_width),
            dtype=np.int64,
        ),
    }
    observation, _, _, _, info = environment.step(action)
    assert info["decisionworld"]["generation"]["pacing_phase"] == "build"
    assert info["decisionworld"]["action_history"] == [
        {
            "tile_window": ["-"],
        }
    ]

    deaths["recent_deaths"] = 2
    action["target_chunk"] = observation["target_chunk"]
    action["target_offset"] = observation["target_offset"]
    _, _, _, _, info = environment.step(action)
    assert info["decisionworld"]["generation"]["pacing_phase"] == "recovery"


def test_generation_policy_predicts_direct_four_column_tile_region():
    config = MarioConfig(batch_width=4, context_width=5)
    choice = {
        (
            f"row{row}"
            if column == 0
            else f"row{row}_column{column}"
        ): ("ground" if row >= 12 else "empty")
        for column in range(4)
        for row in range(14)
    }
    client = FakeActionClient(choice)
    policy = MarioGenerationPolicy(
        make_edit_observation_space(config),
        make_edit_action_space(config),
        client=client,
        tile_classes={
            "empty": TileClass(0, "Empty", "-"),
            "ground": TileClass(1, "Ground", "X"),
        },
    )

    decision = asyncio.run(policy.act(make_observation(config)))

    assert len(client.calls[0]["fields"]) == 56
    assert decision.action["tiles"].shape == (14, 4)
    assert np.all(decision.action["tiles"][:12] == 0)
    assert np.all(decision.action["tiles"][12:] == 1)


def section_choice(**overrides):
    choice = {
        "section_1_type": "empty",
        "section_1_height": "height_0",
        "section_2_type": "empty",
        "section_2_height": "height_0",
    }
    choice.update(overrides)
    return choice


def test_section_rasterizer_emits_block_and_floating_block_sections():
    tile_ids = {
        "empty": 0,
        "ground": 1,
        "brick": 2,
        "enemy": 3,
        "pipe_top_left": 4,
        "pipe_top_right": 5,
        "pipe_left": 6,
        "pipe_right": 7,
        "coin": 8,
    }

    tiles = rasterize_section_action(
        section_choice(
            section_1_type="block",
            section_1_height="height_3",
            section_2_type="floating_block",
            section_2_height="height_6",
        ),
        height=14,
        tile_ids=tile_ids,
    )

    assert tiles.shape == (14, 4)
    assert np.all(tiles[11:, :2] == 1)
    assert tiles[7, 2:].tolist() == [2, 2]
    assert np.count_nonzero(tiles[:, 2:] == 2) == 2


def test_section_rasterizer_emits_complete_pipe_with_exact_height():
    tile_ids = {
        "empty": 0, "ground": 1, "brick": 2, "enemy": 3,
        "pipe_top_left": 4, "pipe_top_right": 5,
        "pipe_left": 6, "pipe_right": 7, "coin": 8,
    }
    tiles = rasterize_section_action(
        section_choice(
            section_1_type="pipe",
            section_1_height="height_3",
        ),
        height=14,
        tile_ids=tile_ids,
    )

    assert tiles[9, :2].tolist() == [4, 5]
    assert tiles[10:12, 0].tolist() == [6, 6]
    assert tiles[10:12, 1].tolist() == [7, 7]
    assert np.all(tiles[12:, :2] == 1)
    assert np.all(tiles[:, 2:] == 0)


def test_section_policy_sends_one_four_field_mapping():
    config = MarioConfig(batch_width=4, context_width=5)
    choice = section_choice(
        section_1_type="pipe",
        section_1_height="height_3",
        section_2_type="block",
        section_2_height="height_2",
    )
    client = FakeActionClient(choice)
    classes = {
        "empty": TileClass(0, "Empty", "-"),
        "ground": TileClass(1, "Ground", "X"),
        "brick": TileClass(2, "Brick", "S"),
        "enemy": TileClass(3, "Enemy", "E"),
        "pipe_top_left": TileClass(4, "Pipe top left", "<"),
        "pipe_top_right": TileClass(5, "Pipe top right", ">"),
        "pipe_left": TileClass(6, "Pipe left", "["),
        "pipe_right": TileClass(7, "Pipe right", "]"),
        "coin": TileClass(8, "Coin", "o"),
    }
    base_policy = MarioSectionGenerationPolicy(
        make_edit_observation_space(config),
        make_edit_action_space(config),
        client=client,
        tile_classes=classes,
    )
    policy = GreedyActionPolicy(base_policy)

    decision = asyncio.run(policy.act(make_observation(config)))

    assert set(client.calls[0]["fields"]) == set(choice)
    assert len(client.calls[0]["fields"]) == 4
    assert decision.info["choice"] == {
        "section_1": {"type": "pipe", "height": 3},
        "section_2": {"type": "block", "height": 2},
    }
    assert decision.action["tiles"].shape == (14, 4)
    assert decision.action["tiles"][9, :2].tolist() == [4, 5]


def test_section_policy_samples_jev_field_probabilities():
    config = MarioConfig(batch_width=4, context_width=5)
    choice = section_choice(
        section_1_type="pipe",
        section_1_height="height_3",
    )
    client = FakeActionClient(
        choice,
        info={
            "provider": "fake",
            "fields": {
                "section_1_type": {
                    "probabilities": {
                        "block": 1.0,
                        "pipe": 0.0,
                    }
                }
            },
        },
    )
    classes = {
        "empty": TileClass(0, "Empty", "-"),
        "ground": TileClass(1, "Ground", "X"),
        "brick": TileClass(2, "Brick", "S"),
        "enemy": TileClass(3, "Enemy", "E"),
        "pipe_top_left": TileClass(4, "Pipe top left", "<"),
        "pipe_top_right": TileClass(5, "Pipe top right", ">"),
        "pipe_left": TileClass(6, "Pipe left", "["),
        "pipe_right": TileClass(7, "Pipe right", "]"),
        "coin": TileClass(8, "Coin", "o"),
    }
    base_policy = MarioSectionGenerationPolicy(
        make_edit_observation_space(config),
        make_edit_action_space(config),
        client=client,
        tile_classes=classes,
    )
    policy = CategoricalActionPolicy(base_policy)
    policy.reset(seed=7)

    decision = asyncio.run(policy.act(make_observation(config)))

    assert decision.info["provider_choice"]["section_1"] == {
        "type": "pipe",
        "height": 3,
    }
    assert decision.info["choice"]["section_1"] == {
        "type": "block",
        "height": 3,
    }
    assert decision.info["selection"] == "categorical"
    assert decision.info["temperature"] == 1.0
