import numpy as np
import pytest

from decisionworld import (
    LevelBackpressureError,
    LevelDataEvictedError,
    MarioConfig,
    RollingLevel,
    StaleLevelEditError,
)


@pytest.fixture
def config():
    return MarioConfig(
        level_height=2,
        viewport_width=4,
        context_width=4,
        batch_width=2,
        chunk_width=4,
        chunks_behind=1,
        chunks_ahead=2,
        num_tiles=26,
    )


def test_seed_is_split_into_chunks_and_read_across_boundaries(config):
    seed = np.arange(12, dtype=np.int64).reshape(2, 6)
    level = RollingLevel(seed, config)

    assert level.frontier == (1, 2)
    assert level.frontier_column == 6
    assert level.retained_chunk_ids == (0, 1)
    assert np.array_equal(level.read(0, 3, 3), seed[:, 3:6])


def test_append_crosses_chunk_boundaries_and_returns_start_address(config):
    level = RollingLevel(np.zeros((2, 6), dtype=np.int64), config)
    columns = np.ones((2, 5), dtype=np.int64)

    address = level.append(columns)

    assert address == (1, 2)
    assert level.frontier == (2, 3)
    assert np.array_equal(level.read(1, 2, 5), columns)


def test_append_at_rejects_a_stale_generation_target(config):
    level = RollingLevel(np.zeros((2, 6), dtype=np.int64), config)
    columns = np.ones((2, 2), dtype=np.int64)

    assert level.append_at(1, 2, columns) == (1, 2)

    with pytest.raises(StaleLevelEditError, match="current frontier"):
        level.append_at(1, 2, columns)


def test_generation_applies_backpressure_until_player_advances(config):
    level = RollingLevel(np.zeros((2, 4), dtype=np.int64), config)
    level.append(np.ones((2, 8), dtype=np.int64))

    assert level.frontier == (3, 0)
    assert not level.can_append(1)
    with pytest.raises(LevelBackpressureError, match="lookahead"):
        level.append(np.ones((2, 1), dtype=np.int64))

    level.advance(1)

    assert level.can_append(4)
    level.append(np.full((2, 4), 2, dtype=np.int64))
    assert level.frontier == (4, 0)


def test_advance_evicts_only_chunks_outside_backtracking_window(config):
    level = RollingLevel(np.zeros((2, 12), dtype=np.int64), config)

    level.advance(2)

    assert level.furthest_player_chunk == 2
    assert level.first_retained_chunk == 1
    assert level.retained_chunk_ids == (1, 2)
    with pytest.raises(LevelDataEvictedError, match="evicted"):
        level.read(0, 0, 1)
    assert level.read(1, 0, 4).shape == (2, 4)


def test_backward_player_motion_does_not_move_retention_frontier(config):
    level = RollingLevel(np.zeros((2, 12), dtype=np.int64), config)
    level.advance(2)

    level.advance(1)

    assert level.furthest_player_chunk == 2
    assert level.retained_chunk_ids == (1, 2)


def test_player_cannot_advance_into_ungenerated_chunks(config):
    level = RollingLevel(np.zeros((2, 4), dtype=np.int64), config)

    with pytest.raises(ValueError, match="not been generated"):
        level.advance(1)


def test_generated_storage_stays_bounded_as_logical_level_grows(config):
    level = RollingLevel(np.zeros((2, 4), dtype=np.int64), config)
    level.append(np.zeros((2, 8), dtype=np.int64))

    for player_chunk in range(1, 1100):
        level.advance(player_chunk)
        level.append(np.zeros((2, 4), dtype=np.int64))
        assert level.chunk_count <= (config.chunks_behind + config.chunks_ahead + 1)

    assert level.frontier_column > 4096
    assert level.first_retained_chunk > 1000


def test_large_finite_seed_has_no_arbitrary_width_cap(config):
    seed = np.zeros((2, 5000), dtype=np.int64)
    level = RollingLevel(seed, config)

    assert level.frontier == (1250, 0)
    assert level.read(1249, 0, 4).shape == (2, 4)
    assert not level.can_append(1)


@pytest.mark.parametrize(
    ("tiles", "error", "message"),
    [
        (np.zeros(4, dtype=np.int64), ValueError, "two-dimensional"),
        (np.zeros((3, 2), dtype=np.int64), ValueError, "height"),
        (np.zeros((2, 0), dtype=np.int64), ValueError, "one column"),
        (np.zeros((2, 2), dtype=np.float32), TypeError, "integer dtype"),
        (np.full((2, 2), -1, dtype=np.int64), ValueError, "tile IDs"),
        (np.full((2, 2), 26, dtype=np.int64), ValueError, "tile IDs"),
    ],
)
def test_invalid_seed_tiles_are_rejected(config, tiles, error, message):
    with pytest.raises(error, match=message):
        RollingLevel(tiles, config)


def test_read_rejects_unavailable_or_invalid_windows(config):
    level = RollingLevel(np.zeros((2, 4), dtype=np.int64), config)

    with pytest.raises(ValueError, match="not been generated"):
        level.read(0, 3, 2)
    with pytest.raises(ValueError, match="offset"):
        level.read(0, 4, 1)
    with pytest.raises(ValueError, match="positive"):
        level.read(0, 0, 0)
