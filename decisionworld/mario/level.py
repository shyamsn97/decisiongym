from __future__ import annotations

from threading import RLock
from typing import Dict, Tuple

import numpy as np
from numpy.typing import ArrayLike

from decisionworld.mario.types import MarioConfig, MarioLevel


class LevelBackpressureError(BufferError):
    """Raised when generation reaches the configured lookahead limit."""


class LevelDataEvictedError(LookupError):
    """Raised when a requested window has already been discarded."""


class StaleLevelEditError(RuntimeError):
    """Raised when generated columns target an old frontier."""


class RollingLevel:
    """Forward-only chunk storage with a bounded generated lookahead.

    The finite seed may span any number of chunks. Newly generated columns
    cannot extend beyond ``chunks_ahead`` of the furthest player chunk. Calling
    :meth:`advance` evicts old chunks and opens capacity at the frontier.
    """

    def __init__(self, seed: ArrayLike, config: MarioConfig) -> None:
        self.config = config
        self._lock = RLock()
        self._chunks: Dict[int, MarioLevel] = {}
        self._furthest_player_chunk = 0

        seed_array = self._validate_tiles(seed, name="seed")
        self._frontier_column = seed_array.shape[1]
        for chunk_id, start in enumerate(
            range(0, self._frontier_column, config.chunk_width)
        ):
            stop = start + config.chunk_width
            self._chunks[chunk_id] = seed_array[:, start:stop].copy()

    @property
    def frontier(self) -> Tuple[int, int]:
        """Return the next append location as ``(chunk_id, offset)``."""

        with self._lock:
            return divmod(self._frontier_column, self.config.chunk_width)

    @property
    def frontier_column(self) -> int:
        with self._lock:
            return self._frontier_column

    @property
    def furthest_player_chunk(self) -> int:
        with self._lock:
            return self._furthest_player_chunk

    @property
    def first_retained_chunk(self) -> int:
        with self._lock:
            return min(self._chunks)

    @property
    def retained_chunk_ids(self) -> Tuple[int, ...]:
        with self._lock:
            return tuple(sorted(self._chunks))

    @property
    def chunk_count(self) -> int:
        with self._lock:
            return len(self._chunks)

    def can_append(self, width: int) -> bool:
        """Return whether ``width`` columns fit inside the lookahead limit."""

        if width <= 0:
            raise ValueError("append width must be positive")

        with self._lock:
            return self._frontier_column + width <= self._lookahead_end()

    def append(self, columns: ArrayLike) -> Tuple[int, int]:
        """Append columns and return their starting ``(chunk_id, offset)``."""

        columns_array = self._validate_tiles(columns, name="columns")

        with self._lock:
            width = columns_array.shape[1]
            if self._frontier_column + width > self._lookahead_end():
                raise LevelBackpressureError(
                    "generation reached the lookahead limit; "
                    "advance the player before appending more columns"
                )

            start_address = divmod(self._frontier_column, self.config.chunk_width)
            consumed = 0
            while consumed < width:
                chunk_id, offset = divmod(
                    self._frontier_column, self.config.chunk_width
                )
                available = self.config.chunk_width - offset
                take = min(available, width - consumed)
                part = columns_array[:, consumed : consumed + take]

                if offset == 0:
                    self._chunks[chunk_id] = part.copy()
                else:
                    current = self._chunks[chunk_id]
                    self._chunks[chunk_id] = np.concatenate((current, part), axis=1)

                consumed += take
                self._frontier_column += take

            return start_address

    def append_at(
        self,
        chunk_id: int,
        offset: int,
        columns: ArrayLike,
    ) -> Tuple[int, int]:
        """Append columns only if ``(chunk_id, offset)`` is the frontier."""

        columns_array = self._validate_tiles(columns, name="columns")
        target = (chunk_id, offset)
        with self._lock:
            current = divmod(self._frontier_column, self.config.chunk_width)
            if target != current:
                raise StaleLevelEditError(
                    f"edit targeted frontier {target}, current frontier is {current}"
                )
            return self.append(columns_array)

    def read(
        self,
        chunk_id: int,
        offset: int,
        width: int,
    ) -> MarioLevel:
        """Copy a contiguous window, including across chunk boundaries."""

        if chunk_id < 0:
            raise ValueError("chunk_id cannot be negative")
        if not 0 <= offset < self.config.chunk_width:
            raise ValueError(
                f"offset must be between 0 and {self.config.chunk_width - 1}"
            )
        if width <= 0:
            raise ValueError("read width must be positive")

        with self._lock:
            start = chunk_id * self.config.chunk_width + offset
            stop = start + width
            first_retained_column = min(self._chunks) * self.config.chunk_width

            if start < first_retained_column:
                raise LevelDataEvictedError(
                    "requested level columns have already been evicted"
                )
            if stop > self._frontier_column:
                raise ValueError("requested level columns have not been generated")

            parts = []
            cursor = start
            while cursor < stop:
                current_chunk, current_offset = divmod(cursor, self.config.chunk_width)
                take = min(
                    stop - cursor,
                    self.config.chunk_width - current_offset,
                )
                chunk = self._chunks[current_chunk]
                parts.append(chunk[:, current_offset : current_offset + take])
                cursor += take

            return np.concatenate(parts, axis=1).copy()

    def snapshot(self) -> MarioLevel:
        """Copy the complete generated level while its prefix is retained."""

        with self._lock:
            if min(self._chunks) != 0:
                raise LevelDataEvictedError(
                    "cannot snapshot a level after prefix chunks were evicted"
                )
            parts = [self._chunks[chunk_id] for chunk_id in sorted(self._chunks)]
            return np.concatenate(parts, axis=1)[:, : self._frontier_column].copy()

    def advance(self, player_chunk: int) -> None:
        """Record forward progress and evict chunks beyond backtracking range."""

        if player_chunk < 0:
            raise ValueError("player_chunk cannot be negative")

        with self._lock:
            last_generated_chunk = (
                self._frontier_column - 1
            ) // self.config.chunk_width
            if player_chunk > last_generated_chunk:
                raise ValueError("player_chunk has not been generated")
            if player_chunk <= self._furthest_player_chunk:
                return

            self._furthest_player_chunk = player_chunk
            first_to_keep = max(
                0,
                player_chunk - self.config.chunks_behind,
            )
            for chunk_id in tuple(self._chunks):
                if chunk_id < first_to_keep:
                    del self._chunks[chunk_id]

    def _lookahead_end(self) -> int:
        return (
            self._furthest_player_chunk + self.config.chunks_ahead + 1
        ) * self.config.chunk_width

    def _validate_tiles(self, tiles: ArrayLike, *, name: str) -> MarioLevel:
        array = np.asarray(tiles)

        if array.ndim != 2:
            raise ValueError(f"{name} must be a two-dimensional tile grid")
        if array.shape[0] != self.config.level_height:
            raise ValueError(
                f"{name} height must be {self.config.level_height}, "
                f"got {array.shape[0]}"
            )
        if array.shape[1] == 0:
            raise ValueError(f"{name} must contain at least one column")
        if not np.issubdtype(array.dtype, np.integer):
            raise TypeError(f"{name} tiles must use an integer dtype")
        if np.any(array < 0) or np.any(array >= self.config.num_tiles):
            raise ValueError(
                f"{name} tile IDs must be between " f"0 and {self.config.num_tiles - 1}"
            )

        return np.array(array, dtype=np.int64, copy=True)
