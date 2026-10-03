from __future__ import annotations

import io
from typing import Sequence

import numpy as np


def centered_ascii_frame(
    rows: Sequence[str],
    mario_column: int,
    width: int = 21,
    *,
    empty: str = "-",
) -> tuple[str, ...]:
    """Return a full-height level slice with Mario in the middle column."""

    if width <= 0 or width % 2 == 0:
        raise ValueError("viewport width must be a positive odd number")
    if mario_column < 0:
        raise ValueError("mario_column cannot be negative")

    half = width // 2
    frame = []
    for row in rows:
        cells = []
        for offset in range(-half, half + 1):
            column = mario_column + offset
            if 0 <= column < len(row):
                cells.append(row[column])
            else:
                cells.append(empty)
        frame.append("".join(cells))
    return tuple(frame)


def decode_png_frame(data: bytes) -> np.ndarray:
    """Decode an in-memory Mario renderer frame as an RGB observation."""

    try:
        from PIL import Image
    except ImportError as error:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "live Mario frames require `pip install decisionworld[vision]`"
        ) from error
    with Image.open(io.BytesIO(data)) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
