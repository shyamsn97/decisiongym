from __future__ import annotations

from enum import IntEnum
from typing import Iterable, Iterator, Mapping, Sequence, Tuple

import numpy as np

Point = Tuple[int, int]


class GridAction(IntEnum):
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


DELTAS: Mapping[GridAction, Point] = {
    GridAction.UP: (0, -1),
    GridAction.RIGHT: (1, 0),
    GridAction.DOWN: (0, 1),
    GridAction.LEFT: (-1, 0),
}


def move(point: Point, action: GridAction) -> Point:
    dx, dy = DELTAS[action]
    return point[0] + dx, point[1] + dy


def in_bounds(point: Point, width: int, height: int) -> bool:
    return 0 <= point[0] < width and 0 <= point[1] < height


def neighbors(
    point: Point,
    width: int,
    height: int,
) -> Iterator[Tuple[GridAction, Point]]:
    for action in GridAction:
        target = move(point, action)
        if in_bounds(target, width, height):
            yield action, target


def render_grid_ascii(
    width: int,
    height: int,
    layers: Sequence[Tuple[Iterable[Point], str]],
    *,
    empty: str = ".",
) -> Tuple[str, ...]:
    cells = [[empty for _ in range(width)] for _ in range(height)]
    for points, symbol in layers:
        for x, y in points:
            if in_bounds((x, y), width, height):
                cells[y][x] = symbol
    return tuple("".join(row) for row in cells)


def render_grid_rgb(
    grid: np.ndarray,
    palette: Mapping[int, Tuple[int, int, int]],
    *,
    tile_size: int = 16,
) -> np.ndarray:
    """Render a 2D integer tile grid into a crisp RGB uint8 image."""

    h, w = grid.shape
    canvas = np.zeros((h * tile_size, w * tile_size, 3), dtype=np.uint8)
    for tile_id, color in palette.items():
        mask = grid == tile_id
        if not np.any(mask):
            continue
        ys, xs = np.where(mask)
        for y, x in zip(ys, xs):
            y0, x0 = y * tile_size, x * tile_size
            canvas[y0 : y0 + tile_size, x0 : x0 + tile_size] = color
            canvas[y0, x0 : x0 + tile_size] = (30, 30, 35)
            canvas[y0 : y0 + tile_size, x0] = (30, 30, 35)
    return canvas


__all__ = [
    "DELTAS",
    "GridAction",
    "Point",
    "in_bounds",
    "move",
    "neighbors",
    "render_grid_ascii",
    "render_grid_rgb",
]
