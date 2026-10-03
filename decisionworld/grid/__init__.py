from __future__ import annotations

from enum import IntEnum
from typing import Iterable, Iterator, Mapping, Sequence, Tuple

Point = Tuple[int, int]


class GridAction(IntEnum):
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


ACTION_NAMES = {
    GridAction.UP: "up",
    GridAction.RIGHT: "right",
    GridAction.DOWN: "down",
    GridAction.LEFT: "left",
}
NAME_ACTIONS = {name: action for action, name in ACTION_NAMES.items()}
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


def render_grid(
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
