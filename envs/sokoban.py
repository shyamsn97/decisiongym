from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np

from decisiongym import DecisionWrapper
from envs.grid import (
    GridAction,
    Point,
    in_bounds,
    move,
    render_grid_ascii,
    render_grid_rgb,
)

SOKOBAN_ACTIONS = {
    0: "Move up",
    1: "Move right",
    2: "Move down",
    3: "Move left",
}

SOKOBAN_PALETTE = {
    0: (230, 232, 238),  # floor
    1: (50, 54, 66),  # wall
    2: (245, 195, 55),  # target
    3: (190, 120, 60),  # box
    4: (65, 145, 245),  # player
    5: (65, 195, 120),  # box on target
    6: (100, 180, 255),  # player on target
}


@dataclass(frozen=True)
class SokobanLevel:
    width: int
    height: int
    walls: FrozenSet[Point]
    targets: FrozenSet[Point]
    boxes: FrozenSet[Point]
    player: Point

    @classmethod
    def parse(cls, rows: Sequence[str]) -> "SokobanLevel":
        width = max(map(len, rows))
        walls, targets, boxes = set(), set(), set()
        player = None
        for y, row in enumerate(rows):
            for x, ch in enumerate(row.ljust(width)):
                pt = (x, y)
                if ch == "#":
                    walls.add(pt)
                if ch in ".*+":
                    targets.add(pt)
                if ch in "$*":
                    boxes.add(pt)
                if ch in "@+":
                    player = pt
        if player is None or len(boxes) != len(targets):
            raise ValueError("sokoban needs a player and one target per box")
        return cls(
            width,
            len(rows),
            frozenset(walls),
            frozenset(targets),
            frozenset(boxes),
            player,
        )


DEFAULT_LEVEL = SokobanLevel.parse(
    (
        "######",
        "# .  #",
        "# $  #",
        "#  @ #",
        "######",
    )
)


def _transition(
    level: SokobanLevel,
    player: Point,
    boxes: FrozenSet[Point],
    action: GridAction,
) -> Optional[Tuple[Point, FrozenSet[Point]]]:
    target = move(player, action)
    if not in_bounds(target, level.width, level.height) or target in level.walls:
        return None
    if target not in boxes:
        return target, boxes
    pushed = move(target, action)
    if (
        not in_bounds(pushed, level.width, level.height)
        or pushed in level.walls
        or pushed in boxes
    ):
        return None
    next_boxes = set(boxes)
    next_boxes.remove(target)
    next_boxes.add(pushed)
    return target, frozenset(next_boxes)


def _corner_deadlock(level: SokobanLevel, boxes: FrozenSet[Point]) -> bool:
    for x, y in boxes - level.targets:
        horizontal = (x - 1, y) in level.walls or (x + 1, y) in level.walls
        vertical = (x, y - 1) in level.walls or (x, y + 1) in level.walls
        if horizontal and vertical:
            return True
    return False


class SokobanEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "ansi"]}

    def __init__(
        self,
        level: SokobanLevel = DEFAULT_LEVEL,
        *,
        max_steps: int = 100,
        render_mode: Optional[str] = "rgb_array",
    ) -> None:
        super().__init__()
        self.default_level = level
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.observation_space = gym.spaces.Dict(
            {
                "player": gym.spaces.MultiDiscrete([level.width, level.height]),
                "board": gym.spaces.Box(
                    low=0,
                    high=6,
                    shape=(level.height, level.width),
                    dtype=np.uint8,
                ),
            }
        )
        self.action_space = gym.spaces.Discrete(4)
        self._set_level(level)

    def _set_level(self, level: SokobanLevel) -> None:
        self.level = level
        self.player = level.player
        self.boxes = level.boxes
        self.steps = 0

    def _board(self) -> np.ndarray:
        board = np.zeros((self.level.height, self.level.width), dtype=np.uint8)
        for x, y in self.level.walls:
            board[y, x] = 1
        for x, y in self.level.targets:
            board[y, x] = 2
        for x, y in self.boxes:
            board[y, x] = 5 if (x, y) in self.level.targets else 3
        px, py = self.player
        board[py, px] = 6 if self.player in self.level.targets else 4
        return board

    def _obs(self) -> Dict[str, Any]:
        return {
            "player": np.asarray(self.player, dtype=np.int64),
            "board": self._board(),
        }

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        super().reset(seed=seed)
        self._set_level((options or {}).get("level", self.default_level))
        return self._obs(), {}

    def step(
        self, action: int
    ) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        state = _transition(
            self.level, self.player, self.boxes, GridAction(int(action))
        )
        if state is not None:
            self.player, self.boxes = state
        self.steps += 1
        success = self.boxes == self.level.targets
        deadlock = _corner_deadlock(self.level, self.boxes)
        return (
            self._obs(),
            1.0 if success else -1.0 if deadlock else -0.01,
            success or deadlock,
            self.steps >= self.max_steps,
            {"success": success, "deadlock": deadlock},
        )

    def render(self):
        if self.render_mode == "rgb_array":
            return render_grid_rgb(self._board(), SOKOBAN_PALETTE, tile_size=24)
        if self.render_mode == "ansi":
            return "\n".join(
                render_grid_ascii(
                    self.level.width,
                    self.level.height,
                    (
                        (self.level.walls, "#"),
                        (self.level.targets, "."),
                        (self.boxes, "$"),
                        ((self.player,), "@"),
                    ),
                    empty=" ",
                )
            )
        return None


def sokoban_teacher_probs(
    level: SokobanLevel,
    player: Point,
    boxes: FrozenSet[Point],
    *,
    max_nodes: int = 50_000,
) -> List[float]:
    """Bounded-BFS optimal teacher distribution over [UP, RIGHT, DOWN, LEFT]."""

    results: Dict[GridAction, int] = {}
    for first in GridAction:
        initial = _transition(level, player, boxes, first)
        if initial is None or _corner_deadlock(level, initial[1]):
            continue
        if initial[1] == level.targets:
            results[first] = 1
            continue
        queue = deque([(initial[0], initial[1], 1)])
        seen = {(initial[0], initial[1])}
        nodes = 0
        while queue and nodes < max_nodes:
            cur_p, cur_b, dist = queue.popleft()
            nodes += 1
            for act in GridAction:
                nxt = _transition(level, cur_p, cur_b, act)
                if nxt is None or nxt in seen or _corner_deadlock(level, nxt[1]):
                    continue
                if nxt[1] == level.targets:
                    results[first] = dist + 1
                    queue.clear()
                    break
                seen.add(nxt)
                queue.append((nxt[0], nxt[1], dist + 1))
    if not results:
        legal = [
            a for a in GridAction if _transition(level, player, boxes, a) is not None
        ]
        mass = 1.0 / max(1, len(legal))
        return [mass if a in legal else 0.0 for a in GridAction]
    best = min(results.values())
    winners = {a for a, d in results.items() if d == best}
    return [1.0 / len(winners) if a in winners else 0.0 for a in GridAction]


def make_sokoban_env(
    *,
    level: SokobanLevel = DEFAULT_LEVEL,
    max_steps: int = 100,
    image_size: Optional[Tuple[int, int]] = (168, 168),
) -> DecisionWrapper:
    """Create a multimodal Sokoban env wrapped with DecisionWrapper."""

    base = SokobanEnv(level=level, max_steps=max_steps, render_mode="rgb_array")
    return DecisionWrapper(
        base,
        instruction=(
            "You are playing Sokoban. Push brown boxes (blue is you) onto "
            "yellow targets without trapping boxes in corners."
        ),
        actions=SOKOBAN_ACTIONS,
        image_size=image_size,
    )


__all__ = [
    "DEFAULT_LEVEL",
    "SOKOBAN_ACTIONS",
    "SokobanEnv",
    "SokobanLevel",
    "make_sokoban_env",
    "sokoban_teacher_probs",
]
