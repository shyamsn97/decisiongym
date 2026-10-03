import math
from collections import deque
from typing import Dict, Mapping, Sequence

from decisionworld.grid import (
    ACTION_NAMES,
    GridAction,
    Point,
    in_bounds,
    move,
    neighbors,
    render_grid,
)
from decisionworld.snake import SnakeLevel
from decisionworld.training import DecisionRecord


def _reachable_area(
    width: int,
    height: int,
    start: Point,
    blocked: Sequence[Point],
) -> int:
    blocked_set = set(blocked)
    seen = {start}
    queue = deque([start])
    while queue:
        point = queue.popleft()
        for _, candidate in neighbors(point, width, height):
            if candidate not in blocked_set and candidate not in seen:
                seen.add(candidate)
                queue.append(candidate)
    return len(seen)


def teacher_distribution(
    level: SnakeLevel,
    snake: Sequence[Point],
    food: Point,
) -> Mapping[str, float]:
    scores: Dict[str, float] = {}
    for action in GridAction:
        target = move(snake[0], action)
        occupied = set(snake[:-1])
        if not in_bounds(target, level.width, level.height) or target in occupied:
            scores[ACTION_NAMES[action]] = -100.0
            continue
        area = _reachable_area(
            level.width,
            level.height,
            target,
            tuple(occupied - {target}),
        )
        food_distance = abs(target[0] - food[0]) + abs(target[1] - food[1])
        scores[ACTION_NAMES[action]] = (
            area / (level.width * level.height) - 0.05 * food_distance
        )
    maximum = max(scores.values())
    weights = {
        key: math.exp(value - maximum) if value > -50 else 0.0
        for key, value in scores.items()
    }
    total = sum(weights.values()) or 1.0
    return {key: value / total for key, value in weights.items()}


def decision_record(
    level: SnakeLevel,
    snake: Sequence[Point],
    food: Point,
    *,
    run_id: str,
    episode_id: str,
) -> DecisionRecord:
    level_id = f"snake-{level.width}x{level.height}-{level.food}"
    return DecisionRecord(
        domain="snake",
        role="play",
        run_id=run_id,
        episode_id=episode_id,
        level_id=level_id,
        group_id=level_id,
        state={
            "rows": render_grid(
                level.width,
                level.height,
                ((snake[1:], "o"), ((snake[0],), "H"), ((food,), "*")),
            ),
            "head": snake[0],
            "food": food,
        },
        questions={
            "action": {
                "type": "choice",
                "instructions": "Choose the safest next direction.",
                "criteria": {name: f"Move {name}" for name in ACTION_NAMES.values()},
            }
        },
        targets={"action": teacher_distribution(level, snake, food)},
    )
