import hashlib
from collections import deque
from typing import Dict, Mapping

from decisionworld.grid import ACTION_NAMES, GridAction, Point, move, neighbors
from decisionworld.maze import MazeLevel
from decisionworld.training import DecisionRecord


def shortest_distances(level: MazeLevel) -> Mapping[Point, int]:
    distances: Dict[Point, int] = {level.goal: 0}
    queue = deque([level.goal])
    while queue:
        point = queue.popleft()
        for _, candidate in neighbors(point, level.width, level.height):
            if (
                level.rows[candidate[1]][candidate[0]] != "#"
                and candidate not in distances
            ):
                distances[candidate] = distances[point] + 1
                queue.append(candidate)
    return distances


def teacher_distribution(level: MazeLevel, position: Point) -> Mapping[str, float]:
    distances = shortest_distances(level)
    values = {}
    for action in GridAction:
        candidate = move(position, action)
        distance = distances.get(candidate)
        values[ACTION_NAMES[action]] = (
            0.0 if distance is None else 1.0 / (1.0 + distance)
        )
    total = sum(values.values())
    if total == 0:
        return {name: 0.25 for name in values}
    return {name: value / total for name, value in values.items()}


def decision_record(
    level: MazeLevel,
    position: Point,
    *,
    run_id: str,
    episode_id: str,
) -> DecisionRecord:
    options = {name: f"Move {name}" for name in ACTION_NAMES.values()}
    level_id = (
        "maze-" + hashlib.sha256("\n".join(level.rows).encode("utf-8")).hexdigest()[:16]
    )
    return DecisionRecord(
        domain="maze",
        role="play",
        run_id=run_id,
        episode_id=episode_id,
        level_id=level_id,
        group_id=level_id,
        state={"rows": level.rows, "position": position, "goal": level.goal},
        questions={
            "action": {
                "type": "choice",
                "instructions": "Choose the next move toward the goal.",
                "criteria": options,
            }
        },
        targets={"action": teacher_distribution(level, position)},
    )
