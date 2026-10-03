from collections import deque
from typing import Dict, FrozenSet, Mapping

from decisionworld.grid import ACTION_NAMES, GridAction, Point
from decisionworld.sokoban import (
    SokobanLevel,
    _corner_deadlock,
    _transition,
    render,
)
from decisionworld.training import DecisionRecord


def solution_distances(
    level: SokobanLevel,
    player: Point,
    boxes: FrozenSet[Point],
    *,
    max_nodes: int = 100_000,
) -> Mapping[GridAction, int]:
    """Return solution lengths for legal first moves using bounded BFS."""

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
            current_player, current_boxes, distance = queue.popleft()
            nodes += 1
            for action in GridAction:
                state = _transition(
                    level,
                    current_player,
                    current_boxes,
                    action,
                )
                if state is None or state in seen or _corner_deadlock(level, state[1]):
                    continue
                if state[1] == level.targets:
                    results[first] = distance + 1
                    queue.clear()
                    break
                seen.add(state)
                queue.append((state[0], state[1], distance + 1))
    return results


def teacher_distribution(
    level: SokobanLevel,
    player: Point,
    boxes: FrozenSet[Point],
) -> Mapping[str, float]:
    distances = solution_distances(level, player, boxes)
    if not distances:
        legal = [
            action
            for action in GridAction
            if _transition(level, player, boxes, action) is not None
        ]
        mass = 1.0 / max(1, len(legal))
        return {
            ACTION_NAMES[action]: mass if action in legal else 0.0
            for action in GridAction
        }
    best = min(distances.values())
    winners = [action for action, distance in distances.items() if distance == best]
    return {
        ACTION_NAMES[action]: 1.0 / len(winners) if action in winners else 0.0
        for action in GridAction
    }


def decision_record(
    level: SokobanLevel,
    player: Point,
    boxes: FrozenSet[Point],
    *,
    run_id: str,
    episode_id: str,
) -> DecisionRecord:
    level_id = f"sokoban-{hash((level.walls, level.targets))}"
    return DecisionRecord(
        domain="sokoban",
        role="play",
        run_id=run_id,
        episode_id=episode_id,
        level_id=level_id,
        group_id=level_id,
        state={"rows": render(level, player, boxes)},
        questions={
            "action": {
                "type": "choice",
                "instructions": "Choose the next Sokoban move.",
                "criteria": {name: f"Move {name}" for name in ACTION_NAMES.values()},
            }
        },
        targets={"action": teacher_distribution(level, player, boxes)},
    )
