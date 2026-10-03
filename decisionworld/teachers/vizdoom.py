import math
from typing import Any, Mapping

from decisionworld.serialization import to_json_tree
from decisionworld.training import DecisionRecord
from decisionworld.vizdoom import (
    ACTION_CRITERIA,
    ACTION_MACROS,
    VizDoomAction,
    VizDoomScenario,
)

ACTION_NAMES = {action: name for action, name in zip(VizDoomAction, ACTION_CRITERIA)}


def rollout_teacher(
    backend: Any,
    *,
    macro_ticks: int = 4,
) -> Mapping[str, float]:
    """Score every macro from one cloneable backend snapshot."""

    snapshot = backend.clone_state()
    scores = {}
    try:
        for action in VizDoomAction:
            backend.restore_state(snapshot)
            _, reward, terminated, _, info = backend.step(
                ACTION_MACROS[action],
                ticks=macro_ticks,
            )
            score = float(reward)
            score += float(info.get("damage_dealt", 0))
            score -= float(info.get("damage_received", 0))
            score -= 5.0 if terminated and info.get("dead") else 0.0
            scores[ACTION_NAMES[action]] = score
    finally:
        backend.restore_state(snapshot)
    maximum = max(scores.values())
    weights = {key: math.exp(value - maximum) for key, value in scores.items()}
    total = sum(weights.values())
    return {key: value / total for key, value in weights.items()}


def decision_record(
    state: Any,
    targets: Mapping[str, float],
    *,
    scenario: VizDoomScenario,
    run_id: str,
    episode_id: str,
) -> DecisionRecord:
    level_id = (
        f"vizdoom-{scenario.config}-{scenario.map_name or 'default'}-"
        f"{scenario.seed}"
    )
    return DecisionRecord(
        domain="vizdoom",
        role="play",
        run_id=run_id,
        episode_id=episode_id,
        level_id=level_id,
        group_id=level_id,
        state=to_json_tree(state),
        questions={
            "action": {
                "type": "choice",
                "instructions": "Choose the next VizDoom action macro.",
                "criteria": ACTION_CRITERIA,
            }
        },
        targets={"action": targets},
    )
