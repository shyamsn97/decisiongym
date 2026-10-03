from __future__ import annotations

import hashlib
from typing import Any, Mapping, Optional

import numpy as np

from decisionworld.mario.generation import LevelCandidate
from decisionworld.mario.types import (
    PLAYER_ACTION_CRITERIA,
    EditObservation,
    PlayObservation,
)
from decisionworld.serialization import to_json_tree
from decisionworld.training import DecisionRecord


def level_id(tiles: np.ndarray) -> str:
    array = np.ascontiguousarray(tiles, dtype=np.int64)
    digest = hashlib.sha256(array.tobytes()).hexdigest()[:16]
    return f"mario-{array.shape[0]}x{array.shape[1]}-{digest}"


def play_decision_record(
    observation: PlayObservation,
    targets: Mapping[str, float],
    *,
    run_id: str,
    episode_id: str,
    level_id_value: str,
    metadata: Optional[Mapping[str, Any]] = None,
) -> DecisionRecord:
    return DecisionRecord(
        domain="mario",
        role="play",
        run_id=run_id,
        episode_id=episode_id,
        level_id=level_id_value,
        group_id=level_id_value,
        state=to_json_tree(observation),
        questions={
            "action": {
                "type": "choice",
                "instructions": "Choose Mario's next controller action.",
                "criteria": PLAYER_ACTION_CRITERIA,
            }
        },
        targets={"action": targets},
        metadata=metadata or {},
    )


def generation_decision_record(
    observation: EditObservation,
    candidates: Mapping[str, LevelCandidate],
    targets: Mapping[str, float],
    *,
    run_id: str,
    episode_id: str,
    level_id_value: str,
    region_id: str,
) -> DecisionRecord:
    criteria = {
        key: {
            "description": to_json_tree(candidate.description),
            "preview": None if candidate.preview is None else list(candidate.preview),
            "motif": candidate.motif,
            "difficulty": candidate.difficulty,
            "tags": list(candidate.tags),
        }
        for key, candidate in candidates.items()
    }
    return DecisionRecord(
        domain="mario",
        role="edit",
        run_id=run_id,
        episode_id=episode_id,
        level_id=level_id_value,
        group_id=level_id_value,
        region_id=region_id,
        state=to_json_tree(observation),
        questions={
            "action": {
                "type": "choice",
                "instructions": "Choose the next Mario level patch.",
                "criteria": criteria,
            }
        },
        targets={"action": targets},
    )


__all__ = [
    "generation_decision_record",
    "level_id",
    "play_decision_record",
]
