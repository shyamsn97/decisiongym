from __future__ import annotations

import hashlib
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from decisionworld.mario.policy import TileClass, generation_fields, generation_state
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
    targets: Mapping[str, Mapping[str, float]],
    *,
    tile_classes: Mapping[str, TileClass],
    goal: str,
    demonstrations: Sequence[Mapping[str, Any]] = (),
    run_id: str,
    episode_id: str,
    level_id_value: str,
    region_id: str,
    info: Optional[Mapping[str, Any]] = None,
) -> DecisionRecord:
    sample = np.asarray(observation["level_window"])
    fields = generation_fields(
        (sample.shape[0], 1),
        {
            name: tile_class.description
            for name, tile_class in tile_classes.items()
        },
    )
    questions = {
        name: {
            "type": "choice",
            "instructions": to_json_tree(field.instructions),
            "criteria": to_json_tree(field.criteria),
        }
        for name, field in fields.items()
    }
    return DecisionRecord(
        domain="mario",
        role="edit",
        run_id=run_id,
        episode_id=episode_id,
        level_id=level_id_value,
        group_id=level_id_value,
        region_id=region_id,
        state=generation_state(
            observation,
            goal=goal,
            tile_classes=tile_classes,
            demonstrations=demonstrations,
            info=info,
        ),
        questions=questions,
        targets=to_json_tree(targets),
    )


__all__ = [
    "generation_decision_record",
    "level_id",
    "play_decision_record",
]
