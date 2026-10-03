from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from decisionworld.serialization import to_json_tree
from decisionworld.trajectories import TransitionRecord
from decisionworld.wrappers import DecisionSpec


def _probabilities(value: Mapping[str, Any]) -> Dict[str, float]:
    if len(value) < 2:
        raise ValueError("a decision target requires at least two options")
    result = {str(key): float(probability) for key, probability in value.items()}
    if any(not math.isfinite(item) or item < 0 for item in result.values()):
        raise ValueError("target probabilities must be finite and non-negative")
    total = sum(result.values())
    if total <= 0:
        raise ValueError("target probabilities must have positive mass")
    return {key: probability / total for key, probability in result.items()}


@dataclass(frozen=True)
class DecisionRecord:
    """One model decision, independent of its eventual training architecture."""

    domain: str
    role: str
    run_id: str
    episode_id: str
    level_id: str
    group_id: str
    state: Any
    questions: Mapping[str, Mapping[str, Any]]
    targets: Mapping[str, Mapping[str, float]]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    region_id: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.role:
            raise ValueError("role cannot be empty")
        for name in (
            "domain",
            "run_id",
            "episode_id",
            "level_id",
            "group_id",
        ):
            if not getattr(self, name):
                raise ValueError(f"{name} cannot be empty")
        if set(self.questions) != set(self.targets):
            raise ValueError("questions and targets must have identical keys")
        normalized = {
            str(question_id): _probabilities(target)
            for question_id, target in self.targets.items()
        }
        object.__setattr__(self, "targets", normalized)
        to_json_tree(self.to_dict())

    def to_dict(self) -> Dict[str, Any]:
        value = {
            "domain": self.domain,
            "role": self.role,
            "run_id": self.run_id,
            "episode_id": self.episode_id,
            "level_id": self.level_id,
            "group_id": self.group_id,
            "state": to_json_tree(self.state),
            "questions": to_json_tree(self.questions),
            "targets": to_json_tree(self.targets),
            "metadata": to_json_tree(self.metadata),
        }
        if self.region_id is not None:
            value["region_id"] = self.region_id
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DecisionRecord":
        return cls(
            domain=str(value["domain"]),
            role=str(value["role"]),
            run_id=str(value["run_id"]),
            episode_id=str(value["episode_id"]),
            level_id=str(value["level_id"]),
            group_id=str(value["group_id"]),
            state=value["state"],
            questions=value["questions"],
            targets=value["targets"],
            metadata=value.get("metadata", {}),
            region_id=(
                None if value.get("region_id") is None else str(value["region_id"])
            ),
        )


@dataclass(frozen=True)
class Outcome:
    run_id: str
    episode_id: str
    level_id: str
    total_return: float
    success: bool
    metrics: Mapping[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> Tuple[str, str, str]:
        return self.run_id, self.episode_id, self.level_id


def attribute_outcomes(
    records: Sequence[DecisionRecord],
    outcomes: Sequence[Outcome],
) -> List[DecisionRecord]:
    """Attach episode outcomes to both player and generator decisions."""

    by_key = {outcome.key: outcome for outcome in outcomes}
    result = []
    for record in records:
        outcome = by_key.get((record.run_id, record.episode_id, record.level_id))
        if outcome is None:
            result.append(record)
            continue
        metadata = dict(record.metadata)
        metadata["outcome"] = {
            "total_return": float(outcome.total_return),
            "success": bool(outcome.success),
            "metrics": to_json_tree(outcome.metrics),
        }
        result.append(replace(record, metadata=metadata))
    return result


def write_jsonl(
    path: Union[str, Path],
    records: Iterable[DecisionRecord],
) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(
                    record.to_dict(),
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                )
                + "\n"
            )


def read_jsonl(path: Union[str, Path]) -> List[DecisionRecord]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                records.append(DecisionRecord.from_dict(json.loads(line)))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"invalid record on line {line_number}") from error
    return records


def split_by_group(
    records: Sequence[DecisionRecord],
    *,
    train: float = 0.8,
    validation: float = 0.1,
) -> Mapping[str, List[DecisionRecord]]:
    """Deterministically split records without separating a group."""

    if train <= 0 or validation < 0 or train + validation >= 1:
        raise ValueError("expected train > 0, validation >= 0, and sum < 1")
    result: Mapping[str, List[DecisionRecord]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    for record in records:
        digest = hashlib.sha256(record.group_id.encode("utf-8")).digest()
        value = int.from_bytes(digest[:8], "big") / 2**64
        split = (
            "train"
            if value < train
            else "validation" if value < train + validation else "test"
        )
        result[split].append(record)
    return result


def decision_record_from_transition(
    transition: TransitionRecord,
    spec: DecisionSpec[Any],
    targets: Mapping[str, float],
    *,
    question_id: str = "action",
    role: str = "control",
    context_id: Optional[str] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> DecisionRecord:
    """Convert a generic Gym transition into a supervised decision example."""

    resolved_context = context_id or transition.env_id
    return DecisionRecord(
        domain=transition.env_id,
        role=role,
        run_id=transition.run_id,
        episode_id=transition.episode_id,
        level_id=resolved_context,
        group_id=resolved_context,
        state=transition.observation,
        questions={
            question_id: {
                "type": "choice",
                "instructions": spec.instructions,
                "criteria": spec.criteria,
            }
        },
        targets={question_id: targets},
        metadata={
            "step": transition.step,
            "action": to_json_tree(transition.action),
            "reward": transition.reward,
            "terminated": transition.terminated,
            "truncated": transition.truncated,
            "policy_info": to_json_tree(transition.policy_info),
            **dict(metadata or {}),
        },
    )
