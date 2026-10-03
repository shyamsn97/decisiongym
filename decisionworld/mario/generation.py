from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
from gymnasium.spaces import Space

from decisionworld.mario.types import EditAction, EditObservation
from decisionworld.policy import (
    PolicyError,
    StructuredChoicePolicy,
    StructuredChoiceSpec,
)
from decisionworld.serialization import to_json_tree
from decisionworld.structured import StructuredActionClient


class MarioGenerationError(PolicyError):
    """Raised when level candidates or a provider choice are invalid."""


@dataclass(frozen=True)
class LevelCandidate:
    """One complete level patch that Jev may select."""

    key: str
    tiles: np.ndarray
    description: Any
    preview: Optional[Tuple[str, ...]] = None
    motif: Optional[str] = None
    difficulty: Optional[float] = None
    tags: Tuple[str, ...] = ()


class LevelCandidateSource(ABC):
    """Produce valid patches for the current generation frontier."""

    @abstractmethod
    async def candidates(
        self,
        observation: EditObservation,
    ) -> Sequence[LevelCandidate]:
        raise NotImplementedError


class StaticLevelCandidateSource(LevelCandidateSource):
    """Return a fixed candidate set, useful for templates and experiments."""

    def __init__(self, candidates: Sequence[LevelCandidate]) -> None:
        self._candidates = tuple(candidates)

    async def candidates(
        self,
        observation: EditObservation,
    ) -> Sequence[LevelCandidate]:
        return self._candidates


class MarioGenerationPolicy(StructuredChoicePolicy[EditObservation, EditAction]):
    """Ask a structured-action client to select a candidate level patch."""

    def __init__(
        self,
        observation_space: Space[EditObservation],
        action_space: Space[EditAction],
        *,
        client: StructuredActionClient,
        source: LevelCandidateSource,
        goal: str = "Extend the level with a fun, fair, traversable section.",
        history_size: int = 3,
    ) -> None:
        super().__init__(observation_space, action_space, client=client)
        if history_size <= 0:
            raise ValueError("history_size must be positive")
        self.source = source
        self.goal = goal
        self.history_size = history_size
        self._history = []
        self._selection_count = 0

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self._history.clear()
        self._selection_count = 0

    async def prepare_choice(
        self,
        observation: EditObservation,
        *,
        info: Optional[Mapping[str, Any]] = None,
    ) -> StructuredChoiceSpec[EditAction]:
        candidates = tuple(await self.source.candidates(observation))
        by_key = {candidate.key: candidate for candidate in candidates}
        if len(candidates) < 2:
            raise MarioGenerationError(
                "level generation requires at least two candidates"
            )
        if len(by_key) != len(candidates) or "" in by_key:
            raise MarioGenerationError(
                "level candidate keys must be unique and non-empty"
            )

        def decode(key: str) -> EditAction:
            try:
                candidate = by_key[key]
            except KeyError as error:
                raise MarioGenerationError(
                    f"client returned unknown level candidate {key!r}"
                ) from error
            action: EditAction = {
                "target_chunk": np.int64(observation["target_chunk"]),
                "target_offset": np.int64(observation["target_offset"]),
                "tiles": np.array(candidate.tiles, dtype=np.int64, copy=True),
            }
            if not self.action_space.contains(action):
                raise MarioGenerationError(
                    f"candidate {key!r} is outside the edit action space"
                )
            return action

        def on_valid(key: str, action: EditAction) -> Mapping[str, Any]:
            candidate = by_key[key]
            self._remember(candidate)
            return {"candidate": key}

        return StructuredChoiceSpec(
            state=self._state(observation, info),
            instructions=(
                "Choose the next level patch. Maintain a rhythm of setup, "
                "challenge, and recovery. Avoid repeating motifs used in the "
                "previous three patches. Increase difficulty gradually when "
                "the player is succeeding, and choose an easier recovery "
                "patch after repeated deaths. Preserve a traversable path and "
                "connect cleanly to the existing terrain. Prefer meaningful "
                "variety over arbitrary noise."
            ),
            criteria={
                candidate.key: self._criterion(candidate) for candidate in candidates
            },
            decode=decode,
            normalize=str.strip,
            on_valid=on_valid,
        )

    def _state(
        self,
        observation: EditObservation,
        info: Optional[Mapping[str, Any]],
    ) -> Mapping[str, Any]:
        phase = self._pacing_phase(info or {})
        return {
            "goal": self.goal,
            "level_window": to_json_tree(observation["level_window"]),
            "target": {
                "chunk": to_json_tree(observation["target_chunk"]),
                "offset": to_json_tree(observation["target_offset"]),
            },
            "player": to_json_tree(observation["player"]),
            "playing": bool(observation["playing"]),
            "generation": {
                "pacing_phase": phase,
                "recent_patches": list(self._history),
                "avoid_motifs": list(
                    dict.fromkeys(
                        item["motif"]
                        for item in self._history
                        if item["motif"] is not None
                    )
                ),
            },
            "info": to_json_tree(info or {}),
        }

    @staticmethod
    def _criterion(candidate: LevelCandidate) -> Any:
        if (
            candidate.preview is None
            and candidate.motif is None
            and candidate.difficulty is None
            and not candidate.tags
        ):
            return to_json_tree(candidate.description)
        criterion = {
            "description": to_json_tree(candidate.description),
        }
        if candidate.preview is not None:
            criterion["preview"] = list(candidate.preview)
        if candidate.motif is not None:
            criterion["motif"] = candidate.motif
        if candidate.difficulty is not None:
            criterion["difficulty"] = candidate.difficulty
        if candidate.tags:
            criterion["tags"] = list(candidate.tags)
        return criterion

    def _remember(self, candidate: LevelCandidate) -> None:
        self._history.append(
            {
                "candidate": candidate.key,
                "motif": candidate.motif,
                "difficulty": candidate.difficulty,
                "tags": list(candidate.tags),
            }
        )
        del self._history[: -self.history_size]
        self._selection_count += 1

    def _pacing_phase(self, info: Mapping[str, Any]) -> str:
        recent_deaths = info.get("recent_deaths", 0)
        if isinstance(recent_deaths, (int, float)) and recent_deaths >= 2:
            return "recovery"
        phases = ("setup", "build", "challenge", "recovery")
        return phases[self._selection_count % len(phases)]
