from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from gymnasium.spaces import Dict as DictSpace
from gymnasium.spaces import MultiDiscrete, Space

from decisionworld.mario.types import EditAction, EditObservation
from decisionworld.policy import (
    ActionProposal,
    ActionProposalPolicy,
    AsyncPolicy,
    InvalidPolicyActionError,
    PolicyDecision,
    PolicyError,
)
from decisionworld.serialization import to_json_tree
from decisionworld.structured import ChoiceField, StructuredActionClient

LEVEL_GENERATION_GUIDANCE = (
    "Generate the complete next region of one coherent, playable "
    "Mario level. All tile fields in this request belong to that same region "
    "and should form one structure together. Follow the requested goal, "
    "continue structures from the right edge of the existing level, preserve "
    "a traversable route, and avoid repeating exact previous columns. Empty "
    "means unsupported space; do not make the entire region empty unless it "
    "is an intentional traversable gap."
)

TILE_FIELD_INSTRUCTIONS = (
    "Supply the tile class for row {row}, column {column} of the region "
    "described by the shared generation guidance. Row 0 is the top and row "
    "{last_row} is the bottom."
)


class MarioGenerationError(PolicyError):
    """Raised when a tile-class mapping cannot form a valid edit action."""


@dataclass(frozen=True)
class TileClass:
    """A named model choice decoded to one environment tile ID."""

    tile_id: int
    description: Any
    symbol: str


def tile_field_name(row: int, column: int) -> str:
    return f"row{row}" if column == 0 else f"row{row}_column{column}"


def generation_state(
    observation: EditObservation,
    *,
    goal: str,
    tile_classes: Mapping[str, TileClass],
    demonstrations: Sequence[Mapping[str, Any]] = (),
    guidance: str = LEVEL_GENERATION_GUIDANCE,
    info: Optional[Mapping[str, Any]] = None,
) -> Mapping[str, Any]:
    environment_info = info or {}
    namespace = environment_info.get("decisionworld", {})
    generation = (
        namespace.get("generation", {}) if isinstance(namespace, Mapping) else {}
    )
    recent_actions = (
        namespace.get("semantic_action_history", [])
        if isinstance(namespace, Mapping)
        else []
    )
    tile_symbols = {
        tile_class.tile_id: tile_class.symbol
        for tile_class in tile_classes.values()
    }
    level_window = [
        "".join(tile_symbols.get(int(tile), "?") for tile in row)
        for row in observation["level_window"]
    ]
    return {
        "goal": goal,
        "guidance": guidance,
        "demonstrations": to_json_tree(list(demonstrations)),
        "tile_legend": {
            name: {
                "tile_id": tile_class.tile_id,
                "symbol": tile_class.symbol,
                "meaning": to_json_tree(tile_class.description),
            }
            for name, tile_class in tile_classes.items()
        },
        "level_window": level_window,
        "target": {
            "chunk": to_json_tree(observation["target_chunk"]),
            "offset": to_json_tree(observation["target_offset"]),
        },
        "player": to_json_tree(observation["player"]),
        "playing": bool(observation["playing"]),
        "generation": to_json_tree(generation),
        "recent_actions": to_json_tree(recent_actions),
    }


def generation_fields(
    shape: Tuple[int, int],
    tile_classes: Mapping[str, Any],
) -> Dict[str, ChoiceField]:
    return {
        tile_field_name(row, column): ChoiceField(
            instructions=TILE_FIELD_INSTRUCTIONS.format(
                row=row,
                column=column,
                last_row=shape[0] - 1,
            ),
            criteria=tile_classes,
        )
        for column in range(shape[1])
        for row in range(shape[0])
    }


class MarioGenerationPolicy(AsyncPolicy[EditObservation, EditAction]):
    """Predict one JSON mapping of tile classes for the next edit action."""

    def __init__(
        self,
        observation_space: Space[EditObservation],
        action_space: Space[EditAction],
        *,
        client: StructuredActionClient,
        tile_classes: Optional[Mapping[str, TileClass]] = None,
        demonstrations: Sequence[Mapping[str, Any]] = (),
        goal: str = "Extend the level with a fun, fair, traversable section.",
    ) -> None:
        super().__init__(observation_space, action_space)
        if not isinstance(action_space, DictSpace):
            raise TypeError("Mario generation requires a Dict action space")
        tiles_space = action_space["tiles"]
        if not isinstance(tiles_space, MultiDiscrete) or len(tiles_space.shape) != 2:
            raise TypeError("Mario generation requires a 2D MultiDiscrete tile space")
        self.client = client
        self.tile_shape = (int(tiles_space.shape[0]), int(tiles_space.shape[1]))
        max_tiles = int(np.min(tiles_space.nvec))
        default_symbols = "0123456789ABCDEFGHIJKLMNOP"
        classes = tile_classes or {
            str(tile_id): TileClass(
                tile_id,
                f"Mario tile ID {tile_id}",
                default_symbols[tile_id],
            )
            for tile_id in range(max_tiles)
        }
        if not 2 <= len(classes) <= 255:
            raise ValueError("tile_classes must contain between 2 and 255 classes")
        class_ids = {}
        used_tile_ids = set()
        for name, tile_class in classes.items():
            tile_id = tile_class.tile_id
            if not isinstance(tile_class.symbol, str) or len(tile_class.symbol) != 1:
                raise ValueError(
                    f"tile class {name!r} must have a one-character symbol"
                )
            if not 0 <= tile_id < max_tiles:
                raise ValueError(f"tile class {name!r} is outside the action space")
            if tile_id in used_tile_ids:
                raise ValueError(f"tile ID {tile_id} has more than one class name")
            used_tile_ids.add(tile_id)
            class_ids[str(name)] = tile_id
        self.classes = dict(classes)
        self.tile_classes = {
            str(name): tile_class.description
            for name, tile_class in classes.items()
        }
        self.class_ids = class_ids
        self.demonstrations = tuple(demonstrations)
        self.goal = goal

    async def act(
        self,
        observation: EditObservation,
        *,
        info: Optional[Mapping[str, Any]] = None,
    ) -> PolicyDecision[EditAction]:
        fields = generation_fields(self.tile_shape, self.tile_classes)
        started_at = perf_counter()
        result = await self.client.choose(
            state=generation_state(
                observation,
                goal=self.goal,
                tile_classes=self.classes,
                demonstrations=self.demonstrations,
                info=info,
            ),
            fields=fields,
        )
        if not isinstance(result.choice, Mapping):
            raise MarioGenerationError("provider returned a non-object tile choice")
        expected = set(fields)
        actual = set(result.choice)
        if actual != expected:
            raise MarioGenerationError(
                "provider tile fields do not match the action shape: "
                f"missing={sorted(expected - actual)!r}, "
                f"extra={sorted(actual - expected)!r}"
            )
        tiles = np.empty(self.tile_shape, dtype=np.int64)
        for column in range(self.tile_shape[1]):
            for row in range(self.tile_shape[0]):
                field = tile_field_name(row, column)
                selected = str(result.choice[field])
                try:
                    tiles[row, column] = self.class_ids[selected]
                except KeyError as error:
                    raise MarioGenerationError(
                        f"provider returned unknown tile class {selected!r} "
                        f"for field {field!r}"
                    ) from error
        action: EditAction = {
            "target_chunk": np.int64(observation["target_chunk"]),
            "target_offset": np.int64(observation["target_offset"]),
            "tiles": tiles,
        }
        if not self.action_space.contains(action):
            raise InvalidPolicyActionError(action)
        return PolicyDecision(
            action=action,
            info={
                **result.info,
                "choice": dict(result.choice),
                "latency_seconds": perf_counter() - started_at,
            },
        )

    async def aclose(self) -> None:
        await self.client.aclose()


SECTION_GENERATION_GUIDANCE = (
    "Generate the next four level columns as two consecutive two-column sections. "
    "Each section is empty space, a solid block stack, a one-tile-thick floating "
    "block, or one complete paired pipe. Height means stack height for block, "
    "vertical position above the bottom for floating_block, and exact pipe height "
    "for pipe. Follow the requested goal and continue the previous five ASCII "
    "columns with varied, traversable geometry."
)


def section_generation_fields(height: int) -> Dict[str, ChoiceField]:
    fields: Dict[str, ChoiceField] = {}
    for section in (1, 2):
        fields[f"section_{section}_type"] = ChoiceField(
            instructions=f"Choose the geometry type for section {section}.",
            criteria={
                "empty": "Two columns of empty space or a gap.",
                "block": "Two solid columns filled upward from the bottom.",
                "floating_block": "A two-column, one-tile-thick floating platform.",
                "pipe": "One complete paired pipe with supporting ground.",
            },
        )
        fields[f"section_{section}_height"] = ChoiceField(
            instructions=(
                f"Choose the height for section {section}. It is ignored for empty."
            ),
            criteria={
                f"height_{value}": (
                    "No height."
                    if value == 0
                    else f"Height {value} tiles above the bottom."
                )
                for value in range(height - 1)
            },
        )
    return fields


def format_section_choice(
    choice: Mapping[str, str],
) -> Dict[str, Dict[str, Any]]:
    return {
        f"section_{section}": {
            "type": str(choice[f"section_{section}_type"]),
            "height": int(
                str(choice[f"section_{section}_height"]).removeprefix("height_")
            ),
        }
        for section in (1, 2)
    }


def rasterize_section_action(
    choice: Mapping[str, Any],
    *,
    height: int,
    tile_ids: Mapping[str, int],
) -> np.ndarray:
    """Compile two semantic two-column sections into a concrete tile region."""

    required = {
        "empty",
        "ground",
        "brick",
        "pipe_top_left",
        "pipe_top_right",
        "pipe_left",
        "pipe_right",
    }
    missing = required - set(tile_ids)
    if missing:
        raise MarioGenerationError(
            f"section action is missing tile classes {sorted(missing)!r}"
        )

    tiles = np.full((height, 4), tile_ids["empty"], dtype=np.int64)
    for section in (1, 2):
        start = (section - 1) * 2
        section_type = str(choice[f"section_{section}_type"])
        selected_height = int(
            str(choice[f"section_{section}_height"]).removeprefix("height_")
        )
        if section_type == "empty":
            continue
        if section_type == "block":
            selected_height = max(1, min(selected_height, height))
            tiles[height - selected_height :, start : start + 2] = tile_ids["ground"]
            continue
        if section_type == "floating_block":
            selected_height = max(1, min(selected_height, height - 1))
            row = height - selected_height - 1
            tiles[row, start : start + 2] = tile_ids["brick"]
            continue
        if section_type == "pipe":
            selected_height = max(1, min(selected_height, height - 2))
            base = height - 2
            top = base - selected_height
            tiles[base:, start : start + 2] = tile_ids["ground"]
            tiles[top, start] = tile_ids["pipe_top_left"]
            tiles[top, start + 1] = tile_ids["pipe_top_right"]
            tiles[top + 1 : base, start] = tile_ids["pipe_left"]
            tiles[top + 1 : base, start + 1] = tile_ids["pipe_right"]
            continue
        raise MarioGenerationError(
            f"unsupported section type {section_type!r} in section {section}"
        )
    return tiles


class MarioSectionGenerationPolicy(
    ActionProposalPolicy[EditObservation, EditAction]
):
    """Score two consecutive two-column semantic sections in one request."""

    def __init__(
        self,
        observation_space: Space[EditObservation],
        action_space: Space[EditAction],
        *,
        client: StructuredActionClient,
        tile_classes: Mapping[str, TileClass],
        demonstrations: Sequence[Mapping[str, Any]] = (),
        goal: str = "Extend the level with a fun, fair, traversable section.",
    ) -> None:
        super().__init__(observation_space, action_space)
        if not isinstance(action_space, DictSpace):
            raise TypeError("Mario section generation requires a Dict action space")
        tiles_space = action_space["tiles"]
        if not isinstance(tiles_space, MultiDiscrete) or tiles_space.shape[1] != 4:
            raise TypeError(
                "Mario section generation requires a four-column tile action"
            )
        self.client = client
        self.height = int(tiles_space.shape[0])
        self.classes = dict(tile_classes)
        self.tile_ids = {
            name: tile_class.tile_id for name, tile_class in tile_classes.items()
        }
        self.demonstrations = tuple(demonstrations)
        self.goal = goal

    async def propose(
        self,
        observation: EditObservation,
        *,
        info: Optional[Mapping[str, Any]] = None,
    ) -> ActionProposal[EditAction]:
        fields = section_generation_fields(self.height)
        started_at = perf_counter()
        result = await self.client.choose(
            state=generation_state(
                observation,
                goal=self.goal,
                tile_classes=self.classes,
                demonstrations=self.demonstrations,
                guidance=SECTION_GENERATION_GUIDANCE,
                info=info,
            ),
            fields=fields,
        )
        expected = set(fields)
        actual = set(result.choice)
        if actual != expected:
            raise MarioGenerationError(
                "provider section fields do not match the action schema: "
                f"missing={sorted(expected - actual)!r}, "
                f"extra={sorted(actual - expected)!r}"
            )
        field_info = result.info.get("fields", {})
        probabilities = {}
        if isinstance(field_info, Mapping):
            for name in fields:
                diagnostics = field_info.get(name)
                raw = (
                    diagnostics.get("probabilities")
                    if isinstance(diagnostics, Mapping)
                    else None
                )
                probabilities[name] = dict(raw) if isinstance(raw, Mapping) else {}

        def decode(choice: Mapping[str, str]) -> EditAction:
            return {
                "target_chunk": np.int64(observation["target_chunk"]),
                "target_offset": np.int64(observation["target_offset"]),
                "tiles": rasterize_section_action(
                    choice,
                    height=self.height,
                    tile_ids=self.tile_ids,
                ),
            }

        return ActionProposal(
            provider_choice={
                name: str(value) for name, value in result.choice.items()
            },
            probabilities=probabilities,
            decode=decode,
            format_choice=format_section_choice,
            info={
                **result.info,
                "latency_seconds": perf_counter() - started_at,
            },
        )

    async def aclose(self) -> None:
        await self.client.aclose()
