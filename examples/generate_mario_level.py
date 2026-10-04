from __future__ import annotations

import argparse
import asyncio
import json
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from typesafe_sdk import AsyncTypeSafeClient

from decisionworld import (
    CategoricalActionPolicy,
    JevActionClient,
    MarioConfig,
    MarioGenerationEnvironment,
    MarioSectionGenerationPolicy,
    RollingLevel,
    SGLangActionClient,
    StructuredActionClient,
    TileClass,
    to_json_tree,
)

(
    EMPTY,
    GROUND,
    BRICK,
    ENEMY,
    PIPE_TOP_LEFT,
    PIPE_TOP_RIGHT,
    PIPE_LEFT,
    PIPE_RIGHT,
    COIN,
) = range(9)
TILE_CHARS = {
    EMPTY: "-",
    GROUND: "X",
    BRICK: "S",
    ENEMY: "E",
    PIPE_TOP_LEFT: "<",
    PIPE_TOP_RIGHT: ">",
    PIPE_LEFT: "[",
    PIPE_RIGHT: "]",
    COIN: "o",
}
TILE_CLASSES = {
    "empty": TileClass(EMPTY, "Empty sky; passable but unsupported.", "-"),
    "ground": TileClass(GROUND, "Solid ground block.", "X"),
    "brick": TileClass(BRICK, "Breakable brick or elevated platform block.", "S"),
    "enemy": TileClass(ENEMY, "Enemy occupying this cell.", "E"),
    "pipe_top_left": TileClass(PIPE_TOP_LEFT, "Left half of a pipe top.", "<"),
    "pipe_top_right": TileClass(PIPE_TOP_RIGHT, "Right half of a pipe top.", ">"),
    "pipe_left": TileClass(PIPE_LEFT, "Left half of a pipe body.", "["),
    "pipe_right": TileClass(PIPE_RIGHT, "Right half of a pipe body.", "]"),
    "coin": TileClass(COIN, "Collectible coin.", "o"),
}


def demonstration(
    goal: str,
    level_window: list[str],
    section_1: tuple[str, int],
    section_2: tuple[str, int],
) -> dict[str, object]:
    if len(level_window) != 14:
        raise ValueError("Mario demonstrations must contain exactly fourteen rows")
    return {
        "state": {
            "goal": goal,
            "level_window": level_window,
        },
        "choice": {
            "section_1_type": section_1[0],
            "section_1_height": f"height_{section_1[1]}",
            "section_2_type": section_2[0],
            "section_2_height": f"height_{section_2[1]}",
        },
    }


SECTION_DEMONSTRATIONS = (
    demonstration(
        "Floating sky level",
        ["-----"] * 12 + ["XXXXX", "XXXXX"],
        ("floating_block", 6),
        ("empty", 0),
    ),
    demonstration(
        "Floating sky level",
        ["-----"] * 7 + ["---SS"] + ["-----"] * 6,
        ("empty", 0),
        ("floating_block", 8),
    ),
    demonstration(
        "Floating sky level",
        ["-----"] * 6 + ["-SSSS"] + ["-----"] * 7,
        ("floating_block", 7),
        ("floating_block", 5),
    ),
    demonstration(
        "Floating sky level",
        ["-----"] * 14,
        ("empty", 0),
        ("block", 2),
    ),
    demonstration(
        "Extend the level with varied traversable terrain",
        ["-----"] * 12 + ["XXXXX", "XXXXX"],
        ("block", 3),
        ("block", 2),
    ),
    demonstration(
        "Huge pipe mountain range",
        ["-----"] * 12 + ["XXXXX", "XXXXX"],
        ("block", 2),
        ("pipe", 4),
    ),
    demonstration(
        "Huge pipe mountain range",
        ["-----"] * 8 + ["---<>", "---[]", "---[]", "---[]", "XXXXX", "XXXXX"],
        ("pipe", 6),
        ("block", 2),
    ),
    demonstration(
        "Huge pipe mountain range",
        ["-----"] * 6
        + ["---<>", "---[]", "---[]", "---[]", "---[]", "---[]", "XXXXX", "XXXXX"],
        ("pipe", 3),
        ("pipe", 5),
    ),
    demonstration(
        "Huge pipe mountain range",
        ["-----"] * 9 + ["---<>", "---[]", "---[]", "XXXXX", "XXXXX"],
        ("empty", 0),
        ("block", 2),
    ),
)

SPRITES = {
    "-": "smb-background.png",
    "X": "smb-unpassable.png",
    "S": "smb-breakable.png",
    "E": "smb-enemy.png",
    "<": "smb-tube-top-left.png",
    ">": "smb-tube-top-right.png",
    "[": "smb-tube-lower-left.png",
    "]": "smb-tube-lower-right.png",
    "o": "smb-coin.png",
}


def ascii_rows(level: np.ndarray) -> tuple[str, ...]:
    return tuple("".join(TILE_CHARS[int(tile)] for tile in row) for row in level)


def tile_images() -> dict[str, Image.Image]:
    root = Path(distribution("mario-gpt").locate_file("mario_gpt/data/tiles"))
    return {
        character: Image.open(root / filename).convert("RGB")
        for character, filename in SPRITES.items()
    }


def render_level(
    level: np.ndarray,
    *,
    width: int,
    start: int = 0,
    selected: int | None = None,
) -> Image.Image:
    sprites = tile_images()
    tile_width, tile_height = sprites["-"].size
    image = Image.new("RGB", (width * tile_width, level.shape[0] * tile_height))
    for y in range(level.shape[0]):
        for x in range(width):
            source_x = start + x
            tile = int(level[y, source_x]) if source_x < level.shape[1] else EMPTY
            image.paste(sprites[TILE_CHARS[tile]], (x * tile_width, y * tile_height))
    if selected is not None:
        draw = ImageDraw.Draw(image)
        draw.rectangle(
            (
                (selected - start) * tile_width,
                0,
                (level.shape[1] - start) * tile_width - 1,
                image.height - 1,
            ),
            outline=(255, 220, 0),
            width=2,
        )
    return image


async def generate(
    output_dir: Path,
    prompt: str,
    patches: int,
    *,
    client: StructuredActionClient,
    temperature: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    config = MarioConfig(batch_width=4, context_width=5)
    seed = np.full((config.level_height, 16), EMPTY, dtype=np.int64)
    seed[-2:, :] = GROUND
    state = RollingLevel(seed, config)
    environment = MarioGenerationEnvironment(state, max_patches=patches)

    base_policy = MarioSectionGenerationPolicy(
        environment.observation_space,
        environment.action_space,
        client=client,
        tile_classes=TILE_CLASSES,
        demonstrations=SECTION_DEMONSTRATIONS,
        goal=prompt,
    )
    policy = CategoricalActionPolicy(base_policy, temperature=temperature)
    policy.reset(seed=7)
    observation, info = environment.reset(seed=7)
    frames = [render_level(state.snapshot(), width=40)]
    selections = []
    while True:
        frontier = state.frontier_column
        decision = await policy.act(observation, info=info)
        observation, _, terminated, truncated, info = environment.step(decision.action)
        selections.append(
            {
                "region": len(selections),
                "tiles": list(ascii_rows(decision.action["tiles"])),
                "decision": to_json_tree(decision.info),
            }
        )
        frames.append(
            render_level(
                state.snapshot(),
                width=40,
                start=max(0, state.frontier_column - 40),
                selected=frontier,
            )
        )
        if terminated or truncated:
            break

    frames[0].save(
        output_dir / "generation.gif",
        save_all=True,
        append_images=frames[1:],
        duration=900,
        loop=0,
    )
    level = state.snapshot()
    render_level(level, width=level.shape[1]).save(output_dir / "final.png")
    (output_dir / "level.txt").write_text(
        "\n".join(ascii_rows(level)) + "\n",
        encoding="utf-8",
    )
    (output_dir / "selections.json").write_text(
        json.dumps(selections, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"prompt": prompt, "selections": selections}, indent=2))
    print(f"gif: {output_dir / 'generation.gif'}")


async def run(args: argparse.Namespace) -> None:
    if args.client == "jev":
        async with AsyncTypeSafeClient() as sdk:
            await generate(
                args.output_dir,
                args.prompt,
                args.patches,
                client=JevActionClient(sdk),
                temperature=args.temperature,
            )
        return
    await generate(
        args.output_dir,
        args.prompt,
        args.patches,
        temperature=args.temperature,
        client=SGLangActionClient(
            model=args.model,
            base_url=args.sglang_url,
            timeout=args.timeout,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--patches", type=int, default=12)
    parser.add_argument("--client", choices=("jev", "sglang"), default="jev")
    parser.add_argument("--sglang-url", default="http://127.0.0.1:30000")
    parser.add_argument("--model", default="Qwen/Qwen3.5-27B-FP8")
    parser.add_argument("--timeout", type=float, default=1200.0)
    parser.add_argument("--temperature", type=float, default=0.3)
    args = parser.parse_args()
    if args.patches <= 0:
        raise ValueError("--patches must be positive")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
