"""Play and record Super Mario Bros with either RemoteDecisionPolicy or TransformersDecisionPolicy.

Usage
-----
1. Against any ``POST /v1/systemone`` server (llama-server d1-2B, SGLang, Jev, Liquid AI):

    PYTHONPATH=. python examples/play_mario.py \\
        --url http://127.0.0.1:8080 \\
        --model LiquidAI/d1-2B \\
        --output-dir runs/mario-remote

2. Locally in-process with HuggingFace Transformers (e.g. LiquidAI/d1-2B or a merged RL checkpoint):

    PYTHONPATH=. python examples/play_mario.py \\
        --model LiquidAI/d1-2B \\
        --output-dir runs/mario-local
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from decisiongym import (
    ActionHistory,
    DecisionPolicy,
    DecisionWrapper,
    EpisodeRecorder,
    RemoteDecisionPolicy,
    TransformersDecisionPolicy,
    rollout_group,
    save_episodes,
)
from envs.mario import MARIO_ACTIONS, MarioEnv, PlayerAction


def _write_video(frames: list, output_path: Path, fps: int = 6) -> None:
    from PIL import Image

    if not frames:
        return
    with tempfile.TemporaryDirectory(prefix="decisiongym-mario-vid-") as tmp:
        tmp_dir = Path(tmp)
        for idx, frame in enumerate(frames):
            Image.fromarray(frame).save(tmp_dir / f"frame-{idx:06d}.png")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(fps),
                "-i",
                str(tmp_dir / "frame-%06d.png"),
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(output_path),
            ],
            check=True,
        )


def play_mario(
    policy: DecisionPolicy,
    *,
    timer: int = 20,
    action_repeat: int = 8,
    greedy: bool = True,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    def factory():
        base = MarioEnv(timer=timer, action_repeat=action_repeat)
        with_history = ActionHistory(
            base,
            size=4,
            format_action=lambda a: PlayerAction(int(a)).name.lower(),
        )
        return EpisodeRecorder(
            DecisionWrapper(
                with_history,
                instruction=(
                    "You are playing Super Mario Bros. Choose Mario's next "
                    "controller action from the current game frame. Prefer "
                    "safe forward progress to the right while jumping over "
                    "enemies, pipes, walls, and gaps."
                ),
                actions=MARIO_ACTIONS,
                image_size=(256, 240),
            )
        )

    episodes = rollout_group(
        factory,
        policy,
        group_size=1,
        greedy=greedy,
        env_name="mario",
        compute_ref_logits=False,
    )
    ep = episodes[0]
    frames = [s.input.frame for s in ep.steps if s.input.frame is not None]

    summary: Dict[str, Any] = {
        "steps": len(ep.steps),
        "total_return": ep.total_return,
        "completion": float(ep.info.get("completion", 0.0)),
        "status": str(ep.info.get("status", "UNKNOWN")),
        "action_counts": {
            PlayerAction(idx).name.lower(): sum(1 for s in ep.steps if s.action == idx)
            for idx in MARIO_ACTIONS
        },
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_episodes(episodes, output_dir / "episodes.jsonl", include_frames=False)
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        try:
            _write_video(frames, output_dir / "gameplay.mp4")
            summary["video"] = str(output_dir / "gameplay.mp4")
        except (FileNotFoundError, subprocess.CalledProcessError):
            pass

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Mario with decisiongym")
    parser.add_argument(
        "--url",
        default=None,
        help="Optional POST /v1/systemone server URL (uses RemoteDecisionPolicy)",
    )
    parser.add_argument(
        "--model",
        default="LiquidAI/d1-2B",
        help="Model ID (passed to remote server or loaded locally via Transformers)",
    )
    parser.add_argument("--api-key", default=os.environ.get("TYPESAFE_API_KEY"))
    parser.add_argument("--timer", type=int, default=20)
    parser.add_argument("--action-repeat", type=int, default=8)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/mario"))
    args = parser.parse_args()

    if args.url:
        policy: DecisionPolicy = RemoteDecisionPolicy(
            base_url=args.url,
            model=args.model,
            api_key=args.api_key,
        )
    else:
        policy = TransformersDecisionPolicy(args.model)

    summary = play_mario(
        policy,
        timer=args.timer,
        action_repeat=args.action_repeat,
        greedy=not args.sample,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
