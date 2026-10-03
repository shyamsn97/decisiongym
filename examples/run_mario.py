from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import tempfile
from importlib.metadata import distribution
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import gymnasium as gym
import jpype
import jpype.imports
import numpy as np

from decisionworld import (
    AsyncPolicy,
    JevActionClient,
    PlayerAction,
    Policy,
    PolicyDecision,
    SGLangActionClient,
    VisionPolicy,
    to_json_tree,
)
from decisionworld.mario.frame import centered_ascii_frame, decode_png_frame
from decisionworld.mario.types import (
    MarioConfig,
    PLAYER_ACTION_CRITERIA,
    PLAYER_ACTION_IDS,
    PlayObservation,
)


def mario_jar() -> Path:
    dist = distribution("mario-gpt")
    relative = Path("mario_gpt/simulator/PlayAstar.jar")
    path = Path(dist.locate_file(relative))
    if not path.exists():
        raise FileNotFoundError(f"Mario runtime not found at {path}")
    return path


def mario_image_dir() -> Path:
    dist = distribution("mario-gpt")
    path = Path(dist.locate_file(Path("mario_gpt/simulator/img")))
    if not path.exists():
        raise FileNotFoundError(f"Mario images not found at {path}")
    return path


def java_home() -> Optional[Path]:
    configured = os.environ.get("JAVA_HOME")
    if configured:
        return Path(configured)

    homebrew_java = Path("/opt/homebrew/opt/openjdk/libexec/openjdk.jdk/Contents/Home")
    if homebrew_java.exists():
        return homebrew_java
    return None


def compile_agent_adapter() -> Path:
    java_sources = Path(__file__).parent / "java"
    sources = [
        java_sources / "decisionworld/bridge/DelegatingAgent.java",
        java_sources / "decisionworld/bridge/LiveFrameAgent.java",
        java_sources / "decisionworld/bridge/LiveFrameMarioGame.java",
        java_sources / "decisionworld/recording/SpriteReplayRecorder.java",
    ]
    output = Path(tempfile.mkdtemp(prefix="decisionworld-java-classes-"))
    home = java_home()
    javac = "javac" if home is None else str(home / "bin/javac")
    subprocess.run(
        [
            javac,
            "-classpath",
            str(mario_jar()),
            "-d",
            str(output),
            *(str(source) for source in sources),
        ],
        check=True,
    )
    return output


def start_jvm(adapter_classes: Path) -> None:
    if not jpype.isJVMStarted():
        home = java_home()
        classpath = [str(adapter_classes), str(mario_jar())]
        if home is None:
            jpype.startJVM(classpath=classpath)
            return

        jvm = home / "lib/server/libjvm.dylib"
        jpype.startJVM(str(jvm), classpath=classpath)


class SpriteReplayRecorder:
    def __init__(
        self,
        output: Path,
        adapter_classes: Path,
        level_path: Path,
        timer: int,
        fps: int = 10,
    ) -> None:
        self.output = output
        self.adapter_classes = adapter_classes
        self.level_path = level_path
        self.timer = timer
        self.fps = fps
        self.capture_every = max(1, round(30 / fps))
        self.frame_count = 0
        self.actions_path = output.with_name("replay-actions.txt")
        self._actions = self.actions_path.open("w", encoding="utf-8")
        self._temporary_directory = tempfile.TemporaryDirectory(
            prefix="decisionworld-mario-frames-"
        )

    def capture(self, buttons: list[bool]) -> None:
        encoded = "".join("1" if pressed else "0" for pressed in buttons)
        self._actions.write(encoded + "\n")

    def finish(self) -> None:
        self._actions.close()
        home = java_home()
        java = "java" if home is None else str(home / "bin/java")
        frames_dir = Path(self._temporary_directory.name)
        subprocess.run(
            [
                java,
                "-classpath",
                os.pathsep.join([str(self.adapter_classes), str(mario_jar())]),
                "decisionworld.recording.SpriteReplayRecorder",
                str(self.level_path),
                str(self.actions_path),
                str(mario_image_dir()) + "/",
                str(frames_dir),
                str(self.timer),
                str(self.capture_every),
            ],
            check=True,
        )
        frames = Path(self._temporary_directory.name) / "frame-%06d.png"
        self.frame_count = sum(1 for _ in frames_dir.glob("frame-*.png"))
        if self.frame_count == 0:
            raise RuntimeError("Mario sprite replay captured no frames")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(self.fps),
                "-i",
                str(frames),
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(self.output),
            ],
            check=True,
        )
        self._temporary_directory.cleanup()


class DecisionMarioAgent:
    def __init__(
        self,
        policy: AsyncPolicy[Any, int],
        trace_path: Path,
        recorder: SpriteReplayRecorder,
        level_rows: list[str],
        *,
        action_repeat: int,
    ) -> None:
        self.policy = policy
        self.trace_path = trace_path
        self.recorder = recorder
        self.level_rows = level_rows
        self.action_repeat = action_repeat
        self.loop = asyncio.new_event_loop()
        self.tick = 0
        self.remaining_repeats = 0
        self.current_action = PlayerAction.NOOP
        self._trace = trace_path.open("w", encoding="utf-8")
        self._boolean_array = jpype.JArray(jpype.JBoolean)
        self._frames_directory = trace_path.parent / "frames"
        self._last_frame_path: Optional[Path] = None

    def initialize(self, model: Any, timer: Any) -> None:
        self.tick = 0
        self.remaining_repeats = 0
        self.current_action = PlayerAction.NOOP

    def getActions(self, model: Any, timer: Any) -> Any:
        return self._get_actions(model)

    def _get_actions(
        self,
        model: Any,
        png_frame: Optional[Any] = None,
    ) -> Any:
        observation, info = self._observation(model, png_frame)
        if self.remaining_repeats == 0:
            decision = self.loop.run_until_complete(
                self.policy.act(observation, info=info)
            )
            self.current_action = PlayerAction(int(decision.action))
            self.remaining_repeats = self.action_repeat
            self._write_trace(observation, info, decision.info)

        self.remaining_repeats -= 1
        self.tick += 1
        buttons = self._buttons(
            self.current_action,
            jump_pressed=self.remaining_repeats > 0,
        )
        self.recorder.capture(buttons)
        return self._boolean_array(buttons)

    def getAgentName(self) -> str:
        return "DecisionWorldMarioPolicy"

    def close(self) -> None:
        self.loop.run_until_complete(self.policy.aclose())
        self.loop.close()
        self._trace.close()

    def _observation(
        self,
        model: Any,
        png_frame: Optional[Any] = None,
    ) -> tuple[Any, Dict[str, Any]]:
        position = [float(value) for value in model.getMarioFloatPos()]
        velocity = [float(value) for value in model.getMarioFloatVelocity()]
        tile_x = position[0] / 16.0
        tile_y = position[1] / 16.0
        chunk_x = int(tile_x // 64)
        symbolic_observation: PlayObservation = {
            "player": {
                "chunk_x": np.int64(chunk_x),
                "position": np.array(
                    [tile_x - chunk_x * 64, tile_y],
                    dtype=np.float32,
                ),
                "velocity": np.array(
                    [velocity[0] / 16.0, velocity[1] / 16.0],
                    dtype=np.float32,
                ),
                "power": np.int64(model.getMarioMode()),
                "on_ground": np.int64(model.isMarioOnGround()),
            },
            "viewport": centered_ascii_frame(
                self.level_rows,
                int(tile_x),
                width=MarioConfig.viewport_width,
            ),
            "tick": np.int64(self.tick),
        }
        info = {
            "completion": float(model.getCompletionPercentage()),
            "remaining_time": int(model.getRemainingTime()),
            "can_jump": bool(model.mayMarioJump()),
        }
        if png_frame is None:
            return symbolic_observation, info
        encoded_frame = bytes(png_frame)
        self._frames_directory.mkdir(parents=True, exist_ok=True)
        self._last_frame_path = self._frames_directory / (f"frame-{self.tick:06d}.png")
        self._last_frame_path.write_bytes(encoded_frame)
        return decode_png_frame(encoded_frame), info

    def _write_trace(
        self,
        observation: Any,
        info: Mapping[str, Any],
        decision_info: Mapping[str, Any],
    ) -> None:
        serialized_observation = (
            {
                "type": "rgb",
                "shape": list(observation.shape),
                "tick": self.tick,
                "path": (
                    None
                    if self._last_frame_path is None
                    else str(self._last_frame_path.relative_to(self.trace_path.parent))
                ),
            }
            if isinstance(observation, np.ndarray) and observation.ndim == 3
            else to_json_tree(observation)
        )
        record = {
            "tick": self.tick,
            "observation": serialized_observation,
            "environment_info": to_json_tree(info),
            "action": int(self.current_action),
            "action_name": self.current_action.name,
            "decision_info": to_json_tree(decision_info),
        }
        self._trace.write(json.dumps(record, separators=(",", ":")) + "\n")
        self._trace.flush()

    @staticmethod
    def _buttons(
        action: PlayerAction,
        *,
        jump_pressed: bool,
    ) -> list[bool]:
        buttons = [False] * 5
        if action in (PlayerAction.LEFT, PlayerAction.LEFT_JUMP):
            buttons[0] = True
        if action in (PlayerAction.RIGHT, PlayerAction.RIGHT_JUMP):
            buttons[1] = True
        if (
            action
            in (
                PlayerAction.JUMP,
                PlayerAction.LEFT_JUMP,
                PlayerAction.RIGHT_JUMP,
            )
            and jump_pressed
        ):
            buttons[4] = True
        return buttons


class LiveFrameDecisionMarioAgent(DecisionMarioAgent):
    def getActions(
        self,
        model: Any,
        timer: Any,
        png_frame: Any,
    ) -> Any:
        return self._get_actions(model, png_frame)


class FixedPolicy(AsyncPolicy[PlayObservation, int]):
    def __init__(self, action: PlayerAction) -> None:
        super().__init__(gym.spaces.Dict({}), gym.spaces.Discrete(6))
        self.action = action

    async def act(self, observation, *, info=None):
        return PolicyDecision(
            action=self.action,
            info={"source": "fixed"},
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--level",
        type=Path,
        default=Path(__file__).parent / "levels/original-lvl-1.txt",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timer", type=int, default=12)
    parser.add_argument("--action-repeat", type=int, default=8)
    parser.add_argument("--record-fps", type=int, default=10)
    parser.add_argument(
        "--client",
        choices=("jev", "sglang"),
        default="jev",
    )
    parser.add_argument(
        "--sglang-url",
        default="http://127.0.0.1:30000",
    )
    parser.add_argument("--sglang-timeout", type=float, default=120.0)
    parser.add_argument("--model", default="jev-latest")
    parser.add_argument(
        "--vision",
        action="store_true",
        help="Use live rendered RGB frames with VisionPolicy (SGLang only).",
    )
    parser.add_argument(
        "--fixed-action",
        choices=[action.name.lower() for action in PlayerAction],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = args.output_dir / "trace.jsonl"
    video_path = args.output_dir / "gameplay.mp4"
    result_path = args.output_dir / "result.json"

    adapter_classes = compile_agent_adapter()
    start_jvm(adapter_classes)
    MarioAgent = jpype.JClass("engine.core.MarioAgent")
    MarioGame = jpype.JClass("engine.core.MarioGame")
    DelegatingAgent = jpype.JClass("decisionworld.bridge.DelegatingAgent")
    LiveFrameAgent = jpype.JClass("decisionworld.bridge.LiveFrameAgent")
    LiveFrameMarioGame = jpype.JClass("decisionworld.bridge.LiveFrameMarioGame")

    client = None
    if args.vision and args.client != "sglang" and not args.fixed_action:
        raise ValueError("--vision currently requires --client sglang")
    if args.fixed_action:
        policy = FixedPolicy(PlayerAction[args.fixed_action.upper()])
    elif args.client == "sglang":
        model = (
            "Qwen/Qwen3.5-27B-FP8"
            if args.vision and args.model == "jev-latest"
            else args.model
        )
        client = SGLangActionClient(
            model=model,
            base_url=args.sglang_url,
            timeout=args.sglang_timeout,
        )
        policy = (
            VisionPolicy(
                gym.spaces.Box(
                    0,
                    255,
                    shape=(240, 256, 3),
                    dtype=np.uint8,
                ),
                gym.spaces.Discrete(6),
                client=client,
                instructions=(
                    "Choose Mario's next controller action from the current "
                    "rendered game frame. Prefer safe forward progress."
                ),
                criteria=PLAYER_ACTION_CRITERIA,
                decode=PLAYER_ACTION_IDS.__getitem__,
                normalize=lambda value: value.strip().lower(),
            )
            if args.vision
            else Policy(
                gym.spaces.Dict({}),
                gym.spaces.Discrete(6),
                client=client,
                instructions="Choose Mario's next controller action.",
                criteria=PLAYER_ACTION_CRITERIA,
                decode=PLAYER_ACTION_IDS.__getitem__,
                state_encoder=lambda observation, info: to_json_tree(observation),
                normalize=lambda value: value.strip().lower(),
            )
        )
    else:
        from typesafe_sdk import AsyncTypeSafeClient

        client = AsyncTypeSafeClient()
        policy = Policy(
            gym.spaces.Dict({}),
            gym.spaces.Discrete(6),
            client=JevActionClient(client),
            instructions="Choose Mario's next controller action.",
            criteria=PLAYER_ACTION_CRITERIA,
            decode=PLAYER_ACTION_IDS.__getitem__,
            state_encoder=lambda observation, info: to_json_tree(observation),
            normalize=lambda value: value.strip().lower(),
        )
    level = args.level.read_text(encoding="utf-8")
    level_rows = [row for row in level.splitlines() if row]
    recorder = SpriteReplayRecorder(
        video_path,
        adapter_classes,
        args.level,
        args.timer,
        fps=args.record_fps,
    )
    agent_class = LiveFrameDecisionMarioAgent if args.vision else DecisionMarioAgent
    agent = agent_class(
        policy,
        trace_path,
        recorder,
        level_rows,
        action_repeat=args.action_repeat,
    )
    if args.vision:
        proxy = jpype.JProxy(LiveFrameAgent, inst=agent)
        game = LiveFrameMarioGame()
    else:
        proxy = jpype.JProxy(MarioAgent, inst=agent)
        proxy = DelegatingAgent(proxy)
        game = MarioGame()
    try:
        result = (
            game.play(
                proxy,
                level,
                args.timer,
                str(mario_image_dir()) + "/",
            )
            if args.vision
            else game.playAstar(
                proxy,
                level,
                args.timer,
                False,
            )
        )
    finally:
        agent.close()
        recorder.finish()

    summary = {
        "status": str(result.getGameStatus()),
        "completion": float(result.getCompletionPercentage()),
        "lives": int(result.getCurrentLives()),
        "coins": int(result.getCurrentCoins()),
        "remaining_time": int(result.getRemainingTime()),
        "decisions": sum(1 for _ in trace_path.open(encoding="utf-8")),
        "video_frames": recorder.frame_count,
    }
    result_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(f"trace: {trace_path}")
    print(f"video: {video_path}")
    jpype.shutdownJVM()


if __name__ == "__main__":
    main()
