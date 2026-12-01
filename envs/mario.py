from __future__ import annotations

import io
import os
import subprocess
import tempfile
from enum import IntEnum
from importlib.metadata import distribution
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import gymnasium as gym
import numpy as np

from decisiongym import DecisionWrapper

ENVS_DIR = Path(__file__).resolve().parent
DEFAULT_LEVEL_PATH = ENVS_DIR / "levels" / "original-lvl-1.txt"
JAVA_BRIDGE_SOURCE = (
    ENVS_DIR / "mario_java" / "decisiongym" / "mario" / "LiveFrameMarioBatch.java"
)


class PlayerAction(IntEnum):
    NOOP = 0
    LEFT = 1
    RIGHT = 2
    JUMP = 3
    LEFT_JUMP = 4
    RIGHT_JUMP = 5


MARIO_ACTIONS: Dict[int, str] = {
    int(PlayerAction.NOOP): (
        "Press nothing only when movement would immediately be unsafe."
    ),
    int(PlayerAction.LEFT): "Move left to retreat from an immediate hazard.",
    int(PlayerAction.RIGHT): (
        "Move right when the next several cells ahead are clearly open."
    ),
    int(PlayerAction.JUMP): (
        "Jump vertically when horizontal movement is currently unsafe."
    ),
    int(PlayerAction.LEFT_JUMP): (
        "Retreat left while jumping over an immediate hazard."
    ),
    int(PlayerAction.RIGHT_JUMP): (
        "Advance right while jumping over an enemy, pipe, wall, gap, or "
        "uncertain obstacle."
    ),
}

_COMPILED_CLASSES: Optional[Path] = None


def _mario_jar() -> Path:
    dist = distribution("mario-gpt")
    path = Path(dist.locate_file(Path("mario_gpt/simulator/PlayAstar.jar")))
    if not path.exists():
        raise FileNotFoundError(f"Mario simulator jar not found at {path}")
    return path


def _mario_image_dir() -> Path:
    dist = distribution("mario-gpt")
    path = Path(dist.locate_file(Path("mario_gpt/simulator/img")))
    if not path.exists():
        raise FileNotFoundError(f"Mario sprite directory not found at {path}")
    return path


def _java_home() -> Optional[Path]:
    configured = os.environ.get("JAVA_HOME")
    if configured:
        return Path(configured)
    homebrew_java = Path("/opt/homebrew/opt/openjdk/libexec/openjdk.jdk/Contents/Home")
    if homebrew_java.exists():
        return homebrew_java
    return None


def _ensure_jvm_and_bridge() -> Any:
    """Compile LiveFrameMarioBatch.java once and start the JVM via JPype."""

    global _COMPILED_CLASSES
    import jpype

    if _COMPILED_CLASSES is None:
        output = Path(tempfile.mkdtemp(prefix="decisiongym-mario-classes-"))
        home = _java_home()
        javac = "javac" if home is None else str(home / "bin/javac")
        subprocess.run(
            [
                javac,
                "-classpath",
                str(_mario_jar()),
                "-d",
                str(output),
                str(JAVA_BRIDGE_SOURCE),
            ],
            check=True,
        )
        _COMPILED_CLASSES = output

    if not jpype.isJVMStarted():
        home = _java_home()
        classpath = [str(_COMPILED_CLASSES), str(_mario_jar())]
        if home is not None and (home / "lib/server/libjvm.dylib").exists():
            jpype.startJVM(str(home / "lib/server/libjvm.dylib"), classpath=classpath)
        else:
            jpype.startJVM(classpath=classpath)

    return jpype.JClass("decisiongym.mario.LiveFrameMarioBatch")


def _action_to_buttons(action: PlayerAction, *, jump_pressed: bool) -> List[bool]:
    buttons = [False] * 5
    if action in (PlayerAction.LEFT, PlayerAction.LEFT_JUMP):
        buttons[0] = True
    if action in (PlayerAction.RIGHT, PlayerAction.RIGHT_JUMP):
        buttons[1] = True
    if (
        action in (PlayerAction.JUMP, PlayerAction.LEFT_JUMP, PlayerAction.RIGHT_JUMP)
        and jump_pressed
    ):
        buttons[4] = True
    return buttons


def _decode_png_rgb(png_bytes: bytes) -> np.ndarray:
    from PIL import Image

    with Image.open(io.BytesIO(png_bytes)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


class MarioEnv(gym.Env):
    """Headless Gymnasium Mario environment backed by mario-gpt's Java simulator."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        level: Union[str, Path] = DEFAULT_LEVEL_PATH,
        *,
        timer: int = 20,
        action_repeat: int = 8,
        completion_scale: float = 100.0,
        win_bonus: float = 100.0,
        death_penalty: float = -25.0,
        no_progress_penalty: float = -0.05,
        progress_threshold: float = 0.005,
        render_mode: Optional[str] = "rgb_array",
    ) -> None:
        super().__init__()
        if isinstance(level, Path) or (
            isinstance(level, str) and "\n" not in level and Path(level).exists()
        ):
            self.level_text = Path(level).read_text(encoding="utf-8")
        else:
            self.level_text = str(level)
        self.timer = timer
        self.action_repeat = action_repeat
        self.completion_scale = completion_scale
        self.win_bonus = win_bonus
        self.death_penalty = death_penalty
        self.no_progress_penalty = no_progress_penalty
        self.progress_threshold = progress_threshold
        self.render_mode = render_mode

        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(240, 256, 3), dtype=np.uint8
        )
        self.action_space = gym.spaces.Discrete(len(PlayerAction))

        self._batch: Any = None
        self._last_frame: Optional[np.ndarray] = None
        self._completion: float = 0.0
        self._steps: int = 0

    def _render_current(self) -> np.ndarray:
        raw_frames = self._batch.renderFrames([0])
        frame = _decode_png_rgb(bytes(raw_frames[0]))
        self._last_frame = frame
        return frame

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if options and "level" in options:
            lvl = options["level"]
            self.level_text = (
                Path(lvl).read_text(encoding="utf-8")
                if isinstance(lvl, Path)
                else str(lvl)
            )
        BatchCls = _ensure_jvm_and_bridge()
        self._batch = BatchCls()
        self._batch.initialize(
            self.level_text,
            int(self.timer),
            str(_mario_image_dir()) + "/",
            1,
        )
        self._completion = float(self._batch.completion(0))
        self._steps = 0
        frame = self._render_current()
        return frame, {
            "completion": self._completion,
            "status": str(self._batch.status(0)),
            "steps": self._steps,
        }

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if self._batch is None:
            raise RuntimeError("reset() must be called before step()")
        act = PlayerAction(int(action))
        for sub in range(self.action_repeat):
            if not bool(self._batch.isRunning(0)):
                break
            jump_pressed = sub < self.action_repeat - 1 or self.action_repeat == 1
            buttons = _action_to_buttons(act, jump_pressed=jump_pressed)
            self._batch.step([buttons])

        self._steps += 1
        new_completion = float(self._batch.completion(0))
        status = str(self._batch.status(0))
        running = bool(self._batch.isRunning(0))

        delta = new_completion - self._completion
        self._completion = new_completion

        reward = delta * self.completion_scale
        if delta < self.progress_threshold:
            reward += self.no_progress_penalty

        terminated = False
        truncated = False
        if not running:
            if status == "WIN":
                reward += self.win_bonus
                terminated = True
            elif status == "TIME_OUT":
                truncated = True
            else:
                reward += self.death_penalty
                terminated = True

        frame = self._render_current()
        return (
            frame,
            float(reward),
            terminated,
            truncated,
            {
                "completion": new_completion,
                "status": status,
                "steps": self._steps,
                "success": status == "WIN",
            },
        )

    def render(self) -> Optional[np.ndarray]:
        if self.render_mode == "rgb_array":
            return self._last_frame
        return None


def make_mario_env(
    *,
    level: Union[str, Path] = DEFAULT_LEVEL_PATH,
    timer: int = 20,
    action_repeat: int = 8,
    image_size: Optional[Tuple[int, int]] = (256, 240),
) -> DecisionWrapper:
    """Create a multimodal Mario env wrapped with DecisionWrapper."""

    base = MarioEnv(
        level=level,
        timer=timer,
        action_repeat=action_repeat,
        render_mode="rgb_array",
    )
    return DecisionWrapper(
        base,
        instruction=(
            "You are playing Super Mario Bros. Choose Mario's next controller "
            "action from the current game frame. Prefer safe forward progress "
            "to the right while jumping over enemies, pipes, walls, and gaps."
        ),
        actions=MARIO_ACTIONS,
        image_size=image_size,
    )


__all__ = [
    "DEFAULT_LEVEL_PATH",
    "MARIO_ACTIONS",
    "MarioEnv",
    "PlayerAction",
    "make_mario_env",
]
