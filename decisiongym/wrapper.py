from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union
from uuid import uuid4

import gymnasium as gym
import numpy as np

FrameFn = Callable[[gym.Env, Any, Mapping[str, Any]], Optional[np.ndarray]]
TextFn = Callable[[Any, Mapping[str, Any]], Optional[str]]


@dataclass(frozen=True)
class DecisionInput:
    """Single multimodal decision prompt for a System-1 policy."""

    instruction: str
    actions: Mapping[int, str]
    frame: Optional[np.ndarray] = None
    text: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.instruction:
            raise ValueError("instruction cannot be empty")
        if len(self.actions) < 2:
            raise ValueError("at least two discrete actions are required")

    @property
    def action_ids(self) -> Tuple[int, ...]:
        return tuple(self.actions.keys())

    @property
    def action_descriptions(self) -> Tuple[str, ...]:
        return tuple(self.actions.values())


def _normalize_actions(
    actions: Union[Mapping[int, str], Sequence[str]],
) -> Dict[int, str]:
    if isinstance(actions, Mapping):
        normalized = {int(k): str(v) for k, v in actions.items()}
    else:
        normalized = {idx: str(desc) for idx, desc in enumerate(actions)}
    if len(normalized) < 2:
        raise ValueError("actions must contain at least two options")
    return normalized


def _resize_rgb(frame: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    if frame.ndim != 3 or frame.shape[2] not in (3, 4):
        raise ValueError(f"expected RGB(A) image, got shape {frame.shape}")
    rgb = np.ascontiguousarray(frame[..., :3], dtype=np.uint8)
    width, height = size
    if rgb.shape[1] == width and rgb.shape[0] == height:
        return rgb
    try:
        from PIL import Image
    except ImportError:
        ys = np.linspace(0, rgb.shape[0] - 1, height).astype(np.int64)
        xs = np.linspace(0, rgb.shape[1] - 1, width).astype(np.int64)
        return np.ascontiguousarray(rgb[np.ix_(ys, xs)])
    resized = Image.fromarray(rgb).resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def _default_frame(
    env: gym.Env,
    observation: Any,
    _info: Mapping[str, Any],
) -> Optional[np.ndarray]:
    if (
        isinstance(observation, np.ndarray)
        and observation.ndim == 3
        and observation.shape[2] in (3, 4)
        and observation.dtype == np.uint8
    ):
        return observation[..., :3]
    if getattr(env, "render_mode", None) == "rgb_array":
        rendered = env.render()
        if isinstance(rendered, np.ndarray) and rendered.ndim == 3:
            return rendered[..., :3]
    return None


class DecisionWrapper(gym.Wrapper):
    """Wrap any Gymnasium env with validated Discrete actions and RGB/text decisions.

    - Enforces a ``Discrete(K)`` action space (remapping subsets or using
      ``action_map`` for continuous / non-Discrete envs).
    - When ``rgb_obs=True`` (default), exposes ``observation_space`` as
      ``Box(0, 255, (H, W, 3), uint8)`` and returns the resized RGB frame as
      the Gymnasium observation in addition to ``info["decision"]``.
    - Fails fast if no observation modality (frame or text) is produced.
    """

    def __init__(
        self,
        env: gym.Env,
        *,
        instruction: str,
        actions: Union[Mapping[int, str], Sequence[str]],
        action_map: Optional[Mapping[int, Any]] = None,
        frame_fn: Optional[FrameFn] = None,
        text_fn: Optional[TextFn] = None,
        image_size: Optional[Tuple[int, int]] = (168, 168),
        rgb_obs: bool = True,
        require_frame: Optional[bool] = None,
    ) -> None:
        super().__init__(env)
        self.instruction = instruction
        raw_actions: Dict[int, str] = _normalize_actions(actions)
        self.frame_fn = frame_fn or _default_frame
        self.text_fn = text_fn
        self.image_size = image_size
        self.rgb_obs = rgb_obs
        self.require_frame = rgb_obs if require_frame is None else require_frame

        # Validate and normalize action_space -> Discrete(K)
        if action_map is None:
            if not isinstance(env.action_space, gym.spaces.Discrete):
                raise TypeError(
                    f"DecisionWrapper requires a Discrete action_space or an "
                    f"explicit action_map, got {type(env.action_space).__name__}"
                )
            for action_id in raw_actions:
                if not 0 <= action_id < env.action_space.n:
                    raise ValueError(
                        f"action id {action_id} outside Discrete({env.action_space.n})"
                    )
            self._env_action_map: Dict[int, Any] = {
                idx: orig_id for idx, orig_id in enumerate(raw_actions.keys())
            }
        else:
            missing = [k for k in raw_actions if k not in action_map]
            if missing:
                raise ValueError(f"action_map missing entries for actions: {missing}")
            self._env_action_map = {
                idx: action_map[orig_id]
                for idx, orig_id in enumerate(raw_actions.keys())
            }

        self.actions: Dict[int, str] = {
            idx: desc for idx, desc in enumerate(raw_actions.values())
        }
        self.action_space = gym.spaces.Discrete(len(self.actions))

        # Validate and optionally normalize observation_space -> Box(H, W, 3, uint8)
        if self.rgb_obs:
            if self.image_size is not None:
                width, height = self.image_size
                if width <= 0 or height <= 0:
                    raise ValueError("image_size dimensions must be positive")
                self.observation_space = gym.spaces.Box(
                    low=0,
                    high=255,
                    shape=(height, width, 3),
                    dtype=np.uint8,
                )
            elif (
                isinstance(env.observation_space, gym.spaces.Box)
                and len(env.observation_space.shape) == 3
                and env.observation_space.shape[2] == 3
                and env.observation_space.dtype == np.uint8
            ):
                self.observation_space = env.observation_space
            else:
                raise ValueError(
                    "rgb_obs=True requires image_size=(W, H) or an underlying "
                    "RGB uint8 Box(H, W, 3) observation_space"
                )

    def _build_decision_input(
        self,
        observation: Any,
        info: Mapping[str, Any],
    ) -> DecisionInput:
        frame = self.frame_fn(self.env, observation, info)
        if frame is not None:
            if frame.ndim != 3 or frame.shape[2] not in (3, 4):
                raise ValueError(f"expected RGB(A) frame, got shape {frame.shape}")
            frame = np.ascontiguousarray(frame[..., :3], dtype=np.uint8)
            if self.image_size is not None:
                frame = _resize_rgb(frame, self.image_size)
        elif self.require_frame:
            raise ValueError(
                "DecisionWrapper expected an RGB frame but got None; "
                "set render_mode='rgb_array', pass frame_fn, or set rgb_obs=False"
            )
        text = self.text_fn(observation, info) if self.text_fn is not None else None
        history = info.get("action_history")
        if history:
            history_line = "Recent actions: " + ", ".join(str(a) for a in history)
            text = f"{text}\n{history_line}" if text else history_line
        if frame is None and text is None:
            raise ValueError(
                "DecisionWrapper produced neither frame nor text observation; "
                "set render_mode='rgb_array', pass frame_fn, or pass text_fn"
            )
        return DecisionInput(
            instruction=self.instruction,
            actions=self.actions,
            frame=frame,
            text=text,
        )

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        observation, info = self.env.reset(seed=seed, options=options)
        enriched = dict(info)
        decision = self._build_decision_input(observation, enriched)
        enriched["decision"] = decision
        out_obs = decision.frame if self.rgb_obs else observation
        return out_obs, enriched

    def step(self, action: Any) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        action_idx = int(action)
        if action_idx not in self._env_action_map:
            raise ValueError(
                f"invalid action {action!r} for Discrete({self.action_space.n})"
            )
        env_action = self._env_action_map[action_idx]
        observation, reward, terminated, truncated, info = self.env.step(env_action)
        enriched = dict(info)
        decision = self._build_decision_input(observation, enriched)
        enriched["decision"] = decision
        out_obs = decision.frame if self.rgb_obs else observation
        return out_obs, float(reward), bool(terminated), bool(truncated), enriched


class ActionRepeat(gym.Wrapper):
    """Repeat each chosen action for `repeat` environment steps."""

    def __init__(self, env: gym.Env, repeat: int = 4) -> None:
        super().__init__(env)
        if repeat <= 0:
            raise ValueError("repeat must be positive")
        self.repeat = repeat

    def step(self, action: Any) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        total_reward = 0.0
        terminated = False
        truncated = False
        info: Dict[str, Any] = {}
        observation: Any = None
        for _ in range(self.repeat):
            observation, reward, terminated, truncated, info = self.env.step(action)
            total_reward += float(reward)
            if terminated or truncated:
                break
        return observation, total_reward, terminated, truncated, info


class ActionHistory(gym.Wrapper):
    """Track recent actions in `info['action_history']` (picked up by DecisionWrapper)."""

    def __init__(
        self,
        env: gym.Env,
        *,
        size: int = 6,
        format_action: Callable[[Any], str] = str,
    ) -> None:
        super().__init__(env)
        if size <= 0:
            raise ValueError("action history size must be positive")
        self.size = size
        self.format_action = format_action
        self._actions: List[str] = []

    def reset(self, **kwargs) -> Tuple[Any, Dict[str, Any]]:
        self._actions.clear()
        observation, info = self.env.reset(**kwargs)
        out = dict(info)
        out["action_history"] = tuple(self._actions)
        return observation, out

    def step(self, action: Any) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        self._actions.append(self.format_action(action))
        del self._actions[: -self.size]
        observation, reward, terminated, truncated, info = self.env.step(action)
        out = dict(info)
        out["action_history"] = tuple(self._actions)
        return observation, float(reward), bool(terminated), bool(truncated), out


@dataclass(frozen=True)
class RecordedTransition:
    """One environment-side transition captured by EpisodeRecorder."""

    observation: Any
    info: Mapping[str, Any]
    action: Any
    reward: float
    next_observation: Any
    next_info: Mapping[str, Any]
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class RecordedEpisode:
    """Completed environment episode with wrapper-computed statistics."""

    episode_id: str
    transitions: Tuple[RecordedTransition, ...]
    total_return: float
    length: int
    metrics: Mapping[str, Any] = field(default_factory=dict)


class EpisodeRecorder(gym.Wrapper):
    """Record full transitions and episode statistics on any Gymnasium env."""

    def __init__(
        self,
        env: gym.Env,
        *,
        metrics_fn: Optional[
            Callable[[Sequence[RecordedTransition]], Mapping[str, Any]]
        ] = None,
    ) -> None:
        super().__init__(env)
        self.metrics_fn = metrics_fn
        self._observation: Any = None
        self._info: Dict[str, Any] = {}
        self._transitions: List[RecordedTransition] = []
        self._completed: Optional[RecordedEpisode] = None

    def reset(self, **kwargs) -> Tuple[Any, Dict[str, Any]]:
        observation, info = self.env.reset(**kwargs)
        self._observation = observation
        self._info = dict(info)
        self._transitions = []
        self._completed = None
        return observation, info

    def step(self, action: Any) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        if self._observation is None:
            raise RuntimeError("reset() must be called before step()")
        next_obs, reward, terminated, truncated, info = self.env.step(action)
        next_info = dict(info)
        self._transitions.append(
            RecordedTransition(
                observation=self._observation,
                info=self._info,
                action=action,
                reward=float(reward),
                next_observation=next_obs,
                next_info=next_info,
                terminated=bool(terminated),
                truncated=bool(truncated),
            )
        )
        self._observation = next_obs
        self._info = next_info
        if terminated or truncated:
            total_return = sum(t.reward for t in self._transitions)
            extra = (
                dict(self.metrics_fn(tuple(self._transitions)))
                if self.metrics_fn is not None
                else {}
            )
            self._completed = RecordedEpisode(
                episode_id=str(uuid4()),
                transitions=tuple(self._transitions),
                total_return=total_return,
                length=len(self._transitions),
                metrics=extra,
            )
            next_info = dict(next_info)
            next_info["episode"] = {
                "return": total_return,
                "length": len(self._transitions),
                **extra,
            }
            self._info = next_info
        return next_obs, float(reward), bool(terminated), bool(truncated), next_info

    def pop_episode(self) -> RecordedEpisode:
        if self._completed is None:
            raise RuntimeError("the episode has not finished")
        ep = self._completed
        self._completed = None
        return ep


__all__ = [
    "ActionHistory",
    "ActionRepeat",
    "DecisionInput",
    "DecisionWrapper",
    "EpisodeRecorder",
    "RecordedEpisode",
    "RecordedTransition",
]
