from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import gymnasium as gym
import numpy as np
import torch

from decisiongym.policy import DecisionPolicy
from decisiongym.wrapper import DecisionInput


@dataclass
class Step:
    """One recorded decision step inside a rollout episode."""

    input: DecisionInput
    action: int
    option_index: int
    reward: float
    terminated: bool
    truncated: bool
    old_log_prob: float
    probs: Tuple[float, ...]
    ref_logits: Optional[Tuple[float, ...]] = None


@dataclass
class Episode:
    """One complete episode collected by a DecisionPolicy."""

    steps: List[Step]
    env_name: str = "env"
    info: Dict[str, Any] = field(default_factory=dict)

    @property
    def total_return(self) -> float:
        return sum(step.reward for step in self.steps)

    @property
    def action_sequence(self) -> Tuple[int, ...]:
        return tuple(step.action for step in self.steps)


def _extract_decision_input(info: Dict[str, Any]) -> DecisionInput:
    decision = info.get("decision")
    if not isinstance(decision, DecisionInput):
        raise TypeError(
            "environment info is missing 'decision': DecisionInput. "
            "Wrap your env with DecisionWrapper."
        )
    return decision


def rollout_group(
    env_fn: Callable[[], gym.Env],
    policy: DecisionPolicy,
    *,
    group_size: int = 8,
    seed: int = 0,
    shared_env_seed: bool = True,
    temperature: float = 1.0,
    greedy: bool = False,
    compute_ref_logits: bool = True,
    env_name: str = "env",
) -> List[Episode]:
    """Run `group_size` environments in lockstep with batched policy inference."""

    if group_size < 1:
        raise ValueError("group_size must be positive")

    envs = [env_fn() for _ in range(group_size)]
    try:
        current_inputs: List[DecisionInput] = []
        last_infos: List[Dict[str, Any]] = []
        for idx, env in enumerate(envs):
            env_seed = seed if shared_env_seed else seed + idx
            _, info = env.reset(seed=env_seed)
            current_inputs.append(_extract_decision_input(info))
            last_infos.append(info)

        device = getattr(policy, "device", torch.device("cpu"))
        generators = [
            torch.Generator(device=device).manual_seed(seed * 1000 + idx + 1)
            for idx in range(group_size)
        ]

        active = [True] * group_size
        episodes_steps: List[List[Step]] = [[] for _ in range(group_size)]

        policy.eval()
        while any(active):
            active_indices = [i for i, is_alive in enumerate(active) if is_alive]
            batch_inputs = [current_inputs[i] for i in active_indices]
            batch_gens = [generators[i] for i in active_indices]

            out = policy.act(
                batch_inputs,
                temperature=temperature,
                greedy=greedy,
                generators=batch_gens,
            )
            ref_logits_batch = (
                policy.reference_logits(batch_inputs) if compute_ref_logits else None
            )

            for row, env_idx in enumerate(active_indices):
                action = out.actions[row]
                option_index = out.option_indices[row]
                _, reward, terminated, truncated, info = envs[env_idx].step(action)

                ref_tuple = (
                    tuple(float(v) for v in ref_logits_batch[row].cpu())
                    if ref_logits_batch is not None
                    else None
                )
                episodes_steps[env_idx].append(
                    Step(
                        input=batch_inputs[row],
                        action=action,
                        option_index=option_index,
                        reward=float(reward),
                        terminated=bool(terminated),
                        truncated=bool(truncated),
                        old_log_prob=float(out.log_probs[row].cpu()),
                        probs=tuple(float(v) for v in out.probs[row].cpu()),
                        ref_logits=ref_tuple,
                    )
                )
                last_infos[env_idx] = info
                if terminated or truncated:
                    active[env_idx] = False
                else:
                    current_inputs[env_idx] = _extract_decision_input(info)

        return [
            Episode(
                steps=episodes_steps[i],
                env_name=env_name,
                info={k: v for k, v in last_infos[i].items() if k != "decision"},
            )
            for i in range(group_size)
        ]
    finally:
        for env in envs:
            env.close()


def evaluate(
    env_fn: Callable[[], gym.Env],
    policy: DecisionPolicy,
    *,
    episodes: int = 4,
    seed: int = 10_000,
    env_name: str = "env",
) -> Dict[str, float]:
    """Run greedy evaluation episodes and summarize mean/max return."""

    results = rollout_group(
        env_fn,
        policy,
        group_size=episodes,
        seed=seed,
        shared_env_seed=False,
        greedy=True,
        compute_ref_logits=False,
        env_name=env_name,
    )
    returns = [ep.total_return for ep in results]
    lengths = [len(ep.steps) for ep in results]
    return {
        "mean_return": sum(returns) / len(returns),
        "min_return": min(returns),
        "max_return": max(returns),
        "mean_length": sum(lengths) / len(lengths),
    }


def _encode_png_b64(frame: Optional[np.ndarray]) -> Optional[str]:
    if frame is None:
        return None
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(frame, dtype=np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_png_b64(encoded: Optional[str]) -> Optional[np.ndarray]:
    if not encoded:
        return None
    from PIL import Image

    raw = base64.b64decode(encoded)
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)


def save_episodes(
    episodes: Sequence[Episode],
    path: Union[str, Path],
    *,
    include_frames: bool = True,
) -> Path:
    """Save collected episodes as JSONL (with optional base64 PNG frames)."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for ep in episodes:
            record = {
                "env_name": ep.env_name,
                "total_return": ep.total_return,
                "steps": [
                    {
                        "instruction": s.input.instruction,
                        "actions": {str(k): v for k, v in s.input.actions.items()},
                        "text": s.input.text,
                        "frame_b64": (
                            _encode_png_b64(s.input.frame) if include_frames else None
                        ),
                        "action": s.action,
                        "option_index": s.option_index,
                        "reward": s.reward,
                        "terminated": s.terminated,
                        "truncated": s.truncated,
                        "old_log_prob": s.old_log_prob,
                        "probs": list(s.probs),
                        "ref_logits": (
                            list(s.ref_logits) if s.ref_logits is not None else None
                        ),
                    }
                    for s in ep.steps
                ],
            }
            handle.write(json.dumps(record) + "\n")
    return target


def load_episodes(path: Union[str, Path]) -> List[Episode]:
    """Load episodes previously written with `save_episodes`."""

    episodes: List[Episode] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            steps = [
                Step(
                    input=DecisionInput(
                        instruction=s["instruction"],
                        actions={int(k): str(v) for k, v in s["actions"].items()},
                        text=s.get("text"),
                        frame=_decode_png_b64(s.get("frame_b64")),
                    ),
                    action=int(s["action"]),
                    option_index=int(s["option_index"]),
                    reward=float(s["reward"]),
                    terminated=bool(s["terminated"]),
                    truncated=bool(s["truncated"]),
                    old_log_prob=float(s["old_log_prob"]),
                    probs=tuple(float(p) for p in s["probs"]),
                    ref_logits=(
                        tuple(float(v) for v in s["ref_logits"])
                        if s.get("ref_logits") is not None
                        else None
                    ),
                )
                for s in raw["steps"]
            ]
            episodes.append(Episode(steps=steps, env_name=raw.get("env_name", "env")))
    return episodes


__all__ = [
    "Episode",
    "Step",
    "evaluate",
    "load_episodes",
    "rollout_group",
    "save_episodes",
]
