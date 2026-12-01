from __future__ import annotations

from typing import Dict, Optional, Tuple

import gymnasium as gym

from decisiongym import ActionRepeat, DecisionWrapper


def make_gym_env(
    env_id: str,
    *,
    instruction: str,
    actions: Optional[Dict[int, str]] = None,
    action_repeat: int = 1,
    image_size: Optional[Tuple[int, int]] = (168, 168),
    **make_kwargs,
) -> DecisionWrapper:
    """Wrap any standard Gymnasium / Atari env in DecisionWrapper."""

    env: gym.Env = gym.make(env_id, render_mode="rgb_array", **make_kwargs)
    if action_repeat > 1:
        env = ActionRepeat(env, repeat=action_repeat)

    if actions is None:
        if not isinstance(env.action_space, gym.spaces.Discrete):
            raise TypeError(f"{env_id} does not have a Discrete action space")
        meanings = getattr(env.unwrapped, "get_action_meanings", None)
        if callable(meanings):
            actions = {i: str(m) for i, m in enumerate(meanings())}
        else:
            actions = {i: f"Action {i}" for i in range(env.action_space.n)}

    return DecisionWrapper(
        env,
        instruction=instruction,
        actions=actions,
        image_size=image_size,
    )


def make_cartpole_env(
    *,
    image_size: Optional[Tuple[int, int]] = (168, 168),
) -> DecisionWrapper:
    return make_gym_env(
        "CartPole-v1",
        instruction="Keep the pole balanced upright by pushing the cart left or right.",
        actions={0: "Push cart left", 1: "Push cart right"},
        image_size=image_size,
    )


__all__ = ["make_cartpole_env", "make_gym_env"]
