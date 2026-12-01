from __future__ import annotations

from typing import Dict, Sequence

import gymnasium as gym
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from decisiongym import (  # noqa: E402
    ActionHistory,
    ActionRepeat,
    DecisionInput,
    DecisionPolicy,
    DecisionWrapper,
    EpisodeRecorder,
    RemoteDecisionPolicy,
    evaluate,
    load_episodes,
    rollout_group,
    save_episodes,
)
from decisiongym.train import (  # noqa: E402
    GRPOTrainer,
    RLConfig,
    RLOOTrainer,
    SFTExample,
    SFTTrainer,
    evaluate_probabilities,
    fit_temperature,
    grpo_advantages,
    rloo_advantages,
    softmax,
)
from envs import (  # noqa: E402
    DEFAULT_SOKOBAN_LEVEL,
    SnakeEnv,
    generate_maze,
    make_env,
    maze_teacher_probs,
    snake_teacher_probs,
    sokoban_teacher_probs,
)


class TinyLinearPolicy(DecisionPolicy):
    """Lightweight trainable DecisionPolicy for fast unit tests."""

    def __init__(self, max_actions: int = 8) -> None:
        self.device = torch.device("cpu")
        self.head = torch.nn.Linear(3, max_actions)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.zero_()
        self._ref = torch.nn.Linear(3, max_actions)
        self._ref.load_state_dict(self.head.state_dict())

    def _features(self, inputs: Sequence[DecisionInput]) -> torch.Tensor:
        rows = []
        for item in inputs:
            if item.frame is not None:
                mean_rgb = item.frame.astype(np.float32).mean(axis=(0, 1)) / 255.0
                rows.append(mean_rgb)
            else:
                rows.append(np.array([0.5, 0.5, 0.5], dtype=np.float32))
        return torch.tensor(np.stack(rows), dtype=torch.float32, device=self.device)

    def logits(self, inputs: Sequence[DecisionInput]) -> torch.Tensor:
        k = len(inputs[0].actions)
        return self.head(self._features(inputs))[:, :k]

    def reference_logits(self, inputs: Sequence[DecisionInput]) -> torch.Tensor:
        k = len(inputs[0].actions)
        with torch.no_grad():
            return self._ref(self._features(inputs))[:, :k].detach()

    def parameters(self):
        return self.head.parameters()


class DummyEnv(gym.Env):
    """Minimal discrete env with configurable action count for testing."""

    def __init__(self, num_actions: int = 3, max_steps: int = 4) -> None:
        self.action_space = gym.spaces.Discrete(num_actions)
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(16, 16, 3), dtype=np.uint8
        )
        self.num_actions = num_actions
        self.max_steps = max_steps
        self._step = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step = 0
        frame = np.full((16, 16, 3), 80, dtype=np.uint8)
        return frame, {}

    def step(self, action):
        self._step += 1
        reward = 1.0 if int(action) == 0 else -0.2
        terminated = self._step >= self.max_steps
        frame = np.full((16, 16, 3), 80 + self._step * 20, dtype=np.uint8)
        return frame, reward, terminated, False, {}


def make_dummy_env(num_actions: int = 3, max_steps: int = 4) -> DecisionWrapper:
    actions: Dict[int, str] = {i: f"action {i}" for i in range(num_actions)}
    return DecisionWrapper(
        DummyEnv(num_actions=num_actions, max_steps=max_steps),
        instruction="Pick action 0 for reward.",
        actions=actions,
        image_size=(32, 32),
    )


def test_decision_wrapper_attaches_resized_frame_and_prompt():
    env = make_dummy_env(num_actions=3)
    assert isinstance(env.observation_space, gym.spaces.Box)
    assert env.observation_space.shape == (32, 32, 3)
    assert env.observation_space.dtype == np.uint8
    assert isinstance(env.action_space, gym.spaces.Discrete)
    assert env.action_space.n == 3

    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    decision = info["decision"]
    assert isinstance(decision, DecisionInput)
    assert decision.frame is not None
    assert decision.frame.shape == (32, 32, 3)
    assert decision.action_ids == (0, 1, 2)

    next_obs, reward, _, _, step_info = env.step(0)
    assert env.observation_space.contains(next_obs)
    assert reward == pytest.approx(1.0)
    assert step_info["decision"].frame.shape == (32, 32, 3)
    env.close()


def test_decision_wrapper_enforces_action_and_obs_spaces():
    class ContinuousEnv(gym.Env):
        def __init__(self) -> None:
            self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(1,))
            self.observation_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,))
            self.last_action = None

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros(2, dtype=np.float32), {}

        def step(self, action):
            self.last_action = action
            return np.zeros(2, dtype=np.float32), 0.0, True, False, {}

    # Non-Discrete env without action_map fails fast
    with pytest.raises(TypeError, match="Discrete"):
        DecisionWrapper(
            ContinuousEnv(),
            instruction="test",
            actions={0: "left", 1: "right"},
            rgb_obs=False,
            text_fn=lambda o, _: str(o),
        )

    # Continuous env with action_map + text_fn works cleanly
    raw = ContinuousEnv()
    wrapped = DecisionWrapper(
        raw,
        instruction="test",
        actions={0: "left", 1: "right"},
        action_map={0: np.array([-1.0]), 1: np.array([1.0])},
        rgb_obs=False,
        text_fn=lambda o, _: f"state={o.tolist()}",
    )
    assert isinstance(wrapped.action_space, gym.spaces.Discrete)
    assert wrapped.action_space.n == 2
    obs, info = wrapped.reset(seed=0)
    assert obs.shape == (2,)
    assert info["decision"].frame is None
    assert "state=" in (info["decision"].text or "")
    wrapped.step(1)
    assert float(raw.last_action[0]) == pytest.approx(1.0)

    # Missing frame and text fails fast
    no_obs = DecisionWrapper(
        ContinuousEnv(),
        instruction="test",
        actions={0: "left", 1: "right"},
        action_map={0: np.array([-1.0]), 1: np.array([1.0])},
        rgb_obs=False,
    )
    with pytest.raises(ValueError, match="neither frame nor text"):
        no_obs.reset(seed=0)

    # Non-contiguous Discrete subset remaps cleanly to Discrete(2)
    subset = DecisionWrapper(
        DummyEnv(num_actions=4, max_steps=2),
        instruction="subset",
        actions={0: "zero", 2: "two"},
        image_size=(16, 16),
    )
    assert subset.action_space.n == 2
    subset.reset(seed=0)
    _, reward, _, _, _ = subset.step(1)  # maps to underlying action 2
    assert reward == pytest.approx(-0.2)
    with pytest.raises(ValueError, match="invalid action"):
        subset.step(2)


def test_action_repeat_history_and_episode_recorder():
    names = {0: "good", 1: "bad"}
    env = EpisodeRecorder(
        DecisionWrapper(
            ActionHistory(
                ActionRepeat(DummyEnv(num_actions=2, max_steps=6), repeat=2),
                size=2,
                format_action=lambda a: names[int(a)],
            ),
            instruction="Test wrappers",
            actions=names,
            image_size=(16, 16),
        ),
        metrics_fn=lambda tr: {"good_steps": sum(1 for t in tr if t.action == 0)},
    )
    _, info = env.reset(seed=0)
    assert info["action_history"] == ()
    assert info["decision"].text is None

    _, reward, terminated, _, info = env.step(0)
    assert reward == pytest.approx(2.0)
    assert not terminated
    assert info["action_history"] == ("good",)
    assert "good" in (info["decision"].text or "")

    env.step(1)
    _, _, terminated, _, final_info = env.step(0)
    assert terminated
    assert final_info["episode"]["good_steps"] == 2
    ep = env.pop_episode()
    assert ep.length == 3
    assert ep.total_return == pytest.approx(3.6)
    assert ep.metrics["good_steps"] == 2
    assert ep.transitions[0].info["decision"].frame.shape == (16, 16, 3)
    env.close()


def test_save_and_load_episodes_jsonl(tmp_path):
    policy = TinyLinearPolicy()
    episodes = rollout_group(
        lambda: make_dummy_env(num_actions=3, max_steps=3),
        policy,
        group_size=2,
        seed=9,
        env_name="dummy",
    )

    path_no_frames = tmp_path / "episodes.jsonl"
    save_episodes(episodes, path_no_frames, include_frames=False)
    loaded = load_episodes(path_no_frames)
    assert len(loaded) == 2
    assert loaded[0].env_name == "dummy"
    assert loaded[0].total_return == pytest.approx(episodes[0].total_return)
    assert loaded[0].steps[0].input.frame is None

    pytest.importorskip("PIL.Image")
    path_with_frames = tmp_path / "episodes_frames.jsonl"
    save_episodes(episodes, path_with_frames, include_frames=True)
    loaded_frames = load_episodes(path_with_frames)
    assert loaded_frames[0].steps[0].input.frame is not None
    assert loaded_frames[0].steps[0].input.frame.shape == (32, 32, 3)


def test_calibration_metrics_and_temperature_scaling():
    logits = [[2.0, 0.0], [0.0, 2.0], [2.0, 0.0], [0.0, 2.0]]
    targets = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]
    probs = [softmax(row) for row in logits]
    metrics = evaluate_probabilities(probs, targets)
    assert metrics.accuracy == pytest.approx(1.0)
    assert metrics.nll < 0.2
    assert metrics.brier < 0.05
    assert 0.0 <= metrics.ece <= 1.0

    temp = fit_temperature(logits, targets)
    assert temp > 0.0


def test_self_contained_game_teachers():
    snake_env = SnakeEnv()
    snake_env.reset(seed=0)
    s_probs = snake_teacher_probs(
        snake_env.level, tuple(snake_env.snake), snake_env.food
    )
    assert len(s_probs) == 4
    assert sum(s_probs) == pytest.approx(1.0)

    maze_level = generate_maze(7, 7, seed=1)
    m_probs = maze_teacher_probs(maze_level, maze_level.start)
    assert len(m_probs) == 4
    assert sum(m_probs) == pytest.approx(1.0)

    k_probs = sokoban_teacher_probs(
        DEFAULT_SOKOBAN_LEVEL,
        DEFAULT_SOKOBAN_LEVEL.player,
        DEFAULT_SOKOBAN_LEVEL.boxes,
    )
    assert len(k_probs) == 4
    assert sum(k_probs) == pytest.approx(1.0)


@pytest.mark.parametrize("env_name", ["snake", "maze", "sokoban"])
def test_registered_multimodal_envs_rollout_and_eval(env_name):
    policy = TinyLinearPolicy()
    factory = lambda: make_env(env_name, max_steps=6, image_size=(48, 48))

    episodes = rollout_group(factory, policy, group_size=3, seed=7, env_name=env_name)
    assert len(episodes) == 3
    for ep in episodes:
        assert ep.steps
        assert ep.steps[0].input.frame is not None
        assert ep.steps[0].input.frame.shape == (48, 48, 3)
        assert ep.steps[0].ref_logits is not None

    stats = evaluate(factory, policy, episodes=2, seed=11, env_name=env_name)
    assert "mean_return" in stats
    assert stats["mean_length"] >= 1.0


def test_rloo_and_grpo_trainers_handle_multi_game_heterogeneous_actions():
    envs = {
        "game_a": lambda: make_dummy_env(num_actions=2, max_steps=4),
        "game_b": lambda: make_dummy_env(num_actions=5, max_steps=4),
    }

    for trainer_cls in (RLOOTrainer, GRPOTrainer):
        policy = TinyLinearPolicy(max_actions=6)
        trainer = trainer_cls(
            policy,
            RLConfig(
                lr=1e-2,
                update_epochs=2,
                micro_batch_size=4,
                kl_coef=0.05,
                entropy_coef=0.01,
            ),
        )
        history = trainer.fit(envs, iterations=3, group_size=4, seed=123)
        assert len(history) == 3
        assert set(history[-1]["games"].keys()) == {"game_a", "game_b"}
        assert history[-1]["mean_kl"] >= 0.0
        assert history[-1]["mean_entropy"] >= 0.0


def test_rloo_and_grpo_advantages_are_zero_sum_per_step():
    policy = TinyLinearPolicy()
    episodes = rollout_group(
        lambda: make_dummy_env(num_actions=3, max_steps=3),
        policy,
        group_size=4,
        seed=5,
    )
    rloo = rloo_advantages(episodes, normalize=False)
    grpo = grpo_advantages(episodes)
    assert len(rloo) == 4
    assert len(grpo) == 4
    assert sum(ep[0] for ep in rloo) == pytest.approx(0.0, abs=1e-6)
    assert sum(ep[0] for ep in grpo) == pytest.approx(0.0, abs=1e-6)


def test_sft_trainer_learns_hard_and_soft_targets():
    policy = TinyLinearPolicy(max_actions=3)
    inp = DecisionInput(
        instruction="Pick option 0",
        actions={0: "a", 1: "b", 2: "c"},
        frame=np.full((16, 16, 3), 120, dtype=np.uint8),
    )

    trainer = SFTTrainer(policy, lr=0.2, loss_type="ce", batch_size=2)
    hist = trainer.fit([SFTExample(inp, 0), SFTExample(inp, 0)], epochs=10)
    assert hist[-1]["loss"] < hist[0]["loss"]
    assert hist[-1]["accuracy"] == 1.0

    brier_trainer = SFTTrainer(policy, lr=0.1, loss_type="brier", batch_size=2)
    brier_hist = brier_trainer.fit(
        [SFTExample(inp, [0.8, 0.1, 0.1]), SFTExample(inp, [0.8, 0.1, 0.1])],
        epochs=5,
    )
    assert brier_hist[-1]["loss"] <= brier_hist[0]["loss"] + 1e-6


def test_remote_decision_policy_builds_systemone_payload():
    pytest.importorskip("PIL.Image")
    inp = DecisionInput(
        instruction="Pick one",
        actions={0: "up", 1: "down", 2: "left"},
        frame=np.full((16, 16, 3), 200, dtype=np.uint8),
        text="Recent actions: up",
    )

    sglang_policy = RemoteDecisionPolicy("http://127.0.0.1:30000", model="d1-2B")
    payload, headers = sglang_policy._build_payload(inp)
    assert sglang_policy._endpoint() == "http://127.0.0.1:30000/v1/systemone"
    assert payload["model"] == "d1-2B"
    assert payload["images"][0].startswith("data:image/png;base64,")
    assert payload["questions"]["action"]["type"] == "choice"
    assert payload["questions"]["action"]["criteria"] == {
        "0": "up",
        "1": "down",
        "2": "left",
    }
    assert "TypeSafe-Danger-Zone-Images" not in headers

    jev_policy = RemoteDecisionPolicy(
        "https://api.typesafe.ai", model="jev-latest", api_key="secret"
    )
    j_payload, j_headers = jev_policy._build_payload(inp)
    assert j_headers["TypeSafe-Danger-Zone-Images"] == "true"
    assert j_headers["Authorization"] == "Bearer secret"
    assert "assets" in j_payload and "frame" in j_payload["assets"]
    assert j_payload["state"]["frame"] == "frame"


def test_mario_env_reset_and_step():
    pytest.importorskip("jpype")
    env = make_env("mario", timer=4, action_repeat=4, image_size=(128, 120))
    assert env.observation_space.shape == (120, 128, 3)
    assert env.action_space.n == 6
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert info["decision"].frame.shape == (120, 128, 3)

    next_obs, reward, terminated, truncated, step_info = env.step(2)  # RIGHT
    assert env.observation_space.contains(next_obs)
    assert isinstance(reward, float)
    assert "completion" in step_info
    env.close()
