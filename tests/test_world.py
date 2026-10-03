import gymnasium as gym

from decisionworld.world import (
    ArtifactEnv,
    Exportable,
    Snapshotable,
    StatefulEnv,
)


class CounterEnv(StatefulEnv[dict, int, int]):
    def __init__(self, state):
        super().__init__(
            state,
            gym.spaces.Discrete(10),
            gym.spaces.Discrete(2),
        )

    def _reset(self, options):
        self.state["value"] = 0
        return 0, {}

    def _step(self, action):
        self.state["value"] += int(action)
        return self.state["value"], 0.0, False, False, {}


class OutputEnv(CounterEnv):
    def export(self):
        return dict(self.state)

    def snapshot(self):
        return dict(self.state)


class OutputArtifactEnv(ArtifactEnv[int, int, dict]):
    def __init__(self):
        super().__init__(
            gym.spaces.Discrete(2),
            gym.spaces.Discrete(2),
        )

    def _reset(self, options):
        return 0, {}

    def _step(self, action):
        artifact = {"choice": int(action)}
        return 1, 0.0, True, False, self._publish_artifact(artifact, {})


def test_stateful_env_uses_injected_state():
    state = {"value": 4}
    env = CounterEnv(state)

    assert env.state is state
    env.reset()
    env.step(1)
    assert state["value"] == 1


def test_capabilities_are_structural_not_base_classes():
    env = OutputEnv({"value": 0})

    assert isinstance(env, Exportable)
    assert isinstance(env, Snapshotable)


def test_artifact_env_publishes_terminal_artifact():
    env = OutputArtifactEnv()
    env.reset(seed=3)

    _, _, terminated, _, info = env.step(1)

    assert terminated
    assert env.export() == {"choice": 1}
    assert info["decisionworld"]["artifact"] == {"choice": 1}
