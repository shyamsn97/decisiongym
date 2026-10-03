import copy

from decisionworld.teachers.vizdoom import rollout_teacher
from decisionworld.vizdoom import (
    ACTION_MACROS,
    SymbolicEncoder,
    TextEncoder,
    VizDoomAction,
    VizDoomEnvironment,
    VizDoomScenario,
)


class Backend:
    def __init__(self):
        self.value = 0
        self.closed = False

    def state(self):
        return {
            "variables": {
                "health": 100,
                "ammo": 8,
                "position": (self.value, 0, 0),
                "heading": 0,
            }
        }

    def reset(self, scenario, seed):
        self.value = seed
        return self.state(), {"scenario": scenario.config}

    def step(self, macro, ticks):
        self.value += ticks
        reward = 2 if macro == ACTION_MACROS[VizDoomAction.SHOOT] else 0
        return self.state(), reward, False, False, {"damage_dealt": reward}

    def clone_state(self):
        return copy.deepcopy(self.value)

    def restore_state(self, value):
        self.value = value

    def close(self):
        self.closed = True


def test_vizdoom_adapter_is_backend_independent():
    backend = Backend()
    env = VizDoomEnvironment(
        backend,
        VizDoomScenario("basic.cfg", seed=3),
        SymbolicEncoder(),
    )
    observation, info = env.reset()
    assert observation["position"][0] == 3
    assert info["scenario"] == "basic.cfg"
    env.step(VizDoomAction.FORWARD)
    env.close()
    assert backend.closed


def test_vizdoom_teacher_restores_snapshot_and_prefers_shooting():
    backend = Backend()
    backend.value = 9
    distribution = rollout_teacher(backend)
    assert max(distribution, key=distribution.get) == "shoot"
    assert backend.value == 9


def test_text_encoder_produces_compact_symbolic_state():
    text = TextEncoder().encode(Backend().state())
    assert "health=100" in text
