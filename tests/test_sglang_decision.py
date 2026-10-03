import asyncio
import json

import decisionworld.decision.sglang as module
import pytest

from decisionworld.decision import ModalSGLangDeployment, SystemOneRequest
from decisionworld.decision.sglang import (
    SGLangDeployment,
    SGLangHeadEngine,
    SGLangNativeEngine,
    compile_head_score_request,
)


class FakeResponse:
    status = 200

    def __init__(self, value):
        self.value = value

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self):
        return json.dumps(self.value).encode()


def request():
    return SystemOneRequest.from_dict(
        {
            "model": "test-model",
            "state": {"player": {"x": 2}},
            "questions": {
                "action": {
                    "type": "choice",
                    "instructions": "Choose.",
                    "criteria": {"left": "Go left", "right": "Go right"},
                }
            },
        }
    )


def test_deployment_builds_portable_sglang_command():
    deployment = SGLangDeployment(
        "Qwen/Qwen3.5-0.8B",
        served_model_name="game-policy",
        port=31000,
        extra_args=("--dtype", "bfloat16"),
    )

    command = deployment.command()

    assert command[:3] == (
        deployment.python_executable,
        "-m",
        "sglang.launch_server",
    )
    assert command[-2:] == ("--dtype", "bfloat16")
    assert deployment.base_url == "http://127.0.0.1:31000"


def test_deployment_can_own_server_process_lifecycle(monkeypatch):
    class Process:
        returncode = None

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            self.returncode = 0

    process = Process()
    monkeypatch.setattr(module.subprocess, "Popen", lambda command: process)
    monkeypatch.setattr(module, "_request_json", lambda *args, **kwargs: {})
    deployment = SGLangDeployment("test-model")

    assert deployment.start(timeout=0.1) is deployment
    deployment.stop()

    assert process.terminated is True
    assert process.returncode == 0


def test_modal_deployment_builds_container_server_specification():
    deployment = ModalSGLangDeployment(
        "Qwen/Qwen3.5-0.8B",
        served_model_name="game-policy",
        port=9000,
        extra_args=("--dtype", "bfloat16"),
    )

    server = deployment.server()

    assert server.model == "Qwen/Qwen3.5-0.8B"
    assert server.served_model_name == "game-policy"
    assert server.host == "0.0.0.0"
    assert server.port == 9000
    assert server.extra_args == ("--dtype", "bfloat16")


def test_modal_deployment_builds_deployable_app():
    modal = pytest.importorskip("modal")
    deployment = ModalSGLangDeployment("test-model", app_name="test-app")

    app = deployment.app()

    assert isinstance(app, modal.App)
    assert app.name == "test-app"


def test_modal_deployment_can_deploy_from_python(monkeypatch):
    captured = {}

    class App:
        def deploy(self, **kwargs):
            captured.update(kwargs)
            return self

    app = App()
    monkeypatch.setattr(
        ModalSGLangDeployment,
        "app",
        lambda self: app,
    )
    deployment = ModalSGLangDeployment("test-model")

    result = deployment.deploy(
        environment_name="staging",
        tag="pilot",
        strategy="recreate",
        show_progress=False,
    )

    assert result is app
    assert captured == {
        "environment_name": "staging",
        "tag": "pilot",
        "strategy": "recreate",
    }


def test_native_engine_calls_sglang_systemone_without_jev_extensions(monkeypatch):
    captured = {}

    def fake_urlopen(http_request, timeout):
        captured["url"] = http_request.full_url
        captured["payload"] = json.loads(http_request.data)
        return FakeResponse(
            {
                "model": "test-model",
                "answers": {
                    "action": {
                        "type": "choice",
                        "choice": "right",
                        "confidence": 0.6,
                        "probabilities": {"left": 0.4, "right": 0.6},
                        "x_label_mass": 0.7,
                    }
                },
                "usage": {"input_tokens": 20, "output_tokens": 0},
            }
        )

    monkeypatch.setattr(module, "urlopen", fake_urlopen)
    result = asyncio.run(SGLangNativeEngine("http://sglang.test").decide(request()))

    assert captured["url"] == "http://sglang.test/v1/systemone"
    assert "decision_method" not in captured["payload"]
    assert result.answers["action"].value == "right"
    assert result.metadata["label_mass"] == {"action": 0.7}


def test_native_engine_routes_image_messages_through_constrained_chat(monkeypatch):
    captured = {}

    def fake_urlopen(http_request, timeout):
        captured["url"] = http_request.full_url
        captured["payload"] = json.loads(http_request.data)
        return FakeResponse(
            {
                "model": "qwen-vl",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "B"},
                        "logprobs": {
                            "content": [
                                {
                                    "token": "B",
                                    "logprob": -0.1,
                                    "top_logprobs": [
                                        {"token": "A", "logprob": -2.0},
                                        {"token": "B", "logprob": -0.1},
                                    ],
                                }
                            ]
                        },
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 1},
            }
        )

    monkeypatch.setattr(module, "urlopen", fake_urlopen)
    vision_request = SystemOneRequest.from_dict(
        {
            "model": "qwen-vl",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,AAAA"},
                        }
                    ],
                }
            ],
            "questions": {
                "action": {
                    "type": "choice",
                    "instructions": "Choose.",
                    "criteria": {"left": "Go left", "jump": "Jump"},
                }
            },
        }
    )

    result = asyncio.run(
        SGLangNativeEngine("http://sglang.test").decide(vision_request)
    )

    assert captured["url"] == "http://sglang.test/v1/chat/completions"
    assert captured["payload"]["regex"] == "[AB]"
    assert captured["payload"]["messages"][0]["content"][0]["type"] == "image_url"
    assert result.answers["action"].value == "jump"
    assert result.metadata["decision_format"] == "vlm_choice_v1"


def test_head_engine_uses_sequence_classification_scores(monkeypatch):
    captured = {}

    def fake_urlopen(http_request, timeout):
        captured["url"] = http_request.full_url
        captured["payload"] = json.loads(http_request.data)
        return FakeResponse(
            {
                "model": "head-model",
                "scores": [[-2.0, 2.0, 100.0]],
                "prompt_tokens": 12,
            }
        )

    monkeypatch.setattr(module, "urlopen", fake_urlopen)
    result = asyncio.run(
        SGLangHeadEngine("http://head.test", max_options=3).decide(request())
    )

    assert captured["url"] == "http://head.test/v1/score"
    assert captured["payload"]["apply_softmax"] is False
    assert result.answers["action"].value == "right"
    assert set(result.answers["action"].probabilities) == {"left", "right"}


def test_head_prompt_is_shared_by_training_and_inference():
    query, items, option_ids = compile_head_score_request(request())
    assert query == 'State:\n{"player":{"x":2}}\n\n'
    assert items == ("Question: Choose.\n0: left - Go left\n1: right - Go right",)
    assert option_ids == (("left", "right"),)
