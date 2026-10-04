import asyncio
import json

from decisionworld.structured import (
    ChoiceField,
    OpenJevActionClient,
    SGLangActionClient,
    StructuredAction,
)
from decisionworld.vision import MultimodalInput


class StubOpenJevActionClient(OpenJevActionClient):
    def __init__(self):
        super().__init__("test-key")
        self.payload = None

    def _post(self, payload):
        self.payload = payload
        return {
            "model": "openjev",
            "request_id": "request-1",
            "answers": {
                "action": {
                    "type": "choice",
                    "choice": "jump",
                    "confidence": 0.9,
                    "probabilities": {"jump": 0.9, "noop": 0.1},
                }
            },
        }


def test_openjev_client_maps_choice_request_and_response():
    client = StubOpenJevActionClient()

    result = asyncio.run(
        client.choose(
            state={"viewport": ["---"]},
            fields={
                "action": ChoiceField(
                    instructions="Choose an action.",
                    criteria={"noop": "Wait", "jump": "Jump"},
                )
            },
        )
    )

    assert result == StructuredAction(
        choice={"action": "jump"},
        info={
            "provider": "openjev",
            "model": "openjev",
            "request_id": "request-1",
            "fields": {
                "action": {
                    "confidence": 0.9,
                    "probabilities": {"jump": 0.9, "noop": 0.1},
                }
            },
        },
    )
    assert client.payload == {
        "model": "openjev",
        "state": {"viewport": ["---"]},
        "questions": {
            "action": {
                "type": "choice",
                "instructions": "Choose an action.",
                "criteria": {"noop": "Wait", "jump": "Jump"},
            }
        },
    }


def test_sglang_client_targets_native_server_by_default():
    client = SGLangActionClient(model="game-model")
    assert client.provider == "sglang"
    assert client.base_url == "http://127.0.0.1:30000"


def test_sglang_client_accepts_image_input(monkeypatch):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return json.dumps(
                {
                    "object": "decisions",
                    "model": "qwen-vl",
                    "prompt_format_version": 1,
                    "answers": {
                        "action": {
                            "type": "choice",
                            "choice": "left",
                            "probabilities": {"left": 0.95, "right": 0.05},
                            "label_mass": 0.99,
                        }
                    },
                    "usage": {"prompt_tokens": 100, "completion_tokens": 0},
                }
            ).encode("utf-8")

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data)
        return FakeResponse()

    monkeypatch.setattr("decisionworld.decision.sglang.urlopen", fake_urlopen)
    image = MultimodalInput.from_image_bytes(
        b"\x89PNG\r\n",
        text="Current frame.",
    )
    client = SGLangActionClient(base_url="http://sglang.test", model="qwen-vl")

    action = asyncio.run(
        client.choose(
            state=image,
            fields={
                "action": ChoiceField(
                    instructions="Choose the next move.",
                    criteria={"left": "Move left", "right": "Move right"},
                )
            },
        )
    )

    assert captured["url"] == "http://sglang.test/v1/decisions"
    assert captured["payload"]["input"] == "Current frame."
    image_url = captured["payload"]["images"][0]["url"]
    assert image_url.startswith("data:image/png;base64,")
    assert action.choice == {"action": "left"}
