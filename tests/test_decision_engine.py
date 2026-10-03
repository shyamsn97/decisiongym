import asyncio

import pytest

from decisionworld.decision import (
    DecisionAnswer,
    DecisionEngine,
    DecisionEngineNotFoundError,
    DecisionEngineRegistry,
    DecisionMethod,
    DecisionValidationError,
    QuestionType,
    SystemOneRequest,
    SystemOneResult,
)


class FakeEngine(DecisionEngine):
    def __init__(self, method, models=None):
        self.method = method
        self.name = method.value
        self.models = models

    def supports(self, model):
        return self.models is None or model in self.models

    async def decide(self, request):
        return SystemOneResult(
            model=request.model,
            engine=self.name,
            answers={
                name: DecisionAnswer(
                    type=QuestionType.CHOICE,
                    value=next(iter(question.criteria)),
                    confidence=1.0,
                    probabilities={next(iter(question.criteria)): 1.0},
                )
                for name, question in request.questions.items()
            },
        )


def make_request(method="auto", model="test-model"):
    return SystemOneRequest.from_dict(
        {
            "model": model,
            "state": {"tick": 1},
            "decision_method": method,
            "questions": {
                "action": {
                    "type": "choice",
                    "instructions": "Choose.",
                    "criteria": {"left": "Go left", "right": "Go right"},
                }
            },
        }
    )


def test_request_parses_typed_questions():
    request = make_request("sglang")

    assert request.decision_method is DecisionMethod.SGLANG
    assert request.questions["action"].type is QuestionType.CHOICE
    assert list(request.questions["action"].criteria) == ["left", "right"]


@pytest.mark.parametrize(
    "payload, message",
    [
        ({"model": "", "state": {}, "questions": {}}, "model"),
        ({"model": "m", "state": {}, "questions": {}}, "questions"),
        (
            {
                "model": "m",
                "state": {},
                "questions": {
                    "q": {
                        "type": "choice",
                        "instructions": "Choose.",
                        "criteria": {},
                    }
                },
            },
            "criteria",
        ),
        (
            {
                "model": "m",
                "state": {},
                "questions": {
                    "q": {
                        "type": "mystery",
                        "instructions": "Choose.",
                    }
                },
            },
            "unsupported",
        ),
    ],
)
def test_request_rejects_invalid_payloads(payload, message):
    with pytest.raises(DecisionValidationError, match=message):
        SystemOneRequest.from_dict(payload)


def test_auto_prefers_compatible_decision_head():
    registry = DecisionEngineRegistry()
    registry.register(FakeEngine(DecisionMethod.SGLANG))
    registry.register(FakeEngine(DecisionMethod.DECISION_HEAD, models={"head-model"}))

    assert (
        registry.resolve(DecisionMethod.AUTO, "head-model").method
        is DecisionMethod.DECISION_HEAD
    )
    assert (
        registry.resolve(DecisionMethod.AUTO, "base-model").method
        is DecisionMethod.SGLANG
    )


def test_explicit_method_requires_compatible_engine():
    registry = DecisionEngineRegistry()
    registry.register(FakeEngine(DecisionMethod.DECISION_HEAD, models={"head-model"}))

    with pytest.raises(DecisionEngineNotFoundError, match="does not support"):
        registry.resolve(DecisionMethod.DECISION_HEAD, "base-model")


def test_registry_returns_common_result_shape():
    registry = DecisionEngineRegistry()
    registry.register(FakeEngine(DecisionMethod.SGLANG))

    result = asyncio.run(registry.decide(make_request()))

    assert result.to_dict() == {
        "model": "test-model",
        "answers": {
            "action": {
                "type": "choice",
                "choice": "left",
                "confidence": 1.0,
                "probabilities": {"left": 1.0},
            }
        },
        "usage": {"input_tokens": 0, "output_tokens": 0},
        "metadata": {"engine": "sglang"},
    }
