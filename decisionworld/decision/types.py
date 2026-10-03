from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Mapping, Optional, Sequence


class DecisionError(Exception):
    """Base error raised by decision engines and the System One gateway."""


class DecisionValidationError(DecisionError, ValueError):
    """Raised when a System One request is invalid."""


class QuestionType(str, Enum):
    CHOICE = "choice"
    SCORE = "score"
    NOUL = "noul"


class DecisionMethod(str, Enum):
    AUTO = "auto"
    SGLANG = "sglang"
    DECISION_HEAD = "decision_head"


@dataclass(frozen=True)
class DecisionQuestion:
    type: QuestionType
    instructions: Any
    criteria: Any = None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DecisionQuestion":
        allowed_fields = {"type", "instructions", "criteria"}
        unknown_fields = set(value) - allowed_fields
        if unknown_fields:
            raise DecisionValidationError(
                f"unknown question fields: {sorted(unknown_fields)!r}"
            )
        try:
            question_type = QuestionType(str(value["type"]))
        except KeyError as error:
            raise DecisionValidationError("question is missing 'type'") from error
        except ValueError as error:
            raise DecisionValidationError(
                f"unsupported question type {value.get('type')!r}"
            ) from error

        if "instructions" not in value:
            raise DecisionValidationError("question is missing 'instructions'")
        instructions = _json_entry(value["instructions"], "instructions")

        raw_criteria = value.get("criteria")
        if question_type is QuestionType.CHOICE:
            if not isinstance(raw_criteria, Mapping):
                raise DecisionValidationError("choice 'criteria' must be an object")
            if not 2 <= len(raw_criteria) <= 255:
                raise DecisionValidationError(
                    "choice questions require 2 to 255 criteria"
                )
            criteria = {
                str(key): _json_entry(item, "choice description")
                for key, item in raw_criteria.items()
            }
        elif question_type is QuestionType.SCORE:
            if (
                not isinstance(raw_criteria, Sequence)
                or isinstance(raw_criteria, (str, bytes))
                or not 2 <= len(raw_criteria) <= 50
            ):
                raise DecisionValidationError(
                    "score questions require a 2 to 50 item criteria array"
                )
            criteria = [_json_entry(item, "score description") for item in raw_criteria]
        else:
            if raw_criteria is None:
                criteria = None
            elif not isinstance(raw_criteria, Mapping):
                raise DecisionValidationError(
                    "noul 'criteria' must be an object or null"
                )
            elif not set(raw_criteria) <= {"true", "false"}:
                raise DecisionValidationError(
                    "noul criteria may only contain 'true' and 'false'"
                )
            else:
                criteria = {
                    str(key): _json_entry(item, "noul description")
                    for key, item in raw_criteria.items()
                }

        return cls(
            type=question_type,
            instructions=instructions,
            criteria=criteria,
        )

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "type": self.type.value,
            "instructions": self.instructions,
        }
        if self.criteria is not None or self.type is not QuestionType.NOUL:
            data["criteria"] = self.criteria
        return data


@dataclass(frozen=True)
class SystemOneRequest:
    model: str
    state: Any
    messages: Optional[Sequence[Mapping[str, Any]]]
    questions: Mapping[str, DecisionQuestion]
    decision_method: DecisionMethod = DecisionMethod.AUTO
    raw_logits: bool = False
    tools: Optional[Sequence[Mapping[str, Any]]] = None
    mm_processor_kwargs: Optional[Mapping[str, Any]] = None
    media_io_kwargs: Optional[Mapping[str, Mapping[str, Any]]] = None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SystemOneRequest":
        model = value.get("model")
        if not isinstance(model, str) or not model.strip():
            raise DecisionValidationError("'model' must be a non-empty string")

        state = value.get("state")
        messages = value.get("messages")
        if (state is None) == (messages is None):
            raise DecisionValidationError(
                "provide exactly one of 'state' or 'messages'"
            )
        if state is not None:
            if isinstance(state, (bool, int, float)) or not isinstance(
                state, (str, Mapping, list)
            ):
                raise DecisionValidationError(
                    "'state' must be a string, object, or array"
                )
            _validate_json(state, "state")
        if messages is not None:
            if (
                not isinstance(messages, Sequence)
                or isinstance(messages, (str, bytes))
                or not messages
            ):
                raise DecisionValidationError("'messages' must be a non-empty array")
            messages = [_message(item) for item in messages]

        raw_questions = value.get("questions")
        if not isinstance(raw_questions, Mapping) or not raw_questions:
            raise DecisionValidationError("'questions' must be a non-empty object")
        if len(raw_questions) > 256:
            raise DecisionValidationError("'questions' may contain at most 256 entries")

        questions: Dict[str, DecisionQuestion] = {}
        for raw_name, raw_question in raw_questions.items():
            if not isinstance(raw_name, str) or not raw_name:
                raise DecisionValidationError(
                    "question names must be non-empty strings"
                )
            name = raw_name
            if not isinstance(raw_question, Mapping):
                raise DecisionValidationError(f"question {name!r} must be an object")
            questions[name] = DecisionQuestion.from_dict(raw_question)

        raw_method = value.get("decision_method", DecisionMethod.AUTO.value)
        try:
            method = DecisionMethod(str(raw_method))
        except ValueError as error:
            raise DecisionValidationError(
                f"unsupported decision method {raw_method!r}"
            ) from error

        options = value.get("options", {})
        if not isinstance(options, Mapping):
            raise DecisionValidationError("'options' must be an object")
        unknown_options = set(options) - {"raw_logits"}
        if unknown_options:
            raise DecisionValidationError(
                f"unknown option fields: {sorted(unknown_options)!r}"
            )
        raw_logits = options.get("raw_logits", False)
        if not isinstance(raw_logits, bool):
            raise DecisionValidationError("'options.raw_logits' must be a boolean")

        tools = value.get("tools")
        mm_processor_kwargs = value.get("mm_processor_kwargs")
        media_io_kwargs = value.get("media_io_kwargs")
        _validate_optional_mapping_sequence(tools, "tools")
        if mm_processor_kwargs is not None and not isinstance(
            mm_processor_kwargs, Mapping
        ):
            raise DecisionValidationError(
                "'mm_processor_kwargs' must be an object or null"
            )
        if mm_processor_kwargs is not None:
            _validate_json(mm_processor_kwargs, "mm_processor_kwargs")
        if media_io_kwargs is not None and not isinstance(media_io_kwargs, Mapping):
            raise DecisionValidationError("'media_io_kwargs' must be an object or null")
        if media_io_kwargs is not None:
            if any(not isinstance(item, Mapping) for item in media_io_kwargs.values()):
                raise DecisionValidationError(
                    "'media_io_kwargs' values must be objects"
                )
            _validate_json(media_io_kwargs, "media_io_kwargs")

        return cls(
            model=model,
            state=state,
            messages=messages,
            questions=questions,
            decision_method=method,
            raw_logits=raw_logits,
            tools=tools,
            mm_processor_kwargs=mm_processor_kwargs,
            media_io_kwargs=media_io_kwargs,
        )


@dataclass(frozen=True)
class DecisionAnswer:
    type: QuestionType
    value: Any
    probabilities: Mapping[str, float]
    confidence: Optional[float] = None
    legend: Optional[Mapping[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "type": self.type.value,
        }
        if self.type is QuestionType.CHOICE:
            data["choice"] = self.value
            data["probabilities"] = dict(self.probabilities)
        elif self.type is QuestionType.SCORE:
            data["score"] = self.value
            data["probabilities"] = dict(self.probabilities)
            if self.legend is not None:
                data["legend"] = dict(self.legend)
        else:
            data["noul"] = self.value
        if self.confidence is not None:
            data["confidence"] = self.confidence
        return data


@dataclass(frozen=True)
class SystemOneResult:
    model: str
    answers: Mapping[str, DecisionAnswer]
    engine: str
    request_id: Optional[str] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    input_tokens: int = 0

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "model": self.model,
            "answers": {
                name: answer.to_dict() for name, answer in self.answers.items()
            },
            "usage": {
                "input_tokens": self.input_tokens,
                "output_tokens": 0,
            },
        }
        if self.request_id is not None:
            data["request_id"] = self.request_id
        data["metadata"] = {
            "engine": self.engine,
            **dict(self.metadata),
        }
        return data


def _json_entry(value: Any, name: str) -> Any:
    if value is not None and not isinstance(value, (str, Mapping, list)):
        raise DecisionValidationError(
            f"{name} must be text, an object, an array, or null"
        )
    _validate_json(value, name)
    return value


def _validate_json(value: Any, name: str) -> None:
    import json

    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise DecisionValidationError(
            f"{name} must contain valid finite JSON values"
        ) from error


def _message(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise DecisionValidationError("each chat message must be an object")
    role = value.get("role")
    if role not in {
        "system",
        "developer",
        "user",
        "assistant",
        "tool",
        "function",
    }:
        raise DecisionValidationError(f"unsupported chat role {role!r}")
    _validate_json(value, "chat message")
    return dict(value)


def _validate_optional_mapping_sequence(value: Any, name: str) -> None:
    if value is None:
        return
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or any(not isinstance(item, Mapping) for item in value)
    ):
        raise DecisionValidationError(f"'{name}' must be an array of objects or null")
    _validate_json(value, name)
