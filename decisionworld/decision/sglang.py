from __future__ import annotations

import asyncio
import copy
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from decisionworld.decision.engine import DecisionEngine
from decisionworld.decision.types import (
    DecisionAnswer,
    DecisionError,
    DecisionMethod,
    DecisionQuestion,
    QuestionType,
    SystemOneRequest,
    SystemOneResult,
)


class SGLangError(DecisionError):
    """Raised when a native SGLang endpoint cannot answer a request."""


@dataclass
class SGLangDeployment:
    """Portable SGLang launch specification with an optional managed process.

    The generated command can be used unchanged in a local shell, a Modal
    function, or another container. ``start`` is only a convenience for code
    that wants this object to own the child process.
    """

    model: str
    served_model_name: Optional[str] = None
    host: str = "0.0.0.0"
    port: int = 30000
    extra_args: Tuple[str, ...] = ()
    python_executable: str = sys.executable
    _process: Optional[subprocess.Popen] = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def base_url(self) -> str:
        client_host = "127.0.0.1" if self.host in {"0.0.0.0", "::"} else self.host
        return f"http://{client_host}:{self.port}"

    def command(self) -> Tuple[str, ...]:
        command = [
            self.python_executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            self.model,
            "--host",
            self.host,
            "--port",
            str(self.port),
        ]
        if self.served_model_name:
            command += ["--served-model-name", self.served_model_name]
        command += list(self.extra_args)
        return tuple(command)

    def start(self, *, timeout: float = 300.0) -> "SGLangDeployment":
        if self._process is not None and self._process.poll() is None:
            return self
        self._process = subprocess.Popen(self.command())
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise SGLangError(
                    f"SGLang exited during startup with code {self._process.returncode}"
                )
            try:
                _request_json(self.base_url, "/health", method="GET", timeout=1.0)
                return self
            except SGLangError:
                time.sleep(0.25)
        self.stop()
        raise SGLangError(f"SGLang did not become healthy within {timeout:g} seconds")

    def stop(self, *, timeout: float = 15.0) -> None:
        process, self._process = self._process, None
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    def __enter__(self) -> "SGLangDeployment":
        return self.start()

    def __exit__(self, *_args: object) -> None:
        self.stop()


class _SystemOneHttpEngine(DecisionEngine):
    endpoint = "/v1/systemone"

    def __init__(
        self,
        base_url: str,
        *,
        models: Optional[Sequence[str]] = None,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.models = None if models is None else set(models)
        self.timeout = timeout

    def supports(self, model: str) -> bool:
        return self.models is None or model in self.models

    async def ready(self) -> bool:
        try:
            await asyncio.get_running_loop().run_in_executor(
                None,
                partial(
                    _request_json,
                    self.base_url,
                    "/health",
                    method="GET",
                    timeout=self.timeout,
                ),
            )
        except SGLangError:
            return False
        return True

    async def decide(self, request: SystemOneRequest) -> SystemOneResult:
        if request.tools:
            raise SGLangError("native decision serving does not support tools")
        if request.messages is not None:
            return await self._decide_multimodal(request)
        if request.state is None:
            raise SGLangError(
                "native System One serving requires 'state' or 'messages'"
            )
        payload = {
            "model": request.model,
            "state": request.state,
            "questions": {
                name: question.to_dict() for name, question in request.questions.items()
            },
        }
        data = await asyncio.get_running_loop().run_in_executor(
            None,
            partial(
                _request_json,
                self.base_url,
                self.endpoint,
                payload,
                timeout=self.timeout,
            ),
        )
        return _systemone_result(data, request, engine=self.name)

    async def _decide_multimodal(self, request: SystemOneRequest) -> SystemOneResult:
        answers: Dict[str, DecisionAnswer] = {}
        input_tokens = 0
        served_model = request.model
        for question_id, question in request.questions.items():
            if question.type is not QuestionType.CHOICE:
                raise SGLangError(
                    "multimodal decisions currently support choice questions only"
                )
            options = tuple(str(option) for option in question.criteria)
            if not 2 <= len(options) <= 26:
                raise SGLangError("multimodal choice questions require 2 to 26 options")
            labels = tuple(chr(ord("A") + index) for index in range(len(options)))
            messages = multimodal_choice_messages(
                request.messages,
                question.instructions,
                question.criteria,
                labels=labels,
            )
            payload: Dict[str, Any] = {
                "model": request.model,
                "messages": messages,
                "temperature": 1.0,
                "max_tokens": 1,
                "logprobs": True,
                "top_logprobs": len(labels),
                "regex": "[" + "".join(labels) + "]",
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if request.mm_processor_kwargs is not None:
                payload["mm_processor_kwargs"] = request.mm_processor_kwargs
            if request.media_io_kwargs is not None:
                payload["media_io_kwargs"] = request.media_io_kwargs
            data = await asyncio.get_running_loop().run_in_executor(
                None,
                partial(
                    _request_json,
                    self.base_url,
                    "/v1/chat/completions",
                    payload,
                    timeout=self.timeout,
                ),
            )
            probabilities = _chat_label_probabilities(data, labels)
            winner = max(range(len(options)), key=probabilities.__getitem__)
            probability_map = dict(zip(options, probabilities))
            answers[question_id] = DecisionAnswer(
                type=QuestionType.CHOICE,
                value=options[winner],
                probabilities=probability_map,
                confidence=probabilities[winner],
            )
            usage = data.get("usage", {})
            if isinstance(usage, Mapping):
                input_tokens += int(usage.get("prompt_tokens", 0))
            served_model = str(data.get("model", served_model))
        return SystemOneResult(
            model=served_model,
            answers=answers,
            engine=self.name,
            input_tokens=input_tokens,
            metadata={
                "input": "multimodal_chat",
                "decision_format": "vlm_choice_v1",
            },
        )


class SGLangNativeEngine(_SystemOneHttpEngine):
    """Score typed questions without generation through ``/v1/decisions``."""

    method = DecisionMethod.SGLANG

    async def decide(self, request: SystemOneRequest) -> SystemOneResult:
        if request.tools:
            raise SGLangError("native decision serving does not support tools")
        if request.mm_processor_kwargs or request.media_io_kwargs:
            raise SGLangError(
                "native /v1/decisions does not accept multimodal processor overrides"
            )
        decision_input, images = _native_decision_input(request)
        payload = {
            "model": request.model,
            "input": decision_input,
            "questions": [
                _native_decision_question(name, question)
                for name, question in request.questions.items()
            ],
            "prompt_format_version": 1,
        }
        if images:
            payload["images"] = images
        data = await asyncio.get_running_loop().run_in_executor(
            None,
            partial(
                _request_json,
                self.base_url,
                "/v1/decisions",
                payload,
                timeout=self.timeout,
            ),
        )
        return _native_decision_result(data, request, engine=self.name)

    name = "sglang_native"


class SGLangHeadEngine(DecisionEngine):
    """Serve a learned SequenceClassification decision head via ``/v1/score``."""

    method = DecisionMethod.DECISION_HEAD
    name = "sglang_decision_head"

    def __init__(
        self,
        base_url: str,
        *,
        models: Optional[Sequence[str]] = None,
        timeout: float = 60.0,
        max_options: int = 255,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.models = None if models is None else set(models)
        self.timeout = timeout
        self.max_options = max_options

    def supports(self, model: str) -> bool:
        return self.models is None or model in self.models

    async def ready(self) -> bool:
        try:
            await asyncio.get_running_loop().run_in_executor(
                None,
                partial(
                    _request_json,
                    self.base_url,
                    "/health",
                    method="GET",
                    timeout=self.timeout,
                ),
            )
        except SGLangError:
            return False
        return True

    async def decide(self, request: SystemOneRequest) -> SystemOneResult:
        query, items, option_ids = compile_head_score_request(request)
        if any(len(options) > self.max_options for options in option_ids):
            raise SGLangError(
                f"decision head supports at most {self.max_options} options"
            )
        payload = {
            "model": request.model,
            "query": query,
            "items": items,
            "apply_softmax": False,
        }
        data = await asyncio.get_running_loop().run_in_executor(
            None,
            partial(
                _request_json,
                self.base_url,
                "/v1/score",
                payload,
                timeout=self.timeout,
            ),
        )
        scores = data.get("scores")
        if not isinstance(scores, list) or len(scores) != len(option_ids):
            raise SGLangError("SGLang returned the wrong number of head score rows")
        answers: Dict[str, DecisionAnswer] = {}
        for (question_id, question), options, row in zip(
            request.questions.items(), option_ids, scores
        ):
            if not isinstance(row, list) or len(row) < len(options):
                raise SGLangError("SGLang returned too few decision-head logits")
            probabilities = _softmax([float(value) for value in row[: len(options)]])
            probability_map = dict(zip(options, probabilities))
            winner = max(range(len(options)), key=probabilities.__getitem__)
            if question.type is QuestionType.CHOICE:
                value: Any = options[winner]
            elif question.type is QuestionType.SCORE:
                value = sum(index * p for index, p in enumerate(probabilities))
            else:
                value = probabilities[0]
            answers[question_id] = DecisionAnswer(
                type=question.type,
                value=value,
                probabilities=probability_map,
                confidence=probabilities[winner],
                legend=(
                    dict(zip(options, question.criteria))
                    if question.type is QuestionType.SCORE
                    else None
                ),
            )
        return SystemOneResult(
            model=str(data.get("model", request.model)),
            answers=answers,
            engine=self.name,
            input_tokens=int(data.get("prompt_tokens", 0)),
            metadata={"probabilities": "softmax_over_available_head_labels"},
        )


def compile_head_score_request(
    request: SystemOneRequest,
) -> Tuple[str, Tuple[str, ...], Tuple[Tuple[str, ...], ...]]:
    """Build the exact caller-owned text later consumed by SGLang `/v1/score`."""

    if request.state is None:
        raise SGLangError("decision-head scoring requires 'state'")
    query = "State:\n" + _compact_json(request.state) + "\n\n"
    items = []
    option_rows = []
    for question in request.questions.values():
        if question.type is QuestionType.CHOICE:
            options = tuple(str(value) for value in question.criteria)
            descriptions = list(question.criteria.values())
        elif question.type is QuestionType.SCORE:
            options = tuple(str(index) for index in range(len(question.criteria)))
            descriptions = list(question.criteria)
        else:
            options = ("yes", "no")
            criteria = question.criteria or {}
            descriptions = [criteria.get("true"), criteria.get("false")]
        lines = ["Question: " + _decision_text(question.instructions)]
        lines.extend(
            f"{index}: {name}"
            + ("" if description in (None, "") else " - " + _decision_text(description))
            for index, (name, description) in enumerate(zip(options, descriptions))
        )
        items.append("\n".join(lines))
        option_rows.append(options)
    return query, tuple(items), tuple(option_rows)


def multimodal_choice_messages(
    messages: Sequence[Mapping[str, Any]],
    instructions: Any,
    criteria: Mapping[str, Any],
    *,
    labels: Optional[Sequence[str]] = None,
) -> Sequence[Mapping[str, Any]]:
    """Append the versioned choice prompt to OpenAI-style multimodal messages."""

    option_ids = tuple(str(option) for option in criteria)
    answer_labels = tuple(
        labels or (chr(ord("A") + index) for index in range(len(option_ids)))
    )
    lines = ["Question: " + _decision_text(instructions)]
    for label, option, description in zip(answer_labels, option_ids, criteria.values()):
        line = f"{label}: {option}"
        if description not in (None, ""):
            line += " - " + _decision_text(description)
        lines.append(line)
    lines.append("Answer with the letter of one option only.")
    prompt = "\n".join(lines)

    output = copy.deepcopy(list(messages))
    text_part = {"type": "text", "text": prompt}
    if output and output[-1].get("role") == "user":
        content = output[-1].get("content")
        if isinstance(content, list):
            content.append(text_part)
        elif isinstance(content, str):
            output[-1]["content"] = [
                {"type": "text", "text": content},
                text_part,
            ]
        else:
            raise SGLangError("the final user message has invalid content")
    else:
        output.append({"role": "user", "content": [text_part]})
    return output


def _native_decision_input(
    request: SystemOneRequest,
) -> Tuple[Any, Sequence[Mapping[str, Any]]]:
    if request.messages is None:
        return request.state, ()
    if len(request.messages) != 1 or request.messages[0].get("role") != "user":
        raise SGLangError("native /v1/decisions accepts one input, not a chat history")
    content = request.messages[0].get("content")
    if isinstance(content, str):
        return content, ()
    if not isinstance(content, list):
        raise SGLangError("the decision input has invalid message content")
    text = []
    images = []
    for part in content:
        if not isinstance(part, Mapping):
            raise SGLangError("the decision input has an invalid content part")
        if part.get("type") == "text":
            value = part.get("text")
            if not isinstance(value, str):
                raise SGLangError("a decision text part must contain text")
            text.append(value)
        elif part.get("type") == "image_url":
            image = part.get("image_url")
            if not isinstance(image, Mapping) or not isinstance(image.get("url"), str):
                raise SGLangError("a decision image part must contain an image URL")
            images.append(dict(image))
        else:
            raise SGLangError(
                f"native decisions do not support content type {part.get('type')!r}"
            )
    decision_input = "\n".join(value for value in text if value.strip())
    if not decision_input:
        decision_input = "Use the images to answer the question."
    return decision_input, tuple(images)


def _native_decision_question(
    question_id: str,
    question: DecisionQuestion,
) -> Dict[str, Any]:
    native: Dict[str, Any] = {
        "id": question_id,
        "question": question.instructions,
    }
    if question.type is QuestionType.CHOICE:
        if not 2 <= len(question.criteria) <= 26:
            raise SGLangError("native choices require 2 to 26 options")
        native.update(
            {
                "type": "choice",
                "options": [
                    {"name": str(name), "description": description}
                    for name, description in question.criteria.items()
                ],
            }
        )
    elif question.type is QuestionType.SCORE:
        if not 2 <= len(question.criteria) <= 10:
            raise SGLangError("native scores require 2 to 10 levels")
        native.update({"type": "score", "levels": list(question.criteria)})
    else:
        criteria = question.criteria or {}
        native.update(
            {
                "type": "yes_no",
                "yes": criteria.get("true"),
                "no": criteria.get("false"),
            }
        )
    return native


def _native_decision_result(
    data: Mapping[str, Any],
    request: SystemOneRequest,
    *,
    engine: str,
) -> SystemOneResult:
    raw_answers = data.get("answers")
    if not isinstance(raw_answers, Mapping):
        raise SGLangError("SGLang returned no decision answers")
    answers: Dict[str, DecisionAnswer] = {}
    label_mass: Dict[str, float] = {}
    for name, question in request.questions.items():
        raw = raw_answers.get(name)
        if not isinstance(raw, Mapping):
            raise SGLangError(f"SGLang returned no answer for {name!r}")
        probabilities = raw.get("probabilities")
        if not isinstance(probabilities, Mapping):
            probabilities = {}
        normalized = {
            str(option): float(probability)
            for option, probability in probabilities.items()
        }
        if question.type is QuestionType.CHOICE:
            value = raw.get("choice")
        elif question.type is QuestionType.SCORE:
            value = raw.get("score")
        else:
            value = normalized.get("yes")
        answers[name] = DecisionAnswer(
            type=question.type,
            value=value,
            probabilities=normalized,
            confidence=max(normalized.values(), default=None),
        )
        if isinstance(raw.get("label_mass"), (int, float)):
            label_mass[name] = float(raw["label_mass"])
    usage = data.get("usage", {})
    input_tokens = (
        int(usage.get("prompt_tokens", usage.get("input_tokens", 0)))
        if isinstance(usage, Mapping)
        else 0
    )
    return SystemOneResult(
        model=str(data.get("model", request.model)),
        answers=answers,
        engine=engine,
        input_tokens=input_tokens,
        metadata={
            "decision_format": "sglang_native_v1",
            "prompt_format_version": data.get("prompt_format_version"),
            "label_mass": label_mass,
        },
    )


def _systemone_result(
    data: Mapping[str, Any],
    request: SystemOneRequest,
    *,
    engine: str,
) -> SystemOneResult:
    raw_answers = data.get("answers")
    if not isinstance(raw_answers, Mapping):
        raise SGLangError("decision server returned no answers")
    answers: Dict[str, DecisionAnswer] = {}
    label_mass: Dict[str, float] = {}
    for name, question in request.questions.items():
        raw = raw_answers.get(name)
        if not isinstance(raw, Mapping):
            raise SGLangError(f"decision server returned no answer for {name!r}")
        probabilities = raw.get("probabilities", {})
        if not isinstance(probabilities, Mapping):
            probabilities = {}
        if question.type is QuestionType.CHOICE:
            value = raw.get("choice")
        elif question.type is QuestionType.SCORE:
            value = raw.get("score")
        else:
            value = raw.get("noul")
        answers[name] = DecisionAnswer(
            type=question.type,
            value=value,
            probabilities={
                str(key): float(probability)
                for key, probability in probabilities.items()
            },
            confidence=(
                None if raw.get("confidence") is None else float(raw["confidence"])
            ),
            legend=raw.get("legend"),
        )
        if raw.get("x_label_mass") is not None:
            label_mass[name] = float(raw["x_label_mass"])
    usage = data.get("usage", {})
    return SystemOneResult(
        model=str(data.get("model", request.model)),
        answers=answers,
        engine=engine,
        input_tokens=(
            int(usage.get("input_tokens", 0)) if isinstance(usage, Mapping) else 0
        ),
        metadata={"label_mass": label_mass} if label_mass else {},
    )


def _chat_label_probabilities(
    data: Mapping[str, Any],
    labels: Sequence[str],
) -> Tuple[float, ...]:
    try:
        logprobs = data["choices"][0]["logprobs"]
    except (KeyError, IndexError, TypeError) as error:
        raise SGLangError("SGLang returned no multimodal choice logprobs") from error

    scores: Dict[str, float] = {}
    if isinstance(logprobs, Mapping):
        content = logprobs.get("content")
        if isinstance(content, list) and content:
            first = content[0]
            if isinstance(first, Mapping):
                top = first.get("top_logprobs")
                if isinstance(top, list):
                    for item in top:
                        if isinstance(item, Mapping):
                            token = str(item.get("token", "")).strip()
                            value = item.get("logprob")
                            if token in labels and isinstance(value, (int, float)):
                                scores[token] = float(value)
        legacy = logprobs.get("top_logprobs")
        if isinstance(legacy, list) and legacy and isinstance(legacy[0], Mapping):
            for token, value in legacy[0].items():
                clean = str(token).strip()
                if clean in labels and isinstance(value, (int, float)):
                    scores[clean] = float(value)
    if set(scores) != set(labels):
        missing = sorted(set(labels) - set(scores))
        raise SGLangError(
            f"SGLang returned no multimodal logprob for labels {missing!r}"
        )
    return _softmax([scores[label] for label in labels])


def _request_json(
    base_url: str,
    path: str,
    payload: Optional[Mapping[str, Any]] = None,
    *,
    method: str = "POST",
    timeout: float = 60.0,
) -> Mapping[str, Any]:
    request = Request(
        base_url.rstrip("/") + path,
        data=(
            None
            if payload is None
            else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        ),
        headers={"Content-Type": "application/json"},
        method=method,
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read()
            if not body:
                return {}
            if method == "GET":
                return {"status": response.status}
            data = json.loads(body)
    except HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise SGLangError(f"{path} failed with HTTP {error.code}: {body}") from error
    except (OSError, ValueError) as error:
        raise SGLangError(f"{path} request failed: {error}") from error
    if not isinstance(data, Mapping):
        raise SGLangError(f"{path} returned a non-object response")
    return data


def _softmax(values: Sequence[float]) -> Tuple[float, ...]:
    if not values or any(not math.isfinite(value) for value in values):
        raise SGLangError("decision-head logits must be finite and non-empty")
    maximum = max(values)
    weights = [math.exp(value - maximum) for value in values]
    total = math.fsum(weights)
    return tuple(value / total for value in weights)


def _compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _decision_text(value: Any) -> str:
    return value if isinstance(value, str) else _compact_json(value)
