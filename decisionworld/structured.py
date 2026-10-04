from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Mapping, Optional
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from decisionworld.decision.sglang import SGLangNativeEngine
from decisionworld.decision.types import SystemOneRequest
from decisionworld.vision import MultimodalInput


class StructuredActionError(Exception):
    """Raised when a structured-action provider cannot return a choice."""


@dataclass(frozen=True)
class StructuredAction:
    """One JSON action mapping returned by a structured decision provider."""

    choice: Mapping[str, Any]
    info: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChoiceField:
    """One classified field in a JSON choice mapping."""

    instructions: Any
    criteria: Mapping[str, Any]


class StructuredActionClient(ABC):
    """Provider-neutral client for choosing one JSON action mapping."""

    @abstractmethod
    async def choose(
        self,
        *,
        state: Any,
        fields: Mapping[str, ChoiceField],
    ) -> StructuredAction:
        """Classify every field and return their choices as one mapping."""
        raise NotImplementedError

    async def aclose(self) -> None:
        """Release resources owned by the client."""


class JevActionClient(StructuredActionClient):
    """Adapt a TypeSafe SDK client to the structured-action contract."""

    def __init__(
        self,
        client: Any,
        *,
        model: str = "jev-latest",
        choice_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.client = client
        self.model = model
        self._choice_factory = choice_factory

    async def choose(
        self,
        *,
        state: Any,
        fields: Mapping[str, ChoiceField],
    ) -> StructuredAction:
        choice_factory = self._choice_factory or _load_jev_choice()
        response = await self.client.system_one(
            state=state,
            questions={
                name: choice_factory(
                    instructions=field.instructions,
                    criteria=field.criteria,
                )
                for name, field in fields.items()
            },
            model=self.model,
        )
        request_id = getattr(response, "request_id", None)
        if request_id is None:
            request_id = getattr(response, "id", None)
        answers = {name: response.choices[name] for name in fields}
        return StructuredAction(
            choice={name: str(answer.choice) for name, answer in answers.items()},
            info={
                "provider": "jev",
                "model": self.model,
                "request_id": request_id,
                "fields": {
                    name: {
                        "confidence": getattr(answer, "confidence", None),
                        "probabilities": getattr(answer, "probabilities", None),
                    }
                    for name, answer in answers.items()
                },
            },
        )

class _HttpSystemOneActionClient(StructuredActionClient):
    """Shared HTTP adapter for System One choice endpoints."""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        base_url: str,
        api_key: Optional[str],
        timeout: float,
    ) -> None:
        self.provider = provider
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    async def choose(
        self,
        *,
        state: Any,
        fields: Mapping[str, ChoiceField],
    ) -> StructuredAction:
        loop = asyncio.get_running_loop()
        data = await loop.run_in_executor(
            None,
            partial(
                self._post,
                _system_one_payload(
                    model=self.model,
                    state=state,
                    fields=fields,
                ),
            ),
        )
        return _system_one_action(
            data,
            field_names=tuple(fields),
            provider=self.provider,
            fallback_model=self.model,
        )

    def _post(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(
            f"{self.base_url}/v1/systemone",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        except HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            raise StructuredActionError(
                f"{self.provider} request failed with HTTP " f"{error.code}: {body}"
            ) from error
        except OSError as error:
            raise StructuredActionError(
                f"{self.provider} request failed: {error}"
            ) from error
        if not isinstance(data, Mapping):
            raise StructuredActionError(
                f"{self.provider} returned a non-object response"
            )
        return data


class OpenJevActionClient(_HttpSystemOneActionClient):
    """Call OpenJEV's structured choice endpoint."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "openjev",
        base_url: str = "https://api.openjev.sh",
        timeout: float = 30.0,
    ) -> None:
        super().__init__(
            provider="openjev",
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
        )


class SGLangActionClient(_HttpSystemOneActionClient):
    """Score compact labeled choices with an SGLang server."""

    def __init__(
        self,
        *,
        model: str = "Qwen/Qwen3.5-0.8B",
        base_url: str = "http://127.0.0.1:30000",
        api_key: Optional[str] = None,
        timeout: float = 30.0,
    ) -> None:
        super().__init__(
            provider="sglang",
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
        )
        self._engine = SGLangNativeEngine(
            base_url,
            models=(model,),
            timeout=timeout,
        )

    async def choose(
        self,
        *,
        state: Any,
        fields: Mapping[str, ChoiceField],
    ) -> StructuredAction:
        payload = {
            "model": self.model,
            "questions": {
                name: {
                    "type": "choice",
                    "instructions": field.instructions,
                    "criteria": dict(field.criteria),
                }
                for name, field in fields.items()
            },
        }
        if isinstance(state, MultimodalInput):
            payload.update(
                {
                    "messages": list(state.messages),
                    "mm_processor_kwargs": state.mm_processor_kwargs,
                    "media_io_kwargs": state.media_io_kwargs,
                }
            )
        else:
            payload["state"] = state
        result = await self._engine.decide(SystemOneRequest.from_dict(payload))
        return _system_one_action(
            result.to_dict(),
            field_names=tuple(fields),
            provider=self.provider,
            fallback_model=self.model,
        )

def _system_one_payload(
    *,
    model: str,
    state: Any,
    fields: Mapping[str, ChoiceField],
) -> Mapping[str, Any]:
    return {
        "model": model,
        "state": state,
        "questions": {
            name: {
                "type": "choice",
                "instructions": field.instructions,
                "criteria": dict(field.criteria),
            }
            for name, field in fields.items()
        },
    }


def _system_one_action(
    data: Mapping[str, Any],
    *,
    field_names: tuple[str, ...],
    provider: str,
    fallback_model: str,
) -> StructuredAction:
    raw_answers = data.get("answers")
    if not isinstance(raw_answers, Mapping):
        raise StructuredActionError(f"{provider} returned no choice mapping")
    choice = {}
    fields = {}
    for name in field_names:
        answer = raw_answers.get(name)
        if not isinstance(answer, Mapping) or answer.get("choice") is None:
            raise StructuredActionError(
                f"{provider} returned no choice for field {name!r}"
            )
        choice[name] = str(answer["choice"])
        fields[name] = {
            "confidence": answer.get("confidence"),
            "probabilities": answer.get("probabilities"),
        }
    metadata = data.get("metadata")
    info = {
        "provider": provider,
        "model": data.get("model", fallback_model),
        "request_id": data.get("request_id"),
        "fields": fields,
    }
    if isinstance(metadata, Mapping) and metadata.get("engine") is not None:
        info["engine"] = metadata["engine"]
    return StructuredAction(choice=choice, info=info)


def _load_jev_choice() -> Callable[..., Any]:
    try:
        from typesafe_sdk import Choice
    except ImportError as error:
        raise RuntimeError(
            "JevActionClient requires typesafe-sdk or an explicit choice_factory"
        ) from error
    return Choice
