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
    choice: str
    info: Mapping[str, Any] = field(default_factory=dict)


class StructuredActionClient(ABC):
    """Provider-neutral client for choosing one named action."""

    @abstractmethod
    async def choose(
        self,
        *,
        state: Any,
        instructions: str,
        criteria: Mapping[str, Any],
    ) -> StructuredAction:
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
        instructions: str,
        criteria: Mapping[str, Any],
    ) -> StructuredAction:
        choice_factory = self._choice_factory or _load_jev_choice()
        response = await self.client.system_one(
            state=state,
            questions={
                "action": choice_factory(
                    instructions=instructions,
                    criteria=criteria,
                )
            },
            model=self.model,
        )
        answer = response.choices["action"]
        request_id = getattr(response, "request_id", None)
        if request_id is None:
            request_id = getattr(response, "id", None)
        return StructuredAction(
            choice=str(answer.choice),
            info={
                "provider": "jev",
                "model": self.model,
                "request_id": request_id,
                "confidence": getattr(answer, "confidence", None),
                "probabilities": getattr(answer, "probabilities", None),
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
        instructions: str,
        criteria: Mapping[str, Any],
    ) -> StructuredAction:
        loop = asyncio.get_running_loop()
        data = await loop.run_in_executor(
            None,
            partial(
                self._post,
                _system_one_payload(
                    model=self.model,
                    state=state,
                    instructions=instructions,
                    criteria=criteria,
                ),
            ),
        )
        return _system_one_action(
            data,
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
    """Call SGLang's native System One decision endpoint directly."""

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
        instructions: str,
        criteria: Mapping[str, Any],
    ) -> StructuredAction:
        if not isinstance(state, MultimodalInput):
            return await super().choose(
                state=state,
                instructions=instructions,
                criteria=criteria,
            )
        payload = {
            "model": self.model,
            "messages": list(state.messages),
            "questions": {
                "action": {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": dict(criteria),
                }
            },
            "mm_processor_kwargs": state.mm_processor_kwargs,
            "media_io_kwargs": state.media_io_kwargs,
        }
        result = await self._engine.decide(SystemOneRequest.from_dict(payload))
        return _system_one_action(
            result.to_dict(),
            provider=self.provider,
            fallback_model=self.model,
        )


def _system_one_payload(
    *,
    model: str,
    state: Any,
    instructions: str,
    criteria: Mapping[str, Any],
) -> Mapping[str, Any]:
    payload = {
        "model": model,
        "state": state,
        "questions": {
            "action": {
                "type": "choice",
                "instructions": instructions,
                "criteria": dict(criteria),
            }
        },
    }
    return payload


def _system_one_action(
    data: Mapping[str, Any],
    *,
    provider: str,
    fallback_model: str,
) -> StructuredAction:
    try:
        answer = data["answers"]["action"]
        choice = str(answer["choice"])
    except (KeyError, TypeError) as error:
        raise StructuredActionError(f"{provider} returned no action choice") from error
    metadata = data.get("metadata")
    info = {
        "provider": provider,
        "model": data.get("model", fallback_model),
        "request_id": data.get("request_id"),
        "confidence": answer.get("confidence"),
        "probabilities": answer.get("probabilities"),
    }
    if isinstance(metadata, Mapping) and metadata.get("engine") is not None:
        info["engine"] = metadata["engine"]
    return StructuredAction(
        choice=choice,
        info=info,
    )


def _load_jev_choice() -> Callable[..., Any]:
    try:
        from typesafe_sdk import Choice
    except ImportError as error:
        raise RuntimeError(
            "JevActionClient requires typesafe-sdk or an explicit choice_factory"
        ) from error
    return Choice
