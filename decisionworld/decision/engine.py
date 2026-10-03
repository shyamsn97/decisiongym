from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict

from decisionworld.decision.types import (
    DecisionError,
    DecisionMethod,
    SystemOneRequest,
    SystemOneResult,
)


class DecisionEngine(ABC):
    """Backend-neutral engine for one System One request."""

    method: DecisionMethod
    name: str

    def supports(self, model: str) -> bool:
        """Return whether this engine can serve the requested model."""
        return True

    @abstractmethod
    async def decide(self, request: SystemOneRequest) -> SystemOneResult:
        raise NotImplementedError

    async def aclose(self) -> None:
        """Release resources owned by the engine."""

    async def ready(self) -> bool:
        """Return whether the engine's backing service is reachable."""
        return True


class DecisionEngineNotFoundError(DecisionError):
    """Raised when no compatible engine is registered."""


class DecisionEngineRegistry:
    """Resolve explicit or automatic decision methods to engines."""

    def __init__(self) -> None:
        self._engines: Dict[DecisionMethod, DecisionEngine] = {}

    def register(self, engine: DecisionEngine) -> None:
        if engine.method is DecisionMethod.AUTO:
            raise ValueError("engines cannot register for the 'auto' method")
        self._engines[engine.method] = engine

    def resolve(
        self,
        method: DecisionMethod,
        model: str,
    ) -> DecisionEngine:
        if method is not DecisionMethod.AUTO:
            return self._compatible_engine(method, model)

        for candidate in (
            DecisionMethod.DECISION_HEAD,
            DecisionMethod.SGLANG,
        ):
            engine = self._engines.get(candidate)
            if engine is not None and engine.supports(model):
                return engine
        raise DecisionEngineNotFoundError(
            f"no decision engine supports model {model!r}"
        )

    def _compatible_engine(
        self,
        method: DecisionMethod,
        model: str,
    ) -> DecisionEngine:
        engine = self._engines.get(method)
        if engine is None:
            raise DecisionEngineNotFoundError(
                f"decision engine {method.value!r} is not registered"
            )
        if not engine.supports(model):
            raise DecisionEngineNotFoundError(
                f"decision engine {method.value!r} does not support " f"model {model!r}"
            )
        return engine

    async def decide(self, request: SystemOneRequest) -> SystemOneResult:
        engine = self.resolve(request.decision_method, request.model)
        return await engine.decide(request)

    async def aclose(self) -> None:
        for engine in self._engines.values():
            await engine.aclose()

    async def ready(self) -> bool:
        if not self._engines:
            return False
        for engine in self._engines.values():
            if not await engine.ready():
                return False
        return True
