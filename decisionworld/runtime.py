from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, Generic, Mapping, Optional, TypeVar

import gymnasium as gym

from decisionworld.policy import AsyncPolicy, PolicyDecision
from decisionworld.world import Exportable, Info

ObservationT = TypeVar("ObservationT")
ActionT = TypeVar("ActionT")
ExportT = TypeVar("ExportT")


@dataclass(frozen=True)
class Transition(Generic[ObservationT, ActionT]):
    observation: ObservationT
    decision: PolicyDecision[ActionT]
    reward: float
    next_observation: ObservationT
    terminated: bool
    truncated: bool
    info: Mapping[str, Any]


@dataclass(frozen=True)
class TaggedTransition:
    source: str
    transition: Transition[Any, Any]


async def rollout(
    env: Any,
    policy: AsyncPolicy[ObservationT, ActionT],
    *,
    seed: Optional[int] = None,
    reset_options: Optional[Info] = None,
) -> AsyncIterator[Transition[ObservationT, ActionT]]:
    """Run any Gym-shaped environment and yield every complete transition."""

    policy.reset(seed=seed, options=reset_options)
    observation, info = env.reset(seed=seed, options=reset_options)
    while True:
        decision = await policy.act(observation, info=info)
        next_observation, reward, terminated, truncated, step_info = env.step(
            decision.action
        )
        transition = Transition(
            observation=observation,
            decision=decision,
            reward=float(reward),
            next_observation=next_observation,
            terminated=bool(terminated),
            truncated=bool(truncated),
            info=step_info,
        )
        yield transition
        if terminated or truncated:
            return
        observation, info = next_observation, step_info


async def consume_export(
    env: gym.Env[ObservationT, ActionT],
    policy: AsyncPolicy[ObservationT, ActionT],
    *,
    seed: Optional[int] = None,
    reset_options: Optional[Info] = None,
) -> ExportT:
    async for _ in rollout(
        env,
        policy,
        seed=seed,
        reset_options=reset_options,
    ):
        pass
    if not isinstance(env, Exportable):
        raise TypeError("environment does not implement export()")
    return env.export()


async def merge_rollouts(
    *,
    stop_when: Optional[str] = None,
    **streams: AsyncIterator[Transition[Any, Any]],
) -> AsyncIterator[TaggedTransition]:
    """Merge independently paced transition streams without lockstep."""

    iterators = {name: stream.__aiter__() for name, stream in streams.items()}
    pending: Dict[asyncio.Task[Any], str] = {
        asyncio.create_task(iterator.__anext__()): name
        for name, iterator in iterators.items()
    }
    try:
        while pending:
            done, _ = await asyncio.wait(
                pending,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in done:
                name = pending.pop(task)
                try:
                    transition = task.result()
                except StopAsyncIteration:
                    if name == stop_when:
                        return
                    continue
                yield TaggedTransition(name, transition)
                pending[asyncio.create_task(iterators[name].__anext__())] = name
    finally:
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        for iterator in iterators.values():
            close = getattr(iterator, "aclose", None)
            if close is not None:
                result = close()
                if inspect.isawaitable(result):
                    await result
