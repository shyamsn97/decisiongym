from __future__ import annotations

import asyncio
import math
from abc import ABC, abstractmethod
from concurrent.futures import Executor
from dataclasses import dataclass, field
from functools import partial
from time import perf_counter
from typing import Any, Callable, Generic, Mapping, Optional, TypeVar

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Space

from decisionworld.structured import ChoiceField, StructuredActionClient
from decisionworld.vision import MultimodalInput
from decisionworld.wrappers import DecisionSpec

ObservationT = TypeVar("ObservationT")
ActionT = TypeVar("ActionT")


def _identity_state(
    observation: ObservationT,
    info: Mapping[str, Any],
) -> ObservationT:
    return observation


def _decision_spec(env: Any) -> DecisionSpec[Any]:
    getter = getattr(env, "get_wrapper_attr", None)
    try:
        spec = (
            getter("decision_spec")
            if getter is not None
            else getattr(env, "decision_spec")
        )
    except (AttributeError, gym.error.Error) as error:
        raise PolicyError(
            "environment has no DecisionWrapper; provide decision metadata"
        ) from error
    if not isinstance(spec, DecisionSpec):
        raise PolicyError("environment decision_spec has the wrong type")
    return spec


class PolicyError(Exception):
    """Base class for policy execution errors."""


class InvalidPolicyActionError(PolicyError):
    """Raised when a policy returns an action outside its declared space."""

    def __init__(self, action: Any) -> None:
        self.action = action
        super().__init__(f"policy returned an invalid action: {action!r}")


@dataclass(frozen=True)
class PolicyDecision(Generic[ActionT]):
    """One complete policy action plus serializable diagnostics."""

    action: ActionT
    info: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PolicyInput:
    """Exact rendered model input used to score one decision."""

    input_ids: tuple[int, ...]
    answer_token_index: int
    label_token_ids: tuple[int, ...]
    option_ids: tuple[str, ...]
    multimodal_inputs: Optional[Mapping[str, Any]] = None

    def __post_init__(self) -> None:
        if not self.input_ids:
            raise ValueError("policy input_ids cannot be empty")
        if not 0 <= self.answer_token_index < len(self.input_ids):
            raise ValueError("answer_token_index is outside input_ids")
        if len(self.label_token_ids) < 2:
            raise ValueError("a policy input requires at least two labels")
        if len(self.label_token_ids) != len(self.option_ids):
            raise ValueError("label_token_ids and option_ids must have equal length")
        if len(set(self.option_ids)) != len(self.option_ids):
            raise ValueError("option_ids must be unique")


@dataclass(frozen=True)
class PolicyTrace:
    """Rendered input and sampled action metadata recorded during a rollout."""

    policy_input: PolicyInput
    selected_option: int
    log_probability: float
    probabilities: tuple[float, ...]
    model_version: str

    def __post_init__(self) -> None:
        option_count = len(self.policy_input.option_ids)
        if not 0 <= self.selected_option < option_count:
            raise ValueError("selected_option is outside the policy options")
        if len(self.probabilities) != option_count:
            raise ValueError("probabilities must match the policy options")
        if any(
            not math.isfinite(probability) or probability < 0
            for probability in self.probabilities
        ):
            raise ValueError("probabilities must be finite and non-negative")
        if not math.isclose(sum(self.probabilities), 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("probabilities must sum to one")
        if not math.isfinite(self.log_probability):
            raise ValueError("log_probability must be finite")
        if not self.model_version:
            raise ValueError("model_version cannot be empty")


class PolicyBase(ABC, Generic[ObservationT, ActionT]):
    """Shared configuration and reset contract for policies."""

    def __init__(
        self,
        observation_space: Space[ObservationT],
        action_space: Space[ActionT],
    ) -> None:
        self.observation_space = observation_space
        self.action_space = action_space

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Reset episode-local state and policy randomness."""


class SyncPolicy(PolicyBase[ObservationT, ActionT], ABC):
    """A policy whose decision is available without awaiting."""

    @abstractmethod
    def act(
        self,
        observation: ObservationT,
        *,
        info: Optional[Mapping[str, Any]] = None,
    ) -> PolicyDecision[ActionT]:
        """Return one complete synchronous decision."""
        ...

    def close(self) -> None:
        """Release synchronous resources."""


class AsyncPolicy(PolicyBase[ObservationT, ActionT], ABC):
    """A policy whose decision may suspend the caller."""

    @abstractmethod
    async def act(
        self,
        observation: ObservationT,
        *,
        info: Optional[Mapping[str, Any]] = None,
    ) -> PolicyDecision[ActionT]:
        """Return one complete asynchronous decision."""
        ...

    async def aclose(self) -> None:
        """Release asynchronous resources."""


@dataclass(frozen=True)
class ActionProposal(Generic[ActionT]):
    """Provider scores plus the domain decoder for one pending action."""

    provider_choice: Mapping[str, str]
    probabilities: Mapping[str, Mapping[str, float]]
    decode: Callable[[Mapping[str, str]], ActionT]
    format_choice: Callable[[Mapping[str, str]], Any] = dict
    info: Mapping[str, Any] = field(default_factory=dict)


class ActionProposalPolicy(
    PolicyBase[ObservationT, ActionT],
    ABC,
    Generic[ObservationT, ActionT],
):
    """A policy model that scores actions without selecting one."""

    @abstractmethod
    async def propose(
        self,
        observation: ObservationT,
        *,
        info: Optional[Mapping[str, Any]] = None,
    ) -> ActionProposal[ActionT]:
        """Return an action distribution and its domain decoder."""
        ...

    async def aclose(self) -> None:
        """Release asynchronous resources."""


class ActionPolicyWrapper(
    AsyncPolicy[ObservationT, ActionT],
    ABC,
    Generic[ObservationT, ActionT],
):
    """Base class for action selection over a proposal policy."""

    def __init__(
        self,
        policy: ActionProposalPolicy[ObservationT, ActionT],
    ) -> None:
        super().__init__(policy.observation_space, policy.action_space)
        self.policy = policy

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.policy.reset(seed=seed, options=options)

    def _decision(
        self,
        proposal: ActionProposal[ActionT],
        choice: Mapping[str, str],
        *,
        selection_info: Mapping[str, Any],
    ) -> PolicyDecision[ActionT]:
        action = proposal.decode(choice)
        if not self.action_space.contains(action):
            raise InvalidPolicyActionError(action)
        return PolicyDecision(
            action=action,
            info={
                **proposal.info,
                "provider_choice": proposal.format_choice(proposal.provider_choice),
                "choice": proposal.format_choice(choice),
                **selection_info,
            },
        )

    async def aclose(self) -> None:
        await self.policy.aclose()


def _valid_probabilities(
    proposal: ActionProposal[Any],
    field_name: str,
) -> tuple[list[str], np.ndarray]:
    labels = []
    weights = []
    for label, probability in proposal.probabilities.get(field_name, {}).items():
        try:
            value = float(probability)
        except (TypeError, ValueError):
            continue
        if value < 0 or not np.isfinite(value):
            continue
        labels.append(str(label))
        weights.append(value)
    values = np.asarray(weights, dtype=np.float64)
    if not labels or float(values.sum()) <= 0:
        return [], np.asarray([], dtype=np.float64)
    return labels, values / values.sum()


def _training_trace(
    proposal: ActionProposal[Any],
    choice: Mapping[str, str],
    probabilities: Mapping[str, Mapping[str, float]],
    log_probability: float,
) -> Optional[PolicyTrace]:
    policy_input = proposal.info.get("policy_input")
    if policy_input is None:
        return None
    if not isinstance(policy_input, PolicyInput):
        raise PolicyError("proposal policy_input must be a PolicyInput")
    if len(choice) != 1:
        raise PolicyError("training traces require exactly one action field")
    field_name, selected_label = next(iter(choice.items()))
    distribution = probabilities.get(field_name)
    if distribution is None:
        raise PolicyError("training trace is missing the sampled distribution")
    if set(distribution) != set(policy_input.option_ids):
        raise PolicyError("sampled labels do not match policy_input option_ids")
    try:
        selected_option = policy_input.option_ids.index(selected_label)
    except ValueError as error:
        raise PolicyError(
            "selected label is outside policy_input option_ids"
        ) from error
    model_version = proposal.info.get("model_version")
    if not isinstance(model_version, str) or not model_version:
        raise PolicyError("training traces require a model_version")
    return PolicyTrace(
        policy_input=policy_input,
        selected_option=selected_option,
        log_probability=log_probability,
        probabilities=tuple(
            float(distribution[option]) for option in policy_input.option_ids
        ),
        model_version=model_version,
    )


class GreedyActionPolicy(
    ActionPolicyWrapper[ObservationT, ActionT],
    Generic[ObservationT, ActionT],
):
    """Select the highest-probability value for every proposed action field."""

    async def act(
        self,
        observation: ObservationT,
        *,
        info: Optional[Mapping[str, Any]] = None,
    ) -> PolicyDecision[ActionT]:
        proposal = await self.policy.propose(observation, info=info)
        choice = {}
        fallback_fields = []
        for name, fallback in proposal.provider_choice.items():
            labels, probabilities = _valid_probabilities(proposal, name)
            if labels:
                choice[name] = labels[int(np.argmax(probabilities))]
            else:
                choice[name] = str(fallback)
                fallback_fields.append(name)
        return self._decision(
            proposal,
            choice,
            selection_info={
                "selection": "greedy",
                "fallback_fields": fallback_fields,
            },
        )


class CategoricalActionPolicy(
    ActionPolicyWrapper[ObservationT, ActionT],
    Generic[ObservationT, ActionT],
):
    """Sample each proposed field from its categorical distribution."""

    def __init__(
        self,
        policy: ActionProposalPolicy[ObservationT, ActionT],
        *,
        temperature: float = 1.0,
    ) -> None:
        super().__init__(policy)
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        self.temperature = float(temperature)
        self._rng = np.random.default_rng()

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().reset(seed=seed, options=options)
        self._rng = np.random.default_rng(seed)

    async def act(
        self,
        observation: ObservationT,
        *,
        info: Optional[Mapping[str, Any]] = None,
    ) -> PolicyDecision[ActionT]:
        proposal = await self.policy.propose(observation, info=info)
        choice = {}
        fallback_fields = []
        log_probability = 0.0
        entropy = 0.0
        sampled_probabilities = {}
        for name, fallback in proposal.provider_choice.items():
            labels, probabilities = _valid_probabilities(proposal, name)
            if not labels:
                choice[name] = str(fallback)
                fallback_fields.append(name)
                continue
            logits = np.full_like(probabilities, -np.inf)
            positive = probabilities > 0
            logits[positive] = np.log(probabilities[positive]) / self.temperature
            logits -= np.max(logits)
            probabilities = np.exp(logits)
            probabilities /= probabilities.sum()
            sampled_probabilities[name] = {
                label: float(probability)
                for label, probability in zip(labels, probabilities)
            }
            selected_index = int(self._rng.choice(len(labels), p=probabilities))
            choice[name] = labels[selected_index]
            log_probability += float(np.log(probabilities[selected_index]))
            nonzero = probabilities[probabilities > 0]
            entropy -= float(np.sum(nonzero * np.log(nonzero)))
        selection_info: dict[str, Any] = {
            "selection": "categorical",
            "temperature": self.temperature,
            "log_probability": log_probability,
            "entropy": entropy,
            "fallback_fields": fallback_fields,
        }
        trace = _training_trace(
            proposal,
            choice,
            sampled_probabilities,
            log_probability,
        )
        if trace is not None:
            selection_info["training"] = trace
        return self._decision(
            proposal,
            choice,
            selection_info=selection_info,
        )


@dataclass(frozen=True)
class StructuredChoiceSpec(Generic[ActionT]):
    """One provider-neutral choice request prepared by a domain policy."""

    state: Any
    instructions: str
    criteria: Mapping[str, Any]
    decode: Callable[[str], ActionT]
    normalize: Callable[[str], str] = str.strip
    info: Mapping[str, Any] = field(default_factory=dict)
    on_valid: Optional[Callable[[str, ActionT], Mapping[str, Any]]] = None


class StructuredChoicePolicy(
    AsyncPolicy[ObservationT, ActionT],
    ABC,
    Generic[ObservationT, ActionT],
):
    """Shared choose/decode/validate flow for structured-action policies."""

    def __init__(
        self,
        observation_space: Space[ObservationT],
        action_space: Space[ActionT],
        *,
        client: StructuredActionClient,
    ) -> None:
        super().__init__(observation_space, action_space)
        self.client = client

    @abstractmethod
    async def prepare_choice(
        self,
        observation: ObservationT,
        *,
        info: Optional[Mapping[str, Any]] = None,
    ) -> StructuredChoiceSpec[ActionT]:
        """Build one choice request and its domain-specific decoder."""

    async def act(
        self,
        observation: ObservationT,
        *,
        info: Optional[Mapping[str, Any]] = None,
    ) -> PolicyDecision[ActionT]:
        spec = await self.prepare_choice(observation, info=info)
        started_at = perf_counter()
        result = await self.client.choose(
            state=spec.state,
            fields={
                "action": ChoiceField(
                    instructions=spec.instructions,
                    criteria=spec.criteria,
                )
            },
        )
        if set(result.choice) != {"action"}:
            raise PolicyError(
                "structured choice client must return exactly the 'action' field"
            )
        choice = spec.normalize(str(result.choice["action"]))
        action = spec.decode(choice)
        if not self.action_space.contains(action):
            raise InvalidPolicyActionError(action)
        valid_info = {} if spec.on_valid is None else spec.on_valid(choice, action)
        return PolicyDecision(
            action=action,
            info={
                **result.info,
                **spec.info,
                **valid_info,
                "choice": {"action": choice},
                "latency_seconds": perf_counter() - started_at,
            },
        )

    async def aclose(self) -> None:
        await self.client.aclose()


class Policy(
    StructuredChoicePolicy[ObservationT, ActionT],
    Generic[ObservationT, ActionT],
):
    """Configurable structured policy over environment-owned observations."""

    def __init__(
        self,
        observation_space: Space[ObservationT],
        action_space: Space[ActionT],
        *,
        client: StructuredActionClient,
        instructions: str,
        criteria: Mapping[str, Any],
        decode: Callable[[str], ActionT],
        state_encoder: Callable[
            [ObservationT, Mapping[str, Any]], Any
        ] = _identity_state,
        normalize: Callable[[str], str] = str.strip,
    ) -> None:
        super().__init__(observation_space, action_space, client=client)
        self.instructions = instructions
        self.criteria = criteria
        self.decode = decode
        self.state_encoder = state_encoder
        self.normalize = normalize

    @classmethod
    def from_env(
        cls,
        env: gym.Env[ObservationT, ActionT],
        *,
        client: StructuredActionClient,
        state_encoder: Callable[
            [ObservationT, Mapping[str, Any]], Any
        ] = _identity_state,
        normalize: Callable[[str], str] = str.strip,
    ) -> "Policy[ObservationT, ActionT]":
        spec = _decision_spec(env)
        return cls(
            env.observation_space,
            env.action_space,
            client=client,
            instructions=spec.instructions,
            criteria=spec.criteria,
            decode=spec.decode,
            state_encoder=state_encoder,
            normalize=normalize,
        )

    async def prepare_choice(
        self,
        observation: ObservationT,
        *,
        info: Optional[Mapping[str, Any]] = None,
    ) -> StructuredChoiceSpec[ActionT]:
        environment_info = info or {}
        return StructuredChoiceSpec(
            state=self.state_encoder(observation, environment_info),
            instructions=self.instructions,
            criteria=self.criteria,
            decode=self.decode,
            normalize=self.normalize,
        )


class VisionPolicy(
    Policy[ObservationT, ActionT],
    Generic[ObservationT, ActionT],
):
    """Structured policy for image observations emitted by an environment."""

    def __init__(
        self,
        observation_space: Space[ObservationT],
        action_space: Space[ActionT],
        *,
        client: StructuredActionClient,
        instructions: str,
        criteria: Mapping[str, Any],
        decode: Callable[[str], ActionT],
        normalize: Callable[[str], str] = str.strip,
        image_detail: Optional[str] = None,
        mm_processor_kwargs: Optional[Mapping[str, Any]] = None,
        media_io_kwargs: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> None:
        def encode(observation: ObservationT, info: Mapping[str, Any]) -> Any:
            if isinstance(observation, MultimodalInput):
                return observation
            kwargs = {
                "detail": image_detail,
                "mm_processor_kwargs": mm_processor_kwargs,
                "media_io_kwargs": media_io_kwargs,
            }
            if isinstance(observation, np.ndarray):
                if observation.ndim == 4:
                    return MultimodalInput.from_image_arrays(
                        observation,
                        text=(
                            "Frames are ordered from oldest to newest; "
                            "the final frame is the current state."
                        ),
                        **kwargs,
                    )
                return MultimodalInput.from_image_array(observation, **kwargs)
            if isinstance(observation, bytes):
                return MultimodalInput.from_image_bytes(observation, **kwargs)
            if isinstance(observation, str):
                return MultimodalInput.from_image_url(observation, **kwargs)
            raise PolicyError(
                "vision observations must be uint8 arrays, image bytes, "
                "image URLs, or MultimodalInput"
            )

        super().__init__(
            observation_space,
            action_space,
            client=client,
            instructions=instructions,
            criteria=criteria,
            decode=decode,
            state_encoder=encode,
            normalize=normalize,
        )

    @classmethod
    def from_env(
        cls,
        env: gym.Env[ObservationT, ActionT],
        *,
        client: StructuredActionClient,
        normalize: Callable[[str], str] = str.strip,
        image_detail: Optional[str] = None,
        mm_processor_kwargs: Optional[Mapping[str, Any]] = None,
        media_io_kwargs: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> "VisionPolicy[ObservationT, ActionT]":
        spec = _decision_spec(env)
        return cls(
            env.observation_space,
            env.action_space,
            client=client,
            instructions=spec.instructions,
            criteria=spec.criteria,
            decode=spec.decode,
            normalize=normalize,
            image_detail=image_detail,
            mm_processor_kwargs=mm_processor_kwargs,
            media_io_kwargs=media_io_kwargs,
        )


class InlineAsyncPolicy(
    AsyncPolicy[ObservationT, ActionT],
    Generic[ObservationT, ActionT],
):
    """Expose a genuinely quick synchronous policy to an async runner."""

    def __init__(
        self,
        policy: SyncPolicy[ObservationT, ActionT],
    ) -> None:
        super().__init__(policy.observation_space, policy.action_space)
        self.policy = policy

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.policy.reset(seed=seed, options=options)

    async def act(
        self,
        observation: ObservationT,
        *,
        info: Optional[Mapping[str, Any]] = None,
    ) -> PolicyDecision[ActionT]:
        return self.policy.act(observation, info=info)

    async def aclose(self) -> None:
        self.policy.close()


class ExecutorAsyncPolicy(
    AsyncPolicy[ObservationT, ActionT],
    Generic[ObservationT, ActionT],
):
    """Run a CPU-heavy synchronous policy in an executor."""

    def __init__(
        self,
        policy: SyncPolicy[ObservationT, ActionT],
        *,
        executor: Optional[Executor] = None,
    ) -> None:
        super().__init__(policy.observation_space, policy.action_space)
        self.policy = policy
        self.executor = executor

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.policy.reset(seed=seed, options=options)

    async def act(
        self,
        observation: ObservationT,
        *,
        info: Optional[Mapping[str, Any]] = None,
    ) -> PolicyDecision[ActionT]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self.executor,
            partial(self.policy.act, observation, info=info),
        )

    async def aclose(self) -> None:
        self.policy.close()
