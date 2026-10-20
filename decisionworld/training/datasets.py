from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, List, Mapping, Sequence, Tuple

from decisionworld.policy import PolicyInput
from decisionworld.trajectories import TrainingEpisode
from decisionworld.wrappers import RecordedTransition


@dataclass(frozen=True)
class ActorExample:
    """One selected action and its group-relative advantage."""

    policy_input: PolicyInput
    selected_option: int
    old_log_probability: float
    advantage: float
    model_version: str
    group_id: str


@dataclass(frozen=True)
class BeliefExample:
    """One rendered belief question and its outcome distribution."""

    policy_input: PolicyInput
    target: Tuple[float, ...]
    question_name: str
    episode_id: str


@dataclass(frozen=True)
class BeliefQuestion:
    """A rendered outcome question and its factual target function."""

    name: str
    horizon: int
    question: Mapping[str, Mapping[str, Any]]
    target: Callable[
        [RecordedTransition, Sequence[RecordedTransition]],
        Mapping[str, float],
    ]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("belief question name cannot be empty")
        if self.horizon <= 0:
            raise ValueError("belief horizon must be positive")
        if len(self.question) != 1:
            raise ValueError("a belief example must render exactly one question")


def episodes_to_rloo_dataset(
    groups: Sequence[Sequence[TrainingEpisode]],
) -> List[ActorExample]:
    """Convert complete rollout groups to trajectory-level RLOO examples."""

    examples: List[ActorExample] = []
    for group in groups:
        if len(group) < 2:
            raise ValueError("each RLOO group requires at least two episodes")
        group_ids = {episode.group_id for episode in group}
        if len(group_ids) != 1:
            raise ValueError("episodes in an RLOO group must share group_id")
        versions = {
            trace.model_version for episode in group for trace in episode.policy_traces
        }
        if len(versions) != 1:
            raise ValueError("an RLOO group must use one model version")
        returns = [float(episode.total_return) for episode in group]
        for index, episode in enumerate(group):
            if not episode.policy_traces:
                raise ValueError("RLOO episodes cannot be empty")
            baseline = sum(
                value
                for other_index, value in enumerate(returns)
                if other_index != index
            ) / (len(returns) - 1)
            advantage = (returns[index] - baseline) / len(episode.policy_traces)
            model_version = episode.policy_traces[0].model_version
            examples.extend(
                ActorExample(
                    policy_input=trace.policy_input,
                    selected_option=trace.selected_option,
                    old_log_probability=trace.log_probability,
                    advantage=advantage,
                    model_version=model_version,
                    group_id=episode.group_id,
                )
                for trace in episode.policy_traces
            )
    return examples


def episodes_to_belief_dataset(
    episodes: Sequence[TrainingEpisode],
    policy: Any,
    questions: Sequence[BeliefQuestion],
) -> List[BeliefExample]:
    """Render factual belief examples from future recorded transitions."""

    render = getattr(policy, "render", None)
    if not callable(render):
        raise TypeError("belief dataset conversion requires policy.render()")
    examples: List[BeliefExample] = []
    for training_episode in episodes:
        transitions = training_episode.episode.transitions
        for index, transition in enumerate(transitions):
            for belief in questions:
                future = transitions[index : index + belief.horizon]
                raw_target = belief.target(transition, future)
                rendered = tuple(
                    render(
                        observation=transition.observation,
                        info={
                            **transition.info,
                            "candidate_action": transition.action,
                        },
                        questions=belief.question,
                    )
                )
                if len(rendered) != 1 or not isinstance(rendered[0], PolicyInput):
                    raise TypeError(
                        "policy.render() must return one PolicyInput per belief"
                    )
                policy_input = rendered[0]
                if set(raw_target) != set(policy_input.option_ids):
                    raise ValueError(
                        "belief target labels must match rendered option_ids"
                    )
                target = tuple(
                    float(raw_target[option]) for option in policy_input.option_ids
                )
                _validate_distribution(target)
                examples.append(
                    BeliefExample(
                        policy_input=policy_input,
                        target=target,
                        question_name=belief.name,
                        episode_id=training_episode.episode.episode_id,
                    )
                )
    return examples


def _validate_distribution(target: Sequence[float]) -> None:
    if len(target) < 2:
        raise ValueError("belief targets require at least two options")
    if any(not math.isfinite(value) or value < 0 for value in target):
        raise ValueError("belief targets must be finite and non-negative")
    if not math.isclose(sum(target), 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("belief targets must sum to one")


__all__ = [
    "ActorExample",
    "BeliefExample",
    "BeliefQuestion",
    "episodes_to_belief_dataset",
    "episodes_to_rloo_dataset",
]
