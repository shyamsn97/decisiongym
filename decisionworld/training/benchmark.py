from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Dict, Mapping, Sequence

import numpy as np

from decisionworld.training.examples import (
    DecisionTrainingSpec,
    TextTrainingExample,
    build_text_examples,
)
from decisionworld.training.metrics import (
    DecisionMetrics,
    evaluate_probabilities,
    fit_temperature,
    softmax,
)
from decisionworld.training.records import DecisionRecord

Predictor = Callable[[TextTrainingExample], Sequence[Sequence[float]]]


@dataclass(frozen=True)
class BenchmarkResult:
    training_spec: str
    raw: DecisionMetrics
    calibrated: DecisionMetrics
    temperature: float
    rows: int
    decisions: int
    prompt_characters: int
    latency_seconds: float

    @property
    def decisions_per_second(self) -> float:
        return self.decisions / max(self.latency_seconds, 1e-12)


def benchmark_training_spec(
    records: Sequence[DecisionRecord],
    spec: DecisionTrainingSpec,
    predictor: Predictor,
) -> BenchmarkResult:
    logits = []
    targets = []
    rows = 0
    characters = 0
    started = perf_counter()
    for record in records:
        for row in build_text_examples(record, spec):
            output = predictor(row)
            if len(output) != len(row.targets):
                raise ValueError("predictor returned the wrong target count")
            rows += 1
            characters += len(row.text)
            for target, values in zip(row.targets, output):
                selected = np.asarray(values, dtype=np.float64)
                if selected.shape != (len(target.option_ids),):
                    raise ValueError("predictor returned the wrong option count")
                logits.append(selected)
                targets.append(target.probabilities)
    elapsed = perf_counter() - started
    if not logits:
        raise ValueError("benchmark requires at least one decision")
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    raw_probabilities = softmax(z)
    temperature = fit_temperature(z, y)
    calibrated_probabilities = softmax(z, temperature)
    return BenchmarkResult(
        training_spec=spec.name,
        raw=evaluate_probabilities(raw_probabilities, y),
        calibrated=evaluate_probabilities(calibrated_probabilities, y),
        temperature=temperature,
        rows=rows,
        decisions=len(logits),
        prompt_characters=characters,
        latency_seconds=elapsed,
    )


def compare_training_specs(
    records: Sequence[DecisionRecord],
    specs: Sequence[DecisionTrainingSpec],
    predictors: Mapping[str, Predictor],
) -> Mapping[str, BenchmarkResult]:
    return {
        spec.name: benchmark_training_spec(
            records,
            spec,
            predictors[spec.name],
        )
        for spec in specs
    }


def distribution_drift(
    baseline: Mapping[str, float],
    candidate: Mapping[str, float],
) -> float:
    """Total variation distance for order/interference checks."""

    if set(baseline) != set(candidate):
        raise ValueError("distributions must contain identical options")
    return 0.5 * sum(
        abs(float(baseline[key]) - float(candidate[key])) for key in baseline
    )


def summarize(
    results: Mapping[str, BenchmarkResult],
) -> Dict[str, Mapping[str, float]]:
    return {
        name: {
            "accuracy": result.calibrated.accuracy,
            "nll": result.calibrated.nll,
            "brier": result.calibrated.brier,
            "ece": result.calibrated.ece,
            "temperature": result.temperature,
            "rows": float(result.rows),
            "decisions": float(result.decisions),
            "prompt_characters": float(result.prompt_characters),
            "latency_seconds": result.latency_seconds,
            "decisions_per_second": result.decisions_per_second,
        }
        for name, result in results.items()
    }
