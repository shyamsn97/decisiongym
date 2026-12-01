from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    values = np.asarray(logits, dtype=np.float64) / temperature
    values -= values.max(axis=-1, keepdims=True)
    result = np.exp(values)
    return result / result.sum(axis=-1, keepdims=True)


@dataclass(frozen=True)
class DecisionMetrics:
    accuracy: float
    nll: float
    brier: float
    ece: float
    count: int


def evaluate_probabilities(
    probabilities: Sequence[Sequence[float]],
    targets: Sequence[Sequence[float]],
    *,
    bins: int = 10,
) -> DecisionMetrics:
    """Compute accuracy, NLL, Brier score, and ECE for predicted probabilities."""

    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if p.shape != y.shape or p.ndim != 2 or len(p) == 0:
        raise ValueError("probabilities and targets need equal non-empty 2D shapes")
    p = p / p.sum(axis=1, keepdims=True)
    y = y / y.sum(axis=1, keepdims=True)
    expected = np.argmax(y, axis=1)
    predicted = np.argmax(p, axis=1)
    accuracy = float(np.mean(predicted == expected))
    nll = float(-np.mean(np.sum(y * np.log(np.clip(p, 1e-12, 1.0)), axis=1)))
    brier = float(np.mean(np.sum((p - y) ** 2, axis=1)))
    confidence = np.max(p, axis=1)
    correct = (predicted == expected).astype(np.float64)
    ece = 0.0
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    for index in range(bins):
        selected = (confidence > boundaries[index]) & (
            confidence <= boundaries[index + 1]
        )
        if index == 0:
            selected |= confidence == 0
        if selected.any():
            ece += float(selected.mean()) * abs(
                float(confidence[selected].mean()) - float(correct[selected].mean())
            )
    return DecisionMetrics(accuracy, nll, brier, ece, len(p))


def fit_temperature(
    logits: Iterable[Sequence[float]],
    targets: Iterable[Sequence[float]],
    *,
    minimum: float = 0.05,
    maximum: float = 10.0,
    steps: int = 300,
) -> float:
    """Fit one scalar temperature by deterministic log-space grid search."""

    z = np.asarray(list(logits), dtype=np.float64)
    y = np.asarray(list(targets), dtype=np.float64)
    if z.shape != y.shape or z.ndim != 2 or len(z) == 0:
        raise ValueError("logits and targets need equal non-empty 2D shapes")
    candidates = np.exp(np.linspace(math.log(minimum), math.log(maximum), steps))
    losses = []
    for temperature in candidates:
        p = softmax(z, float(temperature))
        losses.append(-np.mean(np.sum(y * np.log(np.clip(p, 1e-12, 1.0)), axis=1)))
    return float(candidates[int(np.argmin(losses))])


__all__ = ["DecisionMetrics", "evaluate_probabilities", "fit_temperature", "softmax"]
