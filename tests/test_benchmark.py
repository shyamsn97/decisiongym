import numpy as np
import pytest

from decisionworld.training import (
    DECIDER,
    INDEPENDENT_HEAD,
    DecisionRecord,
    benchmark_training_spec,
    compare_training_specs,
    distribution_drift,
)


def record():
    return DecisionRecord(
        domain="maze",
        role="play",
        run_id="r",
        episode_id="e",
        level_id="l",
        group_id="g",
        state={"position": [1, 1]},
        questions={
            "action": {
                "type": "choice",
                "instructions": "Move",
                "criteria": {"left": None, "right": None},
            }
        },
        targets={"action": {"left": 0.9, "right": 0.1}},
    )


def oracle_predictor(row):
    return [np.log(np.asarray(target.probabilities) + 1e-6) for target in row.targets]


def test_benchmark_runs_same_records_across_training_specs():
    results = compare_training_specs(
        [record()],
        [INDEPENDENT_HEAD, DECIDER],
        {"independent_head": oracle_predictor, "decider": oracle_predictor},
    )
    assert results["independent_head"].calibrated.accuracy == 1.0
    assert results["decider"].decisions == 1


def test_benchmark_rejects_wrong_predictor_shape():
    def invalid(row):
        return [[1.0]]

    try:
        benchmark_training_spec([record()], INDEPENDENT_HEAD, invalid)
    except ValueError as error:
        assert "option count" in str(error)
    else:
        raise AssertionError("invalid predictor shape was accepted")


def test_distribution_drift_measures_invariance():
    assert distribution_drift(
        {"a": 0.5, "b": 0.5},
        {"a": 0.4, "b": 0.6},
    ) == pytest.approx(0.1)
