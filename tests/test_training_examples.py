import numpy as np

from decisionworld.training import (
    DECIDER,
    INDEPENDENT_HEAD,
    TRAINING_SPECS,
    DecisionRecord,
    build_text_examples,
    evaluate_probabilities,
    fit_temperature,
    softmax,
)


def record():
    question = {
        "type": "choice",
        "instructions": "Choose",
        "criteria": {"left": None, "right": None},
    }
    return DecisionRecord(
        domain="maze",
        role="play",
        run_id="r",
        episode_id="e",
        level_id="l",
        group_id="g",
        state={"x": 1},
        questions={"move": question, "backup": question},
        targets={
            "move": {"left": 0.8, "right": 0.2},
            "backup": {"left": 0.1, "right": 0.9},
        },
    )


def test_training_specs_have_descriptive_architecture_fields():
    assert set(TRAINING_SPECS) == {
        "sglang_native",
        "decider",
        "independent_head",
        "packed_head",
    }


def test_one_question_and_multi_question_examples_keep_targets():
    independent = build_text_examples(record(), INDEPENDENT_HEAD)
    packed = build_text_examples(record(), DECIDER)
    assert len(independent) == 2
    assert len(packed) == 1
    assert len(packed[0].targets) == 2
    assert [target.probabilities for target in packed[0].targets] == [
        independent[0].targets[0].probabilities,
        independent[1].targets[0].probabilities,
    ]
    assert len(packed[0].answer_char_offsets) == 2


def test_metrics_and_temperature_are_shared():
    logits = np.array([[3.0, 0.0], [0.0, 3.0]])
    targets = np.array([[1.0, 0.0], [0.0, 1.0]])
    temperature = fit_temperature(logits, targets)
    probabilities = softmax(logits, temperature)
    metrics = evaluate_probabilities(probabilities, targets)
    assert metrics.accuracy == 1.0
    assert metrics.nll < 0.1
