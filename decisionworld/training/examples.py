from __future__ import annotations

import json
import string
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Mapping, Sequence, Tuple

from decisionworld.training.records import DecisionRecord


class QuestionLayout(str, Enum):
    ONE_PER_EXAMPLE = "one_per_example"
    MULTIPLE_PER_EXAMPLE = "multiple_per_example"


class DecisionOutput(str, Enum):
    TOKEN_LOGITS = "token_logits"
    CLASSIFICATION_HEAD = "classification_head"


@dataclass(frozen=True)
class DecisionTrainingSpec:
    """The two choices that distinguish decision-training architectures."""

    name: str
    question_layout: QuestionLayout
    output: DecisionOutput


@dataclass(frozen=True)
class DecisionTarget:
    """One supervised question and its ordered target distribution."""

    question_id: str
    answer_labels: Tuple[str, ...]
    option_ids: Tuple[str, ...]
    probabilities: Tuple[float, ...]


@dataclass(frozen=True)
class TextTrainingExample:
    """Rendered model input with one or more answer positions."""

    text: str
    targets: Tuple[DecisionTarget, ...]
    answer_char_offsets: Tuple[int, ...]


@dataclass(frozen=True)
class TokenizedTrainingExample:
    """Tokenized model input and answer-token positions."""

    input_ids: Tuple[int, ...]
    answer_token_indices: Tuple[int, ...]
    targets: Tuple[DecisionTarget, ...]


SGLANG_NATIVE = DecisionTrainingSpec(
    "sglang_native",
    QuestionLayout.ONE_PER_EXAMPLE,
    DecisionOutput.TOKEN_LOGITS,
)
DECIDER = DecisionTrainingSpec(
    "decider",
    QuestionLayout.MULTIPLE_PER_EXAMPLE,
    DecisionOutput.TOKEN_LOGITS,
)
INDEPENDENT_HEAD = DecisionTrainingSpec(
    "independent_head",
    QuestionLayout.ONE_PER_EXAMPLE,
    DecisionOutput.CLASSIFICATION_HEAD,
)
PACKED_HEAD = DecisionTrainingSpec(
    "packed_head",
    QuestionLayout.MULTIPLE_PER_EXAMPLE,
    DecisionOutput.CLASSIFICATION_HEAD,
)
TRAINING_SPECS = {
    item.name: item
    for item in (
        SGLANG_NATIVE,
        DECIDER,
        INDEPENDENT_HEAD,
        PACKED_HEAD,
    )
}


def answer_labels(count: int) -> Tuple[str, ...]:
    if not 2 <= count <= 255:
        raise ValueError("option count must be between 2 and 255")
    names = list(string.ascii_uppercase)
    names.extend(
        left + right
        for left in string.ascii_uppercase
        for right in string.ascii_uppercase
    )
    return tuple(names[:count])


def decision_target(record: DecisionRecord, question_id: str) -> DecisionTarget:
    question = record.questions[question_id]
    criteria = question.get("criteria")
    if isinstance(criteria, Mapping):
        options = tuple(str(key) for key in criteria)
    elif isinstance(criteria, Sequence) and not isinstance(criteria, str):
        options = tuple(str(index) for index in range(len(criteria)))
    else:
        raise ValueError(f"question {question_id!r} has invalid criteria")
    target = record.targets[question_id]
    if set(options) != set(target):
        raise ValueError(f"question {question_id!r} options and target labels differ")
    return DecisionTarget(
        question_id=question_id,
        answer_labels=answer_labels(len(options)),
        option_ids=options,
        probabilities=tuple(float(target[option]) for option in options),
    )


def _question_text(
    record: DecisionRecord,
    target: DecisionTarget,
    index: int,
    *,
    multiple: bool,
) -> str:
    question = record.questions[target.question_id]
    criteria = question["criteria"]
    descriptions: Dict[str, object]
    if isinstance(criteria, Mapping):
        descriptions = {str(key): value for key, value in criteria.items()}
    else:
        descriptions = {str(position): value for position, value in enumerate(criteria)}
    number = f" {index + 1}" if multiple else ""
    lines = [
        f"Question{number}: {question.get('instructions', '')}",
        "Options:",
    ]
    lines.extend(
        f"({label}) {option}"
        + (
            ""
            if descriptions[option] in (None, "")
            else f": {json.dumps(descriptions[option], ensure_ascii=False)}"
        )
        for label, option in zip(target.answer_labels, target.option_ids)
    )
    lines.append(f"Answer{number}: (")
    return "\n".join(lines)


def build_text_examples(
    record: DecisionRecord,
    spec: DecisionTrainingSpec,
) -> Tuple[TextTrainingExample, ...]:
    """Render caller-owned benchmark inputs.

    Native SGLang inputs are deliberately excluded: SGLang itself returns their
    exact token IDs through ``SGLangTrainingCompiler``.
    """

    if spec is SGLANG_NATIVE:
        raise ValueError(
            "sglang_native must be compiled by SGLangTrainingCompiler so the "
            "server supplies the exact prompt token IDs"
        )
    state = json.dumps(
        record.state,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    targets = tuple(
        decision_target(record, question_id) for question_id in record.questions
    )
    if spec.question_layout is QuestionLayout.ONE_PER_EXAMPLE:
        examples = []
        for target in targets:
            text = (
                "Context:\n"
                + state
                + "\n\n"
                + _question_text(record, target, 0, multiple=False)
            )
            examples.append(
                TextTrainingExample(
                    text=text,
                    targets=(target,),
                    answer_char_offsets=(len(text),),
                )
            )
        return tuple(examples)
    text = "Context:\n" + state
    offsets: List[int] = []
    for index, target in enumerate(targets):
        text += "\n\n" + _question_text(
            record, target, index, multiple=len(targets) > 1
        )
        offsets.append(len(text))
    return (
        TextTrainingExample(
            text=text,
            targets=targets,
            answer_char_offsets=tuple(offsets),
        ),
    )


def tokenize_example(
    tokenizer: object, example: TextTrainingExample
) -> TokenizedTrainingExample:
    encoded = tokenizer(
        example.text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    input_ids = tuple(int(value) for value in encoded["input_ids"])
    offsets = tuple(tuple(value) for value in encoded["offset_mapping"])
    token_indices = []
    for boundary in example.answer_char_offsets:
        candidates = [
            index for index, (_, end) in enumerate(offsets) if int(end) <= boundary
        ]
        if not candidates:
            raise ValueError("answer boundary did not map to a token")
        token_indices.append(candidates[-1])
    return TokenizedTrainingExample(
        input_ids,
        tuple(token_indices),
        example.targets,
    )


def answer_token_ids(
    tokenizer: object,
    example: TextTrainingExample,
) -> Tuple[Tuple[int, ...], ...]:
    output = []
    for boundary, target in zip(example.answer_char_offsets, example.targets):
        prefix = example.text[:boundary]
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        ids = []
        for label in target.answer_labels:
            complete = tokenizer.encode(prefix + label, add_special_tokens=False)
            if len(complete) != len(prefix_ids) + 1 or complete[:-1] != prefix_ids:
                raise ValueError(
                    f"label {label!r} is not one token at its answer boundary"
                )
            ids.append(int(complete[-1]))
        if len(set(ids)) != len(ids):
            raise ValueError("answer labels must map to distinct token IDs")
        output.append(tuple(ids))
    return tuple(output)
