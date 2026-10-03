from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from decisionworld.decision.sglang import SGLangError, _request_json
from decisionworld.training.examples import DecisionTarget, TokenizedTrainingExample
from decisionworld.training.records import DecisionRecord

PROMPT_FORMAT_VERSION = 1


@dataclass(frozen=True)
class SGLangTrainingRow:
    """Exact tokenized training row returned by SGLang's decision renderer."""

    tokenized: TokenizedTrainingExample
    label_token_ids: Tuple[int, ...]
    model: str
    prompt_format_version: int
    question_id: str

    def to_dict(self) -> Dict[str, Any]:
        target = self.tokenized.targets[0]
        return {
            "input_ids": list(self.tokenized.input_ids),
            "answer_token_index": self.tokenized.answer_token_indices[0],
            "label_token_ids": list(self.label_token_ids),
            "model": self.model,
            "prompt_format_version": self.prompt_format_version,
            "question_id": self.question_id,
            "answer_labels": list(target.answer_labels),
            "option_ids": list(target.option_ids),
            "probabilities": list(target.probabilities),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SGLangTrainingRow":
        target = DecisionTarget(
            question_id=str(value["question_id"]),
            answer_labels=tuple(str(item) for item in value["answer_labels"]),
            option_ids=tuple(str(item) for item in value["option_ids"]),
            probabilities=tuple(float(item) for item in value["probabilities"]),
        )
        tokenized = TokenizedTrainingExample(
            input_ids=tuple(int(item) for item in value["input_ids"]),
            answer_token_indices=(int(value["answer_token_index"]),),
            targets=(target,),
        )
        return cls(
            tokenized=tokenized,
            label_token_ids=tuple(int(item) for item in value["label_token_ids"]),
            model=str(value["model"]),
            prompt_format_version=int(value["prompt_format_version"]),
            question_id=target.question_id,
        )


class SGLangTrainingCompiler:
    """Ask SGLang itself for the prompt and label IDs used at inference."""

    def __init__(
        self,
        base_url: str,
        *,
        model: str,
        prompt_format_version: int = PROMPT_FORMAT_VERSION,
        timeout: float = 60.0,
        chat_template_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.prompt_format_version = prompt_format_version
        self.timeout = timeout
        self.chat_template_kwargs = dict(chat_template_kwargs or {})

    async def compile(self, record: DecisionRecord) -> Tuple[SGLangTrainingRow, ...]:
        payload, slots = decision_request(record, model=self.model)
        payload.update(
            {
                "prompt_format_version": self.prompt_format_version,
                "return_prompt_token_ids": True,
                "chat_template_kwargs": self.chat_template_kwargs,
            }
        )
        data = await asyncio.get_running_loop().run_in_executor(
            None,
            partial(
                _request_json,
                self.base_url,
                "/v1/decisions",
                payload,
                timeout=self.timeout,
            ),
        )
        version = data.get("prompt_format_version")
        if version != self.prompt_format_version:
            raise SGLangError(
                f"SGLang returned prompt format {version!r}; "
                f"expected {self.prompt_format_version}"
            )
        answers = data.get("answers")
        if not isinstance(answers, Mapping):
            raise SGLangError("SGLang returned no decision answers")
        rows = []
        for slot in slots:
            answer = answers.get(slot.question_id)
            if not isinstance(answer, Mapping):
                raise SGLangError(f"SGLang returned no answer for {slot.question_id!r}")
            prompt_ids = answer.get("prompt_token_ids")
            label_ids = answer.get("label_token_ids")
            if (
                not isinstance(prompt_ids, list)
                or not prompt_ids
                or not isinstance(label_ids, list)
                or len(label_ids) != len(slot.answer_labels)
            ):
                raise SGLangError("SGLang omitted exact prompt or label token IDs")
            rows.append(
                SGLangTrainingRow(
                    tokenized=TokenizedTrainingExample(
                        input_ids=tuple(int(item) for item in prompt_ids),
                        answer_token_indices=(len(prompt_ids) - 1,),
                        targets=(slot,),
                    ),
                    label_token_ids=tuple(int(item) for item in label_ids),
                    model=str(data.get("model", self.model)),
                    prompt_format_version=int(version),
                    question_id=slot.question_id,
                )
            )
        return tuple(rows)

    async def compile_many(
        self, records: Sequence[DecisionRecord]
    ) -> Tuple[SGLangTrainingRow, ...]:
        rows: List[SGLangTrainingRow] = []
        for record in records:
            rows.extend(await self.compile(record))
        return tuple(rows)


def decision_request(
    record: DecisionRecord,
    *,
    model: str,
) -> Tuple[Dict[str, Any], Tuple[DecisionTarget, ...]]:
    questions = []
    slots = []
    for question_id, question in record.questions.items():
        question_type = str(question.get("type"))
        instructions = question.get("instructions")
        target = record.targets[question_id]
        if question_type == "choice":
            criteria = question.get("criteria")
            if not isinstance(criteria, Mapping) or not 2 <= len(criteria) <= 26:
                raise ValueError("native SGLang choice training requires 2–26 options")
            option_ids = tuple(str(name) for name in criteria)
            native = {
                "id": question_id,
                "type": "choice",
                "question": instructions,
                "options": [
                    {"name": str(name), "description": description}
                    for name, description in criteria.items()
                ],
            }
            labels = tuple(chr(ord("A") + index) for index in range(len(option_ids)))
        elif question_type == "score":
            criteria = question.get("criteria")
            if (
                not isinstance(criteria, Sequence)
                or isinstance(criteria, (str, bytes))
                or not 2 <= len(criteria) <= 10
            ):
                raise ValueError("native SGLang score training requires 2–10 levels")
            option_ids = tuple(str(index) for index in range(len(criteria)))
            native = {
                "id": question_id,
                "type": "score",
                "question": instructions,
                "levels": list(criteria),
            }
            labels = option_ids
        elif question_type == "noul":
            criteria = question.get("criteria") or {}
            option_ids = ("yes", "no")
            native = {
                "id": question_id,
                "type": "yes_no",
                "question": instructions,
                "yes": criteria.get("true"),
                "no": criteria.get("false"),
            }
            labels = option_ids
        else:
            raise ValueError(f"unsupported native decision type {question_type!r}")
        if set(option_ids) != set(target):
            raise ValueError(
                f"target labels for {question_id!r} do not match its options"
            )
        slots.append(
            DecisionTarget(
                question_id=question_id,
                answer_labels=labels,
                option_ids=option_ids,
                probabilities=tuple(float(target[name]) for name in option_ids),
            )
        )
        questions.append(native)
    return (
        {
            "model": model,
            "input": record.state,
            "questions": questions,
        },
        tuple(slots),
    )


def write_sglang_rows(
    path: Union[str, Path], rows: Iterable[SGLangTrainingRow]
) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row.to_dict(), ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )


def read_sglang_rows(path: Union[str, Path]) -> Tuple[SGLangTrainingRow, ...]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(SGLangTrainingRow.from_dict(json.loads(line)))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"invalid SGLang training row on line {line_number}"
                ) from error
    return tuple(rows)
