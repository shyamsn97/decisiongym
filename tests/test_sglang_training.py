import asyncio

import pytest

import decisionworld.training.sglang as module
from decisionworld.training.records import DecisionRecord
from decisionworld.training.sglang import (
    SGLangTrainingCompiler,
    decision_request,
    read_sglang_rows,
    write_sglang_rows,
)


def record():
    return DecisionRecord(
        domain="maze",
        role="play",
        run_id="run",
        episode_id="episode",
        level_id="level",
        group_id="group",
        state={"player": {"x": 1}},
        questions={
            "move": {
                "type": "choice",
                "instructions": "Choose a move.",
                "criteria": {"left": None, "right": "Move right"},
            }
        },
        targets={"move": {"left": 0.25, "right": 0.75}},
    )


def response(version=1):
    return {
        "model": "game-model",
        "prompt_format_version": version,
        "answers": {
            "move": {
                "prompt_token_ids": [10, 11, 12],
                "label_token_ids": [65, 66],
            }
        },
    }


def test_request_matches_native_decisions_schema():
    payload, targets = decision_request(record(), model="game-model")
    assert payload["input"] == {"player": {"x": 1}}
    assert payload["questions"][0]["options"][1] == {
        "name": "right",
        "description": "Move right",
    }
    assert targets[0].answer_labels == ("A", "B")


def test_compiler_uses_server_owned_exact_token_ids(monkeypatch):
    captured = {}

    def fake_request(base_url, path, payload, timeout):
        captured.update(payload)
        return response()

    monkeypatch.setattr(module, "_request_json", fake_request)
    rows = asyncio.run(
        SGLangTrainingCompiler("http://sglang.test", model="game-model").compile(
            record()
        )
    )

    assert captured["return_prompt_token_ids"] is True
    assert captured["prompt_format_version"] == 1
    assert rows[0].tokenized.input_ids == (10, 11, 12)
    assert rows[0].tokenized.answer_token_indices == (2,)
    assert rows[0].label_token_ids == (65, 66)


def test_compiler_refuses_prompt_version_drift(monkeypatch):
    monkeypatch.setattr(
        module, "_request_json", lambda *args, **kwargs: response(version=2)
    )
    with pytest.raises(Exception, match="expected 1"):
        asyncio.run(
            SGLangTrainingCompiler("http://sglang.test", model="game-model").compile(
                record()
            )
        )


def test_exact_rows_round_trip_jsonl(monkeypatch, tmp_path):
    monkeypatch.setattr(module, "_request_json", lambda *args, **kwargs: response())
    rows = asyncio.run(
        SGLangTrainingCompiler("http://sglang.test", model="game-model").compile(
            record()
        )
    )
    path = tmp_path / "rows.jsonl"
    write_sglang_rows(path, rows)
    assert read_sglang_rows(path) == rows
