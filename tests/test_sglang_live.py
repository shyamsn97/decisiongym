import asyncio
import os

import pytest

from decisionworld.decision import SystemOneRequest
from decisionworld.decision.sglang import SGLangHeadEngine, SGLangNativeEngine
from decisionworld.training import DecisionRecord, SGLangTrainingCompiler

SGLANG_URL = os.environ.get("DECISIONWORLD_TEST_SGLANG_URL")
MODEL = os.environ.get("DECISIONWORLD_TEST_MODEL")
HEAD_URL = os.environ.get("DECISIONWORLD_TEST_SGLANG_HEAD_URL")
HEAD_MODEL = os.environ.get("DECISIONWORLD_TEST_HEAD_MODEL")


@pytest.mark.skipif(
    not SGLANG_URL or not MODEL,
    reason=(
        "set DECISIONWORLD_TEST_SGLANG_URL and DECISIONWORLD_TEST_MODEL "
        "to run the live SGLang smoke test"
    ),
)
def test_live_sglang_native_choice():
    engine = SGLangNativeEngine(SGLANG_URL, models=(MODEL,))
    request = SystemOneRequest.from_dict(
        {
            "model": MODEL,
            "state": "The road ahead is clear.",
            "questions": {
                "action": {
                    "type": "choice",
                    "instructions": "Choose the safer action.",
                    "criteria": {
                        "right": "Move forward on the clear road.",
                        "stop": "Stop despite no visible obstacle.",
                    },
                }
            },
        }
    )

    result = asyncio.run(engine.decide(request))

    assert result.answers["action"].value in {"right", "stop"}
    assert result.input_tokens > 0
    assert result.to_dict()["usage"]["output_tokens"] == 0


@pytest.mark.skipif(
    not SGLANG_URL or not MODEL,
    reason="set DECISIONWORLD_TEST_SGLANG_URL and DECISIONWORLD_TEST_MODEL",
)
def test_live_training_compiler_gets_server_owned_ids():
    record = DecisionRecord(
        domain="smoke",
        role="play",
        run_id="r",
        episode_id="e",
        level_id="l",
        group_id="g",
        state="The road ahead is clear.",
        questions={
            "action": {
                "type": "choice",
                "instructions": "Choose.",
                "criteria": {"go": "Move forward", "stop": "Wait"},
            }
        },
        targets={"action": {"go": 1.0, "stop": 0.0}},
    )
    rows = asyncio.run(SGLangTrainingCompiler(SGLANG_URL, model=MODEL).compile(record))
    assert rows[0].prompt_format_version == 1
    assert len(rows[0].tokenized.input_ids) > 0
    assert len(rows[0].label_token_ids) == 2


@pytest.mark.skipif(
    not HEAD_URL or not HEAD_MODEL,
    reason="set DECISIONWORLD_TEST_SGLANG_HEAD_URL and DECISIONWORLD_TEST_HEAD_MODEL",
)
def test_live_sglang_sequence_classification_head():
    payload = {
        "model": HEAD_MODEL,
        "state": {"position": [1, 2]},
        "questions": {
            "action": {
                "type": "choice",
                "instructions": "Choose.",
                "criteria": {"left": None, "right": None},
            }
        },
    }
    result = asyncio.run(
        SGLangHeadEngine(HEAD_URL, models=(HEAD_MODEL,)).decide(
            SystemOneRequest.from_dict(payload)
        )
    )
    assert result.answers["action"].value in {"left", "right"}
