from decisionworld.training import (
    DecisionRecord,
    Outcome,
    attribute_outcomes,
    decision_record_from_transition,
    read_jsonl,
    split_by_group,
    write_jsonl,
)
from decisionworld.trajectories import TransitionRecord
from decisionworld.wrappers import ActionSpec, DecisionSpec


def make_record(group_id="group-a", role="play"):
    return DecisionRecord(
        domain="maze",
        role=role,
        run_id="run",
        episode_id="episode",
        level_id="level",
        group_id=group_id,
        state={"position": [0, 0]},
        questions={
            "action": {
                "type": "choice",
                "instructions": "Move",
                "criteria": {"up": None, "right": None},
            }
        },
        targets={"action": {"up": 1, "right": 3}},
    )


def test_record_normalizes_targets_and_round_trips(tmp_path):
    record = make_record()
    assert record.targets["action"] == {"up": 0.25, "right": 0.75}
    path = tmp_path / "records.jsonl"
    write_jsonl(path, [record])
    assert read_jsonl(path) == [record]


def test_split_keeps_groups_together():
    records = [
        make_record("same"),
        make_record("same", role="edit"),
        make_record("different"),
    ]
    splits = split_by_group(records)
    locations = [
        name
        for name, values in splits.items()
        if records[0] in values or records[1] in values
    ]
    assert len(set(locations)) == 1


def test_outcome_is_linked_to_play_and_edit_records():
    records = [make_record(role="play"), make_record(role="edit")]
    attributed = attribute_outcomes(
        records,
        [Outcome("run", "episode", "level", 4.5, True)],
    )
    assert all(
        record.metadata["outcome"]["total_return"] == 4.5 for record in attributed
    )


def test_generic_transition_converts_to_supervised_decision_record():
    transition = TransitionRecord(
        env_id="CartPole-v1",
        run_id="run",
        episode_id="episode",
        step=3,
        observation=[0.0, 0.1, 0.2, 0.3],
        action=1,
        reward=1.0,
        next_observation=[0.1, 0.2, 0.3, 0.4],
        terminated=False,
        truncated=False,
    )
    spec = DecisionSpec(
        "Balance the pole.",
        {
            "left": ActionSpec(0, "Push left"),
            "right": ActionSpec(1, "Push right"),
        },
    )

    record = decision_record_from_transition(
        transition,
        spec,
        {"left": 0.1, "right": 0.9},
    )

    assert record.domain == "CartPole-v1"
    assert record.role == "control"
    assert record.metadata["step"] == 3
