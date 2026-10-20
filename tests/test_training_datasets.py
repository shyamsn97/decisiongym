from decisionworld.policy import PolicyInput, PolicyTrace
from decisionworld.training.datasets import (
    BeliefQuestion,
    episodes_to_belief_dataset,
    episodes_to_rloo_dataset,
)
from decisionworld.trajectories import TrainingEpisode
from decisionworld.wrappers import RecordedEpisode, RecordedTransition


def policy_input():
    return PolicyInput(
        input_ids=(1, 2),
        answer_token_index=1,
        label_token_ids=(3, 4),
        option_ids=("yes", "no"),
    )


def trace(selected=0, version="model-1"):
    return PolicyTrace(
        policy_input=policy_input(),
        selected_option=selected,
        log_probability=-0.5,
        probabilities=(0.6, 0.4),
        model_version=version,
    )


def transition(step, reward, *, terminated=False):
    return RecordedTransition(
        observation={"step": step},
        info={"before": step},
        action=step % 2,
        reward=reward,
        next_observation={"step": step + 1},
        next_info={"after": step + 1},
        terminated=terminated,
        truncated=False,
    )


def episode(group_id, rewards):
    transitions = tuple(
        transition(index, reward, terminated=index == len(rewards) - 1)
        for index, reward in enumerate(rewards)
    )
    recorded = RecordedEpisode(
        episode_id=f"episode-{rewards}",
        transitions=transitions,
        total_return=sum(rewards),
        length=len(transitions),
    )
    return TrainingEpisode(
        group_id=group_id,
        episode=recorded,
        policy_traces=tuple(trace(index % 2) for index in range(len(transitions))),
    )


def test_rloo_dataset_uses_leave_one_out_return_and_length_normalization():
    examples = episodes_to_rloo_dataset(
        [[episode("group", [5.0, 5.0]), episode("group", [4.0])]]
    )

    assert [item.advantage for item in examples] == [3.0, 3.0, -6.0]
    assert [item.selected_option for item in examples] == [0, 1, 0]
    assert [item.old_log_probability for item in examples] == [-0.5, -0.5, -0.5]
    assert {item.group_id for item in examples} == {"group"}


def test_belief_dataset_uses_policy_renderer_and_future_horizon():
    class RenderPolicy:
        def __init__(self):
            self.calls = []

        def render(self, *, observation, info, questions):
            self.calls.append((observation, info, questions))
            return (policy_input(),)

    policy = RenderPolicy()
    question = BeliefQuestion(
        name="terminates",
        horizon=2,
        question={"terminates": {"type": "noul", "instructions": "Done?"}},
        target=lambda current, future: {
            "yes": float(any(item.terminated for item in future)),
            "no": float(not any(item.terminated for item in future)),
        },
    )

    examples = episodes_to_belief_dataset(
        [episode("group", [1.0, 1.0])],
        policy,
        [question],
    )

    assert [item.target for item in examples] == [(1.0, 0.0), (1.0, 0.0)]
    assert policy.calls[0][1]["candidate_action"] == 0
    assert all(item.question_name == "terminates" for item in examples)
