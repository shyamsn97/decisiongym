import pytest

torch = pytest.importorskip("torch")

from decisionworld.training.examples import DecisionOutput  # noqa: E402
from decisionworld.training.model import (  # noqa: E402
    DecisionProjection,
    decision_loss,
    export_sequence_classifier,
)


@pytest.mark.parametrize("output", list(DecisionOutput))
def test_each_output_supports_a_training_step(output):
    hidden = torch.randn(6, 8, requires_grad=True)
    option_counts = torch.tensor([2, 3, 2, 3, 2, 3])
    kwargs = {}
    lm_head = None
    parameters = [hidden]
    if output is DecisionOutput.TOKEN_LOGITS:
        kwargs["label_token_ids"] = [0, 1, 2, 3]
        lm_head = torch.randn(10, 8, requires_grad=True)
        parameters.append(lm_head)
    model = DecisionProjection(
        8,
        output=output,
        max_options=4,
        **kwargs,
    )
    parameters.extend(model.parameters())
    logits = model(
        hidden,
        option_counts,
        lm_head_weight=lm_head,
    )
    targets = torch.tensor([0, 1, 0, 2, 1, 2])
    loss = decision_loss(logits, targets)
    optimizer = torch.optim.SGD(parameters, lr=0.01)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert torch.isneginf(logits[0, 2])


def test_sequence_classifier_export_sets_sglang_label_metadata(tmp_path):
    class Config:
        pass

    class Score:
        out_features = 3

    class Model:
        config = Config()
        score = Score()

        def save_pretrained(self, path):
            self.saved_to = path

    model = Model()
    destination = export_sequence_classifier(
        model,
        tmp_path / "checkpoint",
        labels=("left", "right", "jump"),
        metadata={"prompt": "head_score_v1"},
    )

    assert model.saved_to == destination
    assert model.config.id2label == {0: "left", 1: "right", 2: "jump"}
    assert model.config.decisionworld_decision_head["format"] == (
        "sequence_classification_v1"
    )
