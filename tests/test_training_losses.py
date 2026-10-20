import pytest

torch = pytest.importorskip("torch")

from decisionworld.training.losses import (  # noqa: E402
    brier_loss,
    categorical_entropy,
    clipped_policy_loss,
    forward_kl_loss,
    rloo_loss,
)


def test_rloo_loss_reinforces_positive_and_suppresses_negative_advantages():
    logits = torch.zeros((2, 2), requires_grad=True)
    loss = rloo_loss(
        logits,
        torch.tensor([0, 1]),
        torch.tensor([1.0, -1.0]),
    )
    loss.backward()

    assert logits.grad[0, 0] < 0
    assert logits.grad[1, 1] > 0


def test_clipped_policy_loss_caps_probability_increase():
    logits = torch.zeros((1, 2), requires_grad=True)

    loss = clipped_policy_loss(
        logits,
        torch.tensor([0]),
        torch.tensor([torch.log(torch.tensor(0.25))]),
        torch.tensor([1.0]),
        clip_ratio=0.2,
    )

    assert loss.item() == pytest.approx(-1.2)


def test_categorical_entropy_is_log_option_count_for_uniform_logits():
    logits = torch.zeros((2, 4))

    entropy = categorical_entropy(logits)

    assert entropy.item() == pytest.approx(torch.log(torch.tensor(4.0)).item())


def test_brier_loss_is_zero_at_soft_target():
    targets = torch.tensor([[0.25, 0.75], [0.6, 0.4]])
    logits = targets.log().requires_grad_()

    loss = brier_loss(logits, targets)

    assert loss.item() == pytest.approx(0.0, abs=1e-12)


def test_forward_kl_is_zero_for_identical_distributions():
    logits = torch.tensor([[0.2, -0.1], [1.0, 0.0]], requires_grad=True)

    loss = forward_kl_loss(logits, logits.detach().clone())

    assert loss.item() == pytest.approx(0.0, abs=1e-7)
