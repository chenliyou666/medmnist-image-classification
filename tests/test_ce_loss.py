import torch

from src.losses.ce_loss import cross_entropy_loss


def test_ce_runs_and_scalar():
    logits = torch.tensor(
        [[2.0, 1.0, 0.0], [0.1, 3.0, 0.2]],
        requires_grad=True,
    )
    targets = torch.tensor([0, 1])

    loss = cross_entropy_loss(logits, targets)

    assert loss.ndim == 0
    assert loss.requires_grad


def test_ce_binary_runs_and_scalar():
    logits = torch.tensor(
        [[2.0, 0.0], [0.5, 1.5]],
        requires_grad=True,
    )
    targets = torch.tensor([0, 1])

    loss = cross_entropy_loss(logits, targets)

    assert loss.ndim == 0
    assert loss.requires_grad
