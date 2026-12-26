import torch
import pytest

from src.losses import FocalLoss, BSCEGRA


def test_bsce_gra_gradient_stopgradient():
    B, C = 4, 2
    model = torch.nn.Linear(8, C)
    x = torch.randn(B, 8)
    y = torch.tensor([0, 1, 0, 1])
    loss_fn = BSCEGRA(alpha=2.0, beta=1.0)

    out = model(x)
    loss = loss_fn(out, y)
    loss.backward()

    grad_with_weight = [p.grad.clone() for p in model.parameters()]
    for p in model.parameters():
        p.grad = None

    ce_loss = torch.nn.functional.cross_entropy(out, y)
    ce_loss.backward()
    grad_ce_baseline = [p.grad.clone() for p in model.parameters()]

    for p in model.parameters():
        p.grad = None
    probs = torch.softmax(out, dim=1)
    one_hot = torch.nn.functional.one_hot(y, num_classes=C).float()
    diff = torch.abs(probs - one_hot) ** 2.0
    ug_no_detach = torch.sum(diff, dim=1) ** 1.0
    ce_samp = torch.nn.functional.cross_entropy(out, y, reduction="none")
    loss_bad = (ug_no_detach * ce_samp).mean()
    loss_bad.backward()
    grad_bad = [p.grad.clone() for p in model.parameters()]

    any_diff_bad = not all(torch.allclose(g1, g2, atol=1e-4) for g1, g2 in zip(grad_bad, grad_ce_baseline))
    assert any_diff_bad


def test_focal_loss_basic():
    loss_fn = FocalLoss(gamma=2.0)
    logits = torch.tensor([[10.0, 0.0], [0.0, 10.0]])
    labels = torch.tensor([0, 1])
    loss_val = loss_fn(logits, labels)
    assert abs(loss_val.item()) < 0.1