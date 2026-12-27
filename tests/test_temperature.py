import pytest
import torch

from src.evaluation.metrics import calculate_nll
from src.evaluation.temperature import apply_temperature, fit_temperature


def test_apply_temperature_scales_logits():
    logits = torch.tensor([[2.0, -2.0], [1.0, 3.0]])
    scaled = apply_temperature(logits, 2.0)
    assert torch.allclose(scaled, logits / 2.0)


def test_apply_temperature_rejects_nonpositive():
    logits = torch.tensor([[2.0, -2.0]])
    with pytest.raises(ValueError):
        apply_temperature(logits, 0.0)
    with pytest.raises(ValueError):
        apply_temperature(logits, -1.0)


def test_fit_temperature_overconfident_wrong_labels():
    logits = torch.tensor([[5.0, -5.0], [-5.0, 5.0]])
    labels = torch.tensor([1, 0])
    temperature = fit_temperature(logits, labels)

    assert temperature > 1.0
    assert calculate_nll(logits / temperature, labels) < calculate_nll(logits, labels)


def test_fit_temperature_underconfident_correct_labels():
    logits = torch.tensor([[0.2, -0.2], [-0.2, 0.2]])
    labels = torch.tensor([0, 1])
    temperature = fit_temperature(logits, labels)

    assert temperature < 1.0
    assert calculate_nll(logits / temperature, labels) < calculate_nll(logits, labels)
