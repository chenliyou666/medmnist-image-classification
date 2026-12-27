import numpy as np
import pytest
import torch

from src.evaluation.metrics import (
    calculate_augrc,
    calculate_aurc,
    calculate_auroc,
    calculate_macro_f1,
    calculate_reliability_bins,
    calculate_risk_at_coverage,
    calculate_risk_coverage_curve,
)


def test_auroc_perfect_ranking():
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0], [0.0, 2.0]])
    labels = torch.tensor([0, 1, 0, 1])
    assert calculate_auroc(logits, labels) == 1.0


def test_auroc_rejects_non_binary():
    with pytest.raises(ValueError):
        calculate_auroc(torch.randn(2, 3), torch.tensor([0, 1]))


def test_auroc_requires_both_classes():
    with pytest.raises(ValueError):
        calculate_auroc(torch.randn(2, 2), torch.tensor([1, 1]))


def test_macro_f1_perfect_and_partial():
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    assert calculate_macro_f1(logits, torch.tensor([0, 1])) == 1.0

    logits = torch.tensor([[2.0, 0.0], [2.0, 0.0], [0.0, 2.0], [0.0, 2.0]])
    labels = torch.tensor([0, 1, 0, 1])
    assert calculate_macro_f1(logits, labels) == 0.5


def test_reliability_bins_counts_and_ece():
    logits = torch.zeros(4, 2)
    labels = torch.tensor([0, 0, 0, 0])
    bins = calculate_reliability_bins(logits, labels, n_bins=15)

    counts = bins["bin_counts"]
    assert counts.sum() == 4
    assert counts[7] == 4
    assert bins["bin_confidences"][7] == pytest.approx(0.5)
    assert bins["bin_accuracies"][7] == pytest.approx(1.0)
    assert bins["ece"] == pytest.approx(0.5)
    assert len(bins["bin_edges"]) == 16


def test_risk_coverage_known_values():
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0], [2.0, 0.0]])
    labels = torch.tensor([0, 0, 0, 1])
    confidence = torch.tensor([0.9, 0.8, 0.7, 0.6])

    curve = calculate_risk_coverage_curve(confidence, logits, labels)
    assert np.allclose(curve["coverage"], [0.25, 0.5, 0.75, 1.0])
    assert np.allclose(curve["selective_risk"], [0.0, 0.5, 1 / 3, 0.5])
    assert np.allclose(curve["generalized_risk"], [0.0, 0.25, 0.25, 0.5])
    assert calculate_aurc(confidence, logits, labels) == pytest.approx(
        np.mean([0.0, 0.5, 1 / 3, 0.5])
    )
    assert calculate_augrc(confidence, logits, labels) == pytest.approx(0.25)


def test_risk_at_coverage_targets():
    predictions = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    errors = [1, 0, 1, 0, 0, 0, 0, 0, 1, 1]
    labels = [1 - pred if error else pred for pred, error in zip(predictions, errors)]
    logits = torch.tensor(
        [[2.0, 0.0] if pred == 0 else [0.0, 2.0] for pred in predictions]
    )
    confidence = torch.tensor(
        [0.95, 0.85, 0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.15, 0.05]
    )

    assert calculate_risk_at_coverage(
        confidence, logits, torch.tensor(labels), 0.8
    ) == pytest.approx(0.25)
    assert calculate_risk_at_coverage(
        confidence, logits, torch.tensor(labels), 0.9
    ) == pytest.approx(3 / 9)
    assert calculate_risk_at_coverage(
        confidence, logits, torch.tensor(labels), 1.0
    ) == pytest.approx(0.4)


def test_risk_at_coverage_rejects_invalid_coverage():
    logits = torch.randn(4, 2)
    labels = torch.tensor([0, 1, 0, 1])
    confidence = torch.tensor([0.9, 0.8, 0.7, 0.6])
    with pytest.raises(ValueError):
        calculate_risk_at_coverage(confidence, logits, labels, 0.0)
    with pytest.raises(ValueError):
        calculate_risk_at_coverage(confidence, logits, labels, 1.1)
