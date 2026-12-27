import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from src.evaluation.metrics import calculate_risk_coverage_curve  # noqa: E402
from src.evaluation.plots import (  # noqa: E402
    plot_reliability_diagram,
    plot_risk_coverage_curves,
)


def test_plot_reliability_diagram(tmp_path):
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0], [0.0, 2.0]])
    labels = torch.tensor([0, 1, 0, 1])
    output = plot_reliability_diagram(
        logits,
        labels,
        tmp_path / "reliability.png",
    )
    assert output.exists()
    assert output.stat().st_size > 0
    plt.close("all")


def test_plot_risk_coverage_curves(tmp_path):
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0], [0.0, 2.0]])
    labels = torch.tensor([0, 1, 0, 1])
    confidence = torch.tensor([0.9, 0.8, 0.7, 0.6])
    curve = calculate_risk_coverage_curve(confidence, logits, labels)

    output = plot_risk_coverage_curves(
        {"CE": curve},
        tmp_path / "risk_coverage.png",
    )
    assert output.exists()
    assert output.stat().st_size > 0
    plt.close("all")
