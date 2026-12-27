"""评估结果绘图函数。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.evaluation.metrics import calculate_reliability_bins

__all__ = ["plot_reliability_diagram", "plot_risk_coverage_curves"]


def plot_reliability_diagram(
    y_pred_logits: torch.Tensor,
    y_true: torch.Tensor | np.ndarray | list,
    save_path: str | Path,
    n_bins: int = 15,
    title: str | None = None,
) -> Path:
    """绘制 15-bin 可靠性图，并在每个非空 bin 上标注样本数。"""
    bins = calculate_reliability_bins(y_pred_logits, y_true, n_bins=n_bins)
    counts = np.asarray(bins["bin_counts"])
    confidences = np.asarray(bins["bin_confidences"])
    accuracies = np.asarray(bins["bin_accuracies"])
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    non_empty = counts > 0
    ax.plot(
        confidences[non_empty],
        accuracies[non_empty],
        marker="o",
        label="Model",
    )
    for confidence, accuracy, count in zip(
        confidences[non_empty],
        accuracies[non_empty],
        counts[non_empty],
    ):
        ax.annotate(
            f"n={int(count)}",
            (confidence, accuracy),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=8,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(title or "Reliability Diagram")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path


def plot_risk_coverage_curves(
    curves: dict[str, dict[str, np.ndarray]],
    save_path: str | Path,
    title: str | None = None,
) -> Path:
    """在同一张图里绘制多条 Risk-Coverage 曲线。"""
    if not curves:
        raise ValueError("curves 不能为空")
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, curve in curves.items():
        ax.plot(curve["coverage"], curve["selective_risk"], label=name)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective risk")
    ax.set_title(title or "Risk-Coverage Curve")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path
