"""生成报告图 5-1、5-2、5-3。"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import (  # noqa: E402
    calculate_reliability_bins,
    calculate_risk_coverage_curve,
)

MAIN_METHODS = ["CE", "Focal", "BSCE-GRA"]


def load_logits(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    df = pd.read_csv(path)
    logit_cols = sorted(
        [col for col in df.columns if col.startswith("logit_")],
        key=lambda col: int(col.split("_")[1]),
    )
    return (
        torch.tensor(df[logit_cols].to_numpy(dtype="float32")),
        torch.tensor(df["y_true"].to_numpy(dtype="int64"), dtype=torch.long),
    )


def draw_reliability_panel(ax, bins, title: str) -> None:
    counts = np.asarray(bins["bin_counts"])
    confidences = np.asarray(bins["bin_confidences"])
    accuracies = np.asarray(bins["bin_accuracies"])
    non_empty = counts > 0

    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    ax.plot(
        confidences[non_empty],
        accuracies[non_empty],
        marker="o",
        markersize=4,
    )
    for confidence, accuracy, count in zip(
        confidences[non_empty],
        accuracies[non_empty],
        counts[non_empty],
    ):
        ax.annotate(
            str(int(count)),
            (confidence, accuracy),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=7,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)


def main() -> None:
    manifest = pd.read_csv("results/tables/run_manifest.csv")
    figures_dir = Path("results/figures")
    tables_dir = Path("results/tables")
    figures_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 图 5-1：可靠性图（3 seeds pooled，pre-T / post-T） ----------
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    pooled_rows = []

    for col, method in enumerate(MAIN_METHODS):
        method_meta = manifest[manifest["method"] == method].sort_values("seed")
        pre_logits, pre_labels = [], []
        post_logits, post_labels = [], []

        for _, row in method_meta.iterrows():
            run_dir = row["run_dir"]
            logits, labels = load_logits(
                Path("outputs/runs") / run_dir / "test_pred.csv"
            )
            pre_logits.append(logits)
            pre_labels.append(labels)
            post_logits.append(logits / float(row["temperature"]))
            post_labels.append(labels)

        pre_bins = calculate_reliability_bins(
            torch.cat(pre_logits), torch.cat(pre_labels), n_bins=15
        )
        post_bins = calculate_reliability_bins(
            torch.cat(post_logits), torch.cat(post_labels), n_bins=15
        )

        draw_reliability_panel(
            axes[0, col],
            pre_bins,
            f"{method} (pre-T), ECE={pre_bins['ece']:.4f}",
        )
        draw_reliability_panel(
            axes[1, col],
            post_bins,
            f"{method} (post-T), ECE={post_bins['ece']:.4f}",
        )

        for stage, bins in (("pre-T", pre_bins), ("post-T", post_bins)):
            for bin_id in range(15):
                pooled_rows.append(
                    {
                        "method": method,
                        "stage": stage,
                        "bin": bin_id,
                        "left": float(bins["bin_edges"][bin_id]),
                        "right": float(bins["bin_edges"][bin_id + 1]),
                        "count": int(bins["bin_counts"][bin_id]),
                        "avg_confidence": bins["bin_confidences"][bin_id],
                        "avg_accuracy": bins["bin_accuracies"][bin_id],
                        "ece": bins["ece"],
                    }
                )

    fig.suptitle("Reliability diagrams (3 test seeds pooled, n=1872 per panel)")
    fig.tight_layout()
    fig.savefig(figures_dir / "reliability_pre_post.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(pooled_rows).to_csv(
        tables_dir / "reliability_bins_pooled.csv", index=False
    )

    # ---------- 图 5-2：验证集 ECE 随 epoch 变化 ----------
    ece_rows = []
    for method in MAIN_METHODS:
        method_meta = manifest[manifest["method"] == method].sort_values("seed")
        for _, row in method_meta.iterrows():
            run_dir = row["run_dir"]
            epoch_df = pd.read_csv(Path("outputs/runs") / run_dir / "epoch_metrics.csv")
            for _, epoch_row in epoch_df.iterrows():
                ece_rows.append(
                    {
                        "method": method,
                        "seed": int(row["seed"]),
                        "epoch": int(epoch_row["epoch"]),
                        "val_ece": float(epoch_row["val_ece"]),
                    }
                )
    ece_df = pd.DataFrame(ece_rows)
    ece_df.to_csv(tables_dir / "epoch_ece.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, method in zip(axes, MAIN_METHODS):
        sub = ece_df[ece_df["method"] == method]
        for seed, group in sub.groupby("seed"):
            ax.plot(
                group["epoch"],
                group["val_ece"],
                marker="o",
                markersize=3,
                alpha=0.35,
                label=f"seed {seed}",
            )
        mean_curve = sub.groupby("epoch")["val_ece"].mean()
        ax.plot(
            mean_curve.index,
            mean_curve.values,
            color="black",
            linewidth=2,
            label="mean",
        )
        ax.set_title(method)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Validation ECE")
    axes[2].legend(loc="best", fontsize=8)
    fig.suptitle("Validation ECE vs epoch (3 seeds)")
    fig.tight_layout()
    fig.savefig(figures_dir / "ece_vs_epoch.png", dpi=200)
    plt.close(fig)

    # ---------- 图 5-3：Risk-Coverage 曲线（3 seeds mean） ----------
    coverage_rows = []
    curves = {}
    for method in MAIN_METHODS:
        method_meta = manifest[manifest["method"] == method].sort_values("seed")
        seed_curves = []
        coverage = None
        for _, row in method_meta.iterrows():
            run_dir = row["run_dir"]
            logits, labels = load_logits(
                Path("outputs/runs") / run_dir / "test_pred.csv"
            )
            confidence = torch.softmax(logits, dim=1).max(dim=1).values
            curve = calculate_risk_coverage_curve(confidence, logits, labels)
            seed_curves.append(curve["selective_risk"])
            coverage = curve["coverage"]
        risks = np.stack(seed_curves, axis=0)
        mean_risk = risks.mean(axis=0)
        std_risk = risks.std(axis=0, ddof=1)
        curves[method] = {
            "coverage": coverage,
            "selective_risk": mean_risk,
        }
        for i, cov in enumerate(coverage):
            coverage_rows.append(
                {
                    "method": method,
                    "coverage": float(cov),
                    "mean_risk": float(mean_risk[i]),
                    "std_risk": float(std_risk[i]),
                }
            )

    from src.evaluation.plots import plot_risk_coverage_curves

    plot_risk_coverage_curves(
        curves,
        figures_dir / "risk_coverage.png",
        title="Risk-Coverage Curve (3 seeds mean)",
    )
    pd.DataFrame(coverage_rows).to_csv(
        tables_dir / "risk_coverage_curves.csv", index=False
    )

    print("Saved figures to", figures_dir)


if __name__ == "__main__":
    main()
