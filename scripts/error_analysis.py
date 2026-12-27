"""生成失败样本网格与错误类型统计（B 角色，5.6 节）。"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HIGH_CONFIDENCE_THRESHOLD = 0.9
MAIN_METHODS = ["CE", "Focal", "BSCE-GRA"]


def high_confidence_errors(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["y_true"] != df["y_pred"]) & (df["confidence"] >= 0.9)]


def main() -> None:
    manifest = pd.read_csv("results/tables/run_manifest.csv")
    figures_dir = Path("results/figures")
    tables_dir = Path("results/tables")
    figures_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 表 5-5：各方法的错误类型统计 ----------
    stats_rows = []
    for method in MAIN_METHODS:
        method_meta = manifest[manifest["method"] == method]
        seed_counts = []
        for _, row in method_meta.iterrows():
            df = pd.read_csv(f"outputs/runs/{row['run_dir']}/test_pred.csv")
            errors = df[df["y_true"] != df["y_pred"]]
            high = errors[errors["confidence"] >= HIGH_CONFIDENCE_THRESHOLD]
            seed_counts.append(
                {
                    "total_errors": len(errors),
                    "high_conf_errors": len(high),
                    "other_errors": len(errors) - len(high),
                    "false_positives": int(
                        ((errors["y_true"] == 0) & (errors["y_pred"] == 1)).sum()
                    ),
                    "false_negatives": int(
                        ((errors["y_true"] == 1) & (errors["y_pred"] == 0)).sum()
                    ),
                    "high_conf_false_positives": int(
                        ((high["y_true"] == 0) & (high["y_pred"] == 1)).sum()
                    ),
                    "high_conf_false_negatives": int(
                        ((high["y_true"] == 1) & (high["y_pred"] == 0)).sum()
                    ),
                }
            )
        counts = pd.DataFrame(seed_counts)
        stat = {"方法": method}
        for column in counts.columns:
            stat[column] = (
                f"{counts[column].mean():.2f} ± {counts[column].std(ddof=1):.2f}"
            )
        stats_rows.append(stat)
    error_stats = pd.DataFrame(stats_rows).rename(
        columns={
            "total_errors": "错误总数",
            "high_conf_errors": "高置信错误（≥0.9）",
            "other_errors": "其余错误（<0.9）",
            "false_positives": "假阳性",
            "false_negatives": "假阴性",
            "high_conf_false_positives": "高置信假阳性",
            "high_conf_false_negatives": "高置信假阴性",
        }
    )
    error_stats.to_csv(tables_dir / "table_5_5_error_types.csv", index=False)

    # ---------- 图 5-4：BSCE-GRA 在 3 个 seed 中均高置信误判的样本 ----------
    bsce_meta = manifest[manifest["method"] == "BSCE-GRA"].sort_values("seed")
    seed_dfs = {}
    for _, row in bsce_meta.iterrows():
        df = pd.read_csv(f"outputs/runs/{row['run_dir']}/test_pred.csv")
        seed_dfs[int(row["seed"])] = df.set_index("sample_id")

    common_ids = set.intersection(
        *[
            set(high_confidence_errors(df.reset_index()).sample_id)
            for df in seed_dfs.values()
        ]
    )
    candidate_rows = []
    for sample_id in common_ids:
        confidences = [
            float(df.loc[sample_id, "confidence"]) for df in seed_dfs.values()
        ]
        candidate_rows.append(
            {
                "sample_id": int(sample_id),
                "mean_confidence": float(np.mean(confidences)),
                "min_confidence": float(np.min(confidences)),
                "max_confidence": float(np.max(confidences)),
            }
        )
    candidates = pd.DataFrame(candidate_rows).sort_values(
        "mean_confidence", ascending=False
    )
    selected = candidates.head(8).copy()

    image_data = np.load(Path.home() / ".medmnist" / "pneumoniamnist.npz")
    images = image_data["test_images"]
    labels = image_data["test_labels"].reshape(-1)
    prediction_df = seed_dfs[42]
    selected["true_label"] = [
        int(labels[int(sample_id)]) for sample_id in selected["sample_id"]
    ]
    selected["pred_label"] = [
        int(prediction_df.loc[int(sample_id), "y_pred"])
        for sample_id in selected["sample_id"]
    ]
    selected.to_csv(tables_dir / "failure_samples.csv", index=False)

    fig, axes = plt.subplots(2, 4, figsize=(12, 7))
    for ax, (_, row) in zip(axes.flat, selected.iterrows()):
        sample_id = int(row["sample_id"])
        ax.imshow(images[sample_id], cmap="gray", vmin=0, vmax=255)
        ax.set_title(
            f"ID {sample_id} | {int(row['true_label'])} -> {int(row['pred_label'])}\n"
            f"conf={row['mean_confidence']:.3f}",
            fontsize=9,
        )
        ax.axis("off")
    fig.suptitle(
        "BSCE-GRA high-confidence errors common to all 3 seeds "
        "(label 0 = normal, 1 = pneumonia)"
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "failure_samples.png", dpi=200)
    plt.close(fig)

    print("Saved failure grid and error type table.")


if __name__ == "__main__":
    main()
