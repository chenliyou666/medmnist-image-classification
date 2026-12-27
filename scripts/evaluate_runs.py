"""批量评估 12 组实验：温度缩放、分类/校准指标、选择性预测与汇总表。"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import (  # noqa: E402
    calculate_accuracy,
    calculate_augrc,
    calculate_aurc,
    calculate_auroc,
    calculate_binary_prf,
    calculate_brier_score,
    calculate_ece,
    calculate_macro_f1,
    calculate_nll,
    calculate_reliability_bins,
    calculate_risk_at_coverage,
)
from src.evaluation.temperature import (  # noqa: E402
    apply_temperature,
    fit_temperature,
)

VALID_RUNS = [
    {"method": "CE", "seed": 42, "loss": "ce", "run_dir": "20261226-212936_ce"},
    {"method": "CE", "seed": 123, "loss": "ce", "run_dir": "20261227-113733_ce"},
    {"method": "CE", "seed": 2025, "loss": "ce", "run_dir": "20261227-113122_ce"},
    {
        "method": "Focal",
        "seed": 42,
        "loss": "focal",
        "run_dir": "20261226-215004_focal",
    },
    {
        "method": "Focal",
        "seed": 123,
        "loss": "focal",
        "run_dir": "20261227-002315_focal",
    },
    {
        "method": "Focal",
        "seed": 2025,
        "loss": "focal",
        "run_dir": "20261227-003554_focal",
    },
    {
        "method": "BSCE-GRA",
        "seed": 42,
        "loss": "bsce-gra",
        "run_dir": "20261227-003952_bsce-gra",
    },
    {
        "method": "BSCE-GRA",
        "seed": 123,
        "loss": "bsce-gra",
        "run_dir": "20261227-005006_bsce-gra",
    },
    {
        "method": "BSCE-GRA",
        "seed": 2025,
        "loss": "bsce-gra",
        "run_dir": "20261227-005242_bsce-gra",
    },
    {
        "method": "BSCE-Ablate",
        "seed": 42,
        "loss": "bsce-ablate",
        "run_dir": "20261227-031116_bsce-ablate",
    },
    {
        "method": "BSCE-Ablate",
        "seed": 123,
        "loss": "bsce-ablate",
        "run_dir": "20261227-030855_bsce-ablate",
    },
    {
        "method": "BSCE-Ablate",
        "seed": 2025,
        "loss": "bsce-ablate",
        "run_dir": "20261227-030558_bsce-ablate",
    },
]

REPORT_METRICS = ["accuracy", "auroc", "macro_f1", "nll", "brier", "ece"]
SELECTIVE_METRICS = ["risk_at_80", "risk_at_90", "risk_at_100", "aurc", "augrc"]
CONSISTENCY_KEYS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "ece",
    "brier",
    "nll",
]


def load_prediction_csv(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """读取逐样本预测 CSV，返回 logits 与标签。"""
    df = pd.read_csv(path)
    logit_cols = sorted(
        [col for col in df.columns if col.startswith("logit_")],
        key=lambda col: int(col.split("_")[1]),
    )
    if len(logit_cols) != 2:
        raise ValueError(f"{path} 的 logits 列数不是 2：{logit_cols}")
    logits = torch.tensor(df[logit_cols].to_numpy(dtype="float32"))
    labels = torch.tensor(df["y_true"].to_numpy(dtype="int64"), dtype=torch.long)
    return logits, labels


def compute_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    precision, recall, f1 = calculate_binary_prf(logits, labels)
    return {
        "accuracy": calculate_accuracy(logits, labels),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "macro_f1": calculate_macro_f1(logits, labels),
        "auroc": calculate_auroc(logits, labels),
        "nll": calculate_nll(logits, labels),
        "brier": calculate_brier_score(logits, labels),
        "ece": calculate_ece(logits, labels),
    }


def compute_selective_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> dict[str, float]:
    confidence = torch.softmax(logits, dim=1).max(dim=1).values
    return {
        "aurc": calculate_aurc(confidence, logits, labels),
        "augrc": calculate_augrc(confidence, logits, labels),
        "risk_at_80": calculate_risk_at_coverage(confidence, logits, labels, 0.8),
        "risk_at_90": calculate_risk_at_coverage(confidence, logits, labels, 0.9),
        "risk_at_100": calculate_risk_at_coverage(confidence, logits, labels, 1.0),
    }


def format_mean_std(mean: float, std: float) -> str:
    return f"{mean:.4f} ± {std:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", default="outputs/runs")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    output_dir = Path(args.output_dir)
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    per_run_rows: list[dict] = []
    selective_rows: list[dict] = []
    reliability_rows: list[dict] = []
    consistency_rows: list[dict] = []
    manifest_rows: list[dict] = []

    for spec in VALID_RUNS:
        method = spec["method"]
        seed = spec["seed"]
        loss = spec["loss"]
        run_dir = spec["run_dir"]
        run_path = runs_root / run_dir
        if not run_path.is_dir():
            raise FileNotFoundError(f"缺少 run 目录：{run_path}")

        cfg = json.loads((run_path / "config.json").read_text(encoding="utf-8"))
        if int(cfg["seed"]) != seed:
            raise ValueError(f"{run_dir} 的 seed 应为 {seed}，实际为 {cfg['seed']}")
        if cfg["loss"]["type"] != loss:
            raise ValueError(
                f"{run_dir} 的 loss 应为 {loss}，实际为 {cfg['loss']['type']}"
            )

        calib_logits, calib_labels = load_prediction_csv(run_path / "calib_pred.csv")
        test_logits, test_labels = load_prediction_csv(run_path / "test_pred.csv")

        temperature = fit_temperature(calib_logits, calib_labels)
        pre_metrics = compute_metrics(test_logits, test_labels)
        post_metrics = compute_metrics(
            apply_temperature(test_logits, temperature),
            test_labels,
        )
        selective = compute_selective_metrics(test_logits, test_labels)

        for stage, metrics, t in (
            ("pre-T", pre_metrics, 1.0),
            ("post-T", post_metrics, temperature),
        ):
            per_run_rows.append(
                {
                    "method": method,
                    "run_dir": run_dir,
                    "seed": seed,
                    "stage": stage,
                    **metrics,
                    "temperature": t,
                    "commit": cfg.get("git_commit", "unknown"),
                }
            )

        selective_rows.append(
            {
                "method": method,
                "run_dir": run_dir,
                "seed": seed,
                "temperature": temperature,
                **selective,
                "commit": cfg.get("git_commit", "unknown"),
            }
        )
        manifest_rows.append(
            {
                "method": method,
                "seed": seed,
                "loss": loss,
                "run_dir": run_dir,
                "temperature": temperature,
                "n_calib": calib_labels.numel(),
                "n_test": test_labels.numel(),
                "commit": cfg.get("git_commit", "unknown"),
            }
        )

        for stage, logits in (
            ("pre-T", test_logits),
            ("post-T", apply_temperature(test_logits, temperature)),
        ):
            bins = calculate_reliability_bins(logits, test_labels, n_bins=15)
            for bin_id in range(15):
                reliability_rows.append(
                    {
                        "method": method,
                        "run_dir": run_dir,
                        "seed": seed,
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

        expected = json.loads(
            (run_path / "test_metrics.json").read_text(encoding="utf-8")
        )
        for key in CONSISTENCY_KEYS:
            if key in expected:
                computed = pre_metrics[key]
                diff = abs(float(expected[key]) - float(computed))
                consistency_rows.append(
                    {
                        "run_dir": run_dir,
                        "key": key,
                        "expected": expected[key],
                        "computed": computed,
                        "abs_diff": diff,
                    }
                )
        print(
            f"{method:12s} seed={seed:4d} "
            f"T={temperature:.4f} acc={pre_metrics['accuracy']:.4f} "
            f"ECE={pre_metrics['ece']:.4f} AURC={selective['aurc']:.4f}"
        )

    per_run = pd.DataFrame(per_run_rows)
    selective = pd.DataFrame(selective_rows)
    reliability = pd.DataFrame(reliability_rows)
    consistency = pd.DataFrame(consistency_rows)
    manifest = pd.DataFrame(manifest_rows)

    per_run.to_csv(tables_dir / "per_run_metrics.csv", index=False)
    selective.to_csv(tables_dir / "per_run_selective_metrics.csv", index=False)
    reliability.to_csv(tables_dir / "reliability_bins.csv", index=False)
    consistency.to_csv(tables_dir / "metrics_consistency.csv", index=False)
    manifest.to_csv(tables_dir / "run_manifest.csv", index=False)

    # 表 5-1：CE / Focal / BSCE-GRA 的 pre-T / post-T 均值 ± 标准差
    methods_main = ["CE", "Focal", "BSCE-GRA"]
    summary_rows = []
    for method in methods_main:
        for stage in ("pre-T", "post-T"):
            sub = per_run[(per_run["method"] == method) & (per_run["stage"] == stage)]
            row = {"方法": method if stage == "pre-T" else f"{method} + 温度缩放"}
            for metric in REPORT_METRICS:
                row[metric] = format_mean_std(
                    float(sub[metric].mean()),
                    float(sub[metric].std(ddof=1)),
                )
            summary_rows.append(row)
    table_5_1 = pd.DataFrame(summary_rows)
    table_5_1 = table_5_1.rename(
        columns={
            "accuracy": "Accuracy",
            "auroc": "AUROC",
            "macro_f1": "Macro-F1",
            "nll": "NLL",
            "brier": "Brier",
            "ece": "ECE",
        }
    )
    table_5_1.to_csv(tables_dir / "table_5_1_main_results.csv", index=False)

    # 表 5-2：选择性预测指标均值 ± 标准差
    selective_summary = []
    for method in methods_main:
        sub = selective[selective["method"] == method]
        row = {"方法": method}
        for metric in SELECTIVE_METRICS:
            row[metric] = format_mean_std(
                float(sub[metric].mean()),
                float(sub[metric].std(ddof=1)),
            )
        selective_summary.append(row)
    table_5_2 = pd.DataFrame(selective_summary).rename(
        columns={
            "risk_at_80": "Risk@80%",
            "risk_at_90": "Risk@90%",
            "risk_at_100": "Risk@100%",
            "aurc": "AURC",
            "augrc": "AUGRC",
        }
    )
    table_5_2.to_csv(tables_dir / "table_5_2_selective.csv", index=False)

    # 表 5-3：消融对比（均使用 pre-T 指标）
    ablation_rows = []
    for method, label in (
        ("BSCE-GRA", "BSCE-GRA（完整）"),
        ("BSCE-Ablate", "去除不确定性权重"),
    ):
        metrics_sub = per_run[
            (per_run["method"] == method) & (per_run["stage"] == "pre-T")
        ]
        selective_sub = selective[selective["method"] == method]
        row = {"设置": label}
        for metric in ("accuracy", "auroc", "nll", "brier", "ece"):
            row[metric] = format_mean_std(
                float(metrics_sub[metric].mean()),
                float(metrics_sub[metric].std(ddof=1)),
            )
        row["aurc"] = format_mean_std(
            float(selective_sub["aurc"].mean()),
            float(selective_sub["aurc"].std(ddof=1)),
        )
        ablation_rows.append(row)
    table_5_3 = pd.DataFrame(ablation_rows).rename(
        columns={
            "accuracy": "Accuracy",
            "auroc": "AUROC",
            "nll": "NLL",
            "brier": "Brier",
            "ece": "ECE",
            "aurc": "AURC",
        }
    )
    table_5_3.to_csv(tables_dir / "table_5_3_ablation.csv", index=False)

    print("\nSaved tables to", tables_dir)
    print(
        "Max metrics diff vs test_metrics.json:", float(consistency["abs_diff"].max())
    )


if __name__ == "__main__":
    main()
