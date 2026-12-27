"""效率统计：完整 run 耗时、参数量与本地 CPU 推理延迟。"""

import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.simple_cnn import SimpleCNN  # noqa: E402

MAIN_METHODS = ["CE", "Focal", "BSCE-GRA"]
TIME_FORMAT = "%Y-%m-%d %H:%M:%S,%f"


def run_seconds(run_dir: str) -> float:
    lines = (
        (Path("outputs/runs") / run_dir / "run.log")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    start = datetime.strptime(lines[0].split(" - ")[0], TIME_FORMAT)
    end = datetime.strptime(lines[-1].split(" - ")[0], TIME_FORMAT)
    return (end - start).total_seconds()


def main() -> None:
    manifest = pd.read_csv("results/tables/run_manifest.csv")
    rows = []
    for _, row in manifest.iterrows():
        rows.append(
            {
                "method": row["method"],
                "seed": int(row["seed"]),
                "run_dir": row["run_dir"],
                "seconds": run_seconds(row["run_dir"]),
            }
        )
    timing = pd.DataFrame(rows)
    timing.to_csv("results/tables/training_time.csv", index=False)

    model = SimpleCNN()
    parameter_count = sum(p.numel() for p in model.parameters())

    # 只测一次：三个方法共享完全相同的 SimpleCNN 主干。
    ce_run = manifest[(manifest["method"] == "CE") & (manifest["seed"] == 42)].iloc[0]
    checkpoint = torch.load(
        Path("outputs/runs") / ce_run["run_dir"] / "best_model.pt",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(checkpoint)
    model.eval()
    sample = torch.randn(1, 1, 28, 28)
    with torch.no_grad():
        for _ in range(50):
            model(sample)
        start = time.perf_counter()
        for _ in range(200):
            model(sample)
        elapsed = time.perf_counter() - start
    cpu_latency_ms = elapsed / 200 * 1000

    table_rows = []
    for method in MAIN_METHODS:
        sub = timing[timing["method"] == method]
        table_rows.append(
            {
                "方法": method,
                "完整 run 耗时": (
                    f"{sub['seconds'].mean():.2f} ± {sub['seconds'].std(ddof=1):.2f} s"
                ),
                "训练全程峰值显存": "未采集",
                "单样本推理耗时": f"{cpu_latency_ms:.2f} ms（本地 CPU，28×28）",
                "参数量": f"{parameter_count:,}",
            }
        )
    pd.DataFrame(table_rows).to_csv(
        "results/tables/table_5_4_efficiency.csv", index=False
    )
    print(timing.groupby("method")["seconds"].mean())
    print("CPU latency ms:", cpu_latency_ms)


if __name__ == "__main__":
    main()
