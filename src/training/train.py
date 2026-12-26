import argparse
import json
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from torchvision import transforms

from src.data.dataset import get_medmnist_datasets
from src.evaluation.metrics import (
    calculate_accuracy,
    calculate_binary_prf,
    calculate_brier_score,
    calculate_ece,
    calculate_nll,
)
from src.losses import BSCEGRA, FocalLoss
from src.models.simple_cnn import SimpleCNN
from src.training.seed import seed_everything

logger = logging.getLogger(__name__)


def get_git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.STDOUT
        ).strip()
    except Exception:
        return "unknown"


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_loss_fn(cfg: dict[str, Any]) -> nn.Module:
    loss_type = cfg["loss"]["type"]
    if loss_type == "ce":
        return nn.CrossEntropyLoss()
    elif loss_type == "focal":
        return FocalLoss(gamma=cfg["loss"]["gamma"])
    elif loss_type == "bsce-gra":
        return BSCEGRA()
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_yaml_config(Path(args.config))
    seed_everything(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path("outputs") / "runs" / f"{timestamp}_{cfg['loss']['type']}"
    run_dir.mkdir(parents=True, exist_ok=True)

    log_path = run_dir / "run.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    # 统一转换 PIL Image -> Tensor
    tf = transforms.Compose([transforms.ToTensor()])
    ds_dict = get_medmnist_datasets(seed=cfg["data_split_seed"], transform=tf)

    train_ds = ds_dict["train"]
    val_ds = ds_dict["val"]
    calib_ds = ds_dict["calibration"]  # noqa: F841
    test_ds = ds_dict["test"]

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=0,
    )

    model = SimpleCNN(num_classes=cfg["num_classes"]).to(device)
    loss_fn = get_loss_fn(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )

    max_epoch = cfg["epochs"]
    best_val_acc = 0.0

    # 准备 epoch 指标 csv
    epoch_csv_path = run_dir / "epoch_metrics.csv"
    header = [
        "epoch",
        "avg_train_loss",
        "val_acc",
        "val_precision",
        "val_recall",
        "val_f1",
        "val_ece",
        "val_brier",
        "val_nll",
    ]
    import csv

    with epoch_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()

    git_commit = get_git_hash()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None

    # 扩充 config，对齐 smoke 的信息
    config_info = {
        **cfg,
        "timestamp": timestamp,
        "git_commit": git_commit,
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "gpu_name": gpu_name,
        "device": str(device),
    }

    with (run_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config_info, f, indent=2)

    for epoch in range(max_epoch):
        model.train()
        total_train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)

        model.eval()
        all_logits = []
        all_labels = []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                all_logits.append(logits.cpu())
                all_labels.append(y.cpu())

        val_logits = torch.cat(all_logits, dim=0)
        val_y_true = torch.cat(all_labels, dim=0)

        val_acc = calculate_accuracy(val_logits, val_y_true)
        val_prec, val_rec, val_f1 = calculate_binary_prf(val_logits, val_y_true)
        val_ece = calculate_ece(val_logits, val_y_true)
        val_brier = calculate_brier_score(val_logits, val_y_true)
        val_nll = calculate_nll(val_logits, val_y_true)

        logger.info(
            f"Epoch {epoch + 1:03d} | Train loss: {avg_train_loss:.4f} "
            f"| Val acc: {val_acc:.4f}, prec: {val_prec:.4f}, rec: {val_rec:.4f}, "
            f"f1: {val_f1:.4f}, ECE: {val_ece:.4f}, "
            f"Brier: {val_brier:.4f}, NLL: {val_nll:.4f}"
        )

        # 写入 epoch 指标
        row = {
            "epoch": epoch + 1,
            "avg_train_loss": avg_train_loss,
            "val_acc": val_acc,
            "val_precision": val_prec,
            "val_recall": val_rec,
            "val_f1": val_f1,
            "val_ece": val_ece,
            "val_brier": val_brier,
            "val_nll": val_nll,
        }
        with epoch_csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=header)
            writer.writerow(row)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), run_dir / "best_model.pt")

    # 全部训练结束后跑一次 test
    model.load_state_dict(torch.load(run_dir / "best_model.pt", weights_only=True))
    model.eval()

    test_logits_list = []
    test_labels_list = []
    test_conf_list = []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            conf = logits.softmax(dim=1).max(dim=1).values
            test_logits_list.append(logits.cpu())
            test_labels_list.append(y.cpu())
            test_conf_list.append(conf.cpu())

    test_logits = torch.cat(test_logits_list, dim=0)
    test_y_true = torch.cat(test_labels_list, dim=0)
    test_conf = torch.cat(test_conf_list, dim=0)
    test_pred = test_logits.argmax(dim=1)

    test_acc = calculate_accuracy(test_logits, test_y_true)
    precision, recall, f1 = calculate_binary_prf(test_logits, test_y_true)
    ece = calculate_ece(test_logits, test_y_true)
    brier = calculate_brier_score(test_logits, test_y_true)
    nll = calculate_nll(test_logits, test_y_true)

    logger.info("===== Test Final Metrics =====")
    logger.info(f"Accuracy: {test_acc:.4f}")
    logger.info(f"Precision: {precision:.4f}")
    logger.info(f"Recall: {recall:.4f}")
    logger.info(f"F1: {f1:.4f}")
    logger.info(f"ECE: {ece:.4f}")
    logger.info(f"Brier Score: {brier:.4f}")
    logger.info(f"NLL: {nll:.4f}")

    pred_csv = run_dir / "test_pred.csv"
    with pred_csv.open("w", encoding="utf-8") as f:
        f.write("y_true,y_pred,confidence\n")
        for lbl, pred, conf in zip(test_y_true, test_pred, test_conf):
            f.write(f"{lbl.item()},{pred.item()},{conf.item():.8f}\n")

    logger.info(f"Wrote test prediction csv -> {pred_csv}")


if __name__ == "__main__":
    main()