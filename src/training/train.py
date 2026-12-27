import argparse
import csv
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
from src.losses import BSCEGRA, BSCEGRA_Ablate, FocalLoss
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
        alpha = cfg["loss"]["alpha"]
        beta = cfg["loss"]["beta"]
        return BSCEGRA(alpha=alpha, beta=beta)
    elif loss_type == "bsce-ablate":
        alpha = cfg["loss"]["alpha"]
        beta = cfg["loss"]["beta"]
        return BSCEGRA_Ablate(alpha=alpha, beta=beta)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


def run_inference(model, loader, device):
    """通用推理函数：返回 sample_id, y_true, logits, pred, confidence"""
    sample_ids = []
    y_true_list = []
    logits_list = []
    pred_list = []
    conf_list = []
    with torch.no_grad():
        for idx_batch, (x, y) in enumerate(loader):
            start = idx_batch * loader.batch_size
            batch_len = x.shape[0]
            batch_ids = list(range(start, start + batch_len))

            x, y = x.to(device), y.to(device)
            logits = model(x)
            probs = logits.softmax(dim=1)
            conf, pred = probs.max(dim=1)

            sample_ids.extend(batch_ids)
            y_true_list.extend(y.cpu().tolist())
            logits_list.append(logits.cpu())
            pred_list.extend(pred.cpu().tolist())
            conf_list.extend(conf.cpu().tolist())

    logits_all = torch.cat(logits_list, dim=0)
    return sample_ids, y_true_list, logits_all, pred_list, conf_list


def write_pred_csv(save_path, sample_ids, y_true, logits_tensor, pred, conf):
    num_classes = logits_tensor.shape[-1]
    with save_path.open("w", encoding="utf-8") as f:
        header_cols = ["sample_id", "y_true"]
        header_cols.extend([f"logit_{c}" for c in range(num_classes)])
        header_cols.extend(["y_pred", "confidence"])
        f.write(",".join(header_cols) + "\n")
        for sid, yt, logit_row, yp, cf in zip(
            sample_ids, y_true, logits_tensor, pred, conf
        ):
            logit_str = ",".join([f"{v:.6f}" for v in logit_row.tolist()])
            line = f"{sid},{yt},{logit_str},{yp},{cf:.8f}\n"
            f.write(line)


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
    calib_ds = ds_dict["calibration"]
    test_ds = ds_dict["test"]

    logger.info(f"[DATASET] train size = {len(train_ds)}")
    logger.info(f"[DATASET] val size = {len(val_ds)}")
    logger.info(
        f"[DATASET] calibration size = {len(calib_ds)}, test size = {len(test_ds)}"
    )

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
    calib_loader = DataLoader(
        calib_ds,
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
    # 读取早停配置，不存在为None，关闭早停
    early_stop_patience = cfg.get("early_stop_patience", None)
    best_val_acc = -1.0
    patience_counter = 0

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
            total_train_loss += loss.detach().item()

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

        # ==========早停核心逻辑==========
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), run_dir / "best_model.pt")
            logger.info(f"New best val acc {best_val_acc:.4f}, save best model.")
        else:
            patience_counter += 1
            if early_stop_patience is not None:
                logger.info(
                    f"Val acc not improved. "
                    f"patience {patience_counter}/{early_stop_patience}"
                )

        if early_stop_patience is not None and patience_counter >= early_stop_patience:
            logger.info(f"Early stop triggered at epoch {epoch + 1}")
            break
        # ==========早停结束==========

    # 全部训练结束后推理 val / calibration / test
    model.load_state_dict(torch.load(run_dir / "best_model.pt", weights_only=True))
    model.eval()

    # val
    val_sample_ids, val_y_true, val_logits, val_pred, val_conf = run_inference(
        model, val_loader, device
    )
    write_pred_csv(
        run_dir / "val_pred.csv",
        val_sample_ids,
        val_y_true,
        val_logits,
        val_pred,
        val_conf,
    )

    # calibration
    calib_sample_ids, calib_y_true, calib_logits, calib_pred, calib_conf = (
        run_inference(model, calib_loader, device)
    )
    write_pred_csv(
        run_dir / "calib_pred.csv",
        calib_sample_ids,
        calib_y_true,
        calib_logits,
        calib_pred,
        calib_conf,
    )

    # test
    test_sample_ids, test_y_true, test_logits, test_pred, test_conf = run_inference(
        model, test_loader, device
    )
    write_pred_csv(
        run_dir / "test_pred.csv",
        test_sample_ids,
        test_y_true,
        test_logits,
        test_pred,
        test_conf,
    )

    # 计算test全套指标
    test_acc = calculate_accuracy(test_logits, torch.tensor(test_y_true))
    precision, recall, f1 = calculate_binary_prf(test_logits, torch.tensor(test_y_true))
    ece = calculate_ece(test_logits, torch.tensor(test_y_true))
    brier = calculate_brier_score(test_logits, torch.tensor(test_y_true))
    nll = calculate_nll(test_logits, torch.tensor(test_y_true))

    logger.info("===== Test Final Metrics =====")
    logger.info(f"Accuracy: {test_acc:.4f}")
    logger.info(f"Precision: {precision:.4f}")
    logger.info(f"Recall: {recall:.4f}")
    logger.info(f"F1: {f1:.4f}")
    logger.info(f"ECE: {ece:.4f}")
    logger.info(f"Brier Score: {brier:.4f}")
    logger.info(f"NLL: {nll:.4f}")

    # 输出 test_metrics.json
    test_metrics = {
        "accuracy": float(test_acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "ece": float(ece),
        "brier": float(brier),
        "nll": float(nll),
    }
    with (run_dir / "test_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    logger.info(f"Wrote val/calib/test pred csv and test_metrics.json -> {run_dir}")


if __name__ == "__main__":
    main()
