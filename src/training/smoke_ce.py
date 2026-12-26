import json
import logging
import os
import subprocess
from datetime import datetime

import torch
import torch.optim as optim
import torchvision
from torch.utils.data import DataLoader

from src.data.dataset import get_medmnist_datasets
from src.evaluation import (
    calculate_accuracy,
    calculate_binary_prf,
    calculate_brier_score,
    calculate_ece,
    calculate_nll,
)
from src.losses.ce_loss import cross_entropy_loss
from src.models.simple_cnn import SimpleCNN
from src.training.seed import seed_everything


def get_git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.STDOUT
        ).strip()
    except Exception:
        return "unknown"


TRAIN_SEED = 0
DATA_SPLIT_SEED = 42
BATCH_SIZE = 32
EPOCHS = 2

seed_everything(TRAIN_SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
run_dir = f"outputs/runs/{timestamp}_ce_seed{TRAIN_SEED}"
os.makedirs(run_dir, exist_ok=True)

log_path = os.path.join(run_dir, "run.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_path, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

dataset_dict = get_medmnist_datasets(
    data_flag="pneumoniamnist",
    download=True,
    transform=torchvision.transforms.ToTensor(),
    seed=DATA_SPLIT_SEED,
)

train_dataset = dataset_dict["train"]
val_dataset = dataset_dict["val"]
logger.info(f"train size: {len(train_dataset)}, val size: {len(val_dataset)}")

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

model = SimpleCNN(num_classes=2, in_channels=1).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

git_commit = get_git_hash()

gpu_name = None
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)

config_info = {
    "timestamp": timestamp,
    "seed_train": TRAIN_SEED,
    "seed_split": DATA_SPLIT_SEED,
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "git_commit": git_commit,
    "pytorch_version": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
    "gpu_name": gpu_name,
    "device": str(device),
}

config_json_path = os.path.join(run_dir, "config.json")
with open(config_json_path, "w", encoding="utf-8") as f:
    json.dump(config_info, f, indent=2)

# 你原来的 step 粒度 train_loss.csv 保留不变
csv_step_path = os.path.join(run_dir, "train_loss.csv")
with open(csv_step_path, "w", encoding="utf-8") as f:
    f.write("method,seed,split,step,loss\n")

# 新增：按 epoch 保存全套验证指标
epoch_csv_path = os.path.join(run_dir, "epoch_metrics.csv")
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
with open(epoch_csv_path, "w", newline="", encoding="utf-8") as f:
    import csv

    writer = csv.DictWriter(f, fieldnames=header)
    writer.writeheader()

global_step = 0
model.train()

for epoch in range(EPOCHS):
    logger.info(f"Epoch {epoch + 1}/{EPOCHS}")
    train_loss_sum = 0.0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = cross_entropy_loss(logits, labels)

        loss.backward()
        optimizer.step()
        global_step += 1
        train_loss_sum += loss.item()

        with open(csv_step_path, "a", encoding="utf-8") as f:
            f.write(f"ce,{TRAIN_SEED},train,{global_step},{loss.item():.6f}\n")

        if batch_idx % 5 == 0:
            logger.info(f"step {global_step} loss: {loss.item():.4f}")

    avg_train_loss = train_loss_sum / len(train_loader)

    model.eval()
    val_loss_sum = 0.0
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            val_loss = cross_entropy_loss(logits, labels)
            val_loss_sum += val_loss.item()
            all_logits.append(logits)
            all_labels.append(labels)

    val_logits = torch.cat(all_logits, dim=0)
    val_labels = torch.cat(all_labels, dim=0)

    # 计算全套指标
    val_acc = calculate_accuracy(val_logits, val_labels)
    val_prec, val_rec, val_f1 = calculate_binary_prf(val_logits, val_labels)
    val_ece = calculate_ece(val_logits, val_labels)
    val_brier = calculate_brier_score(val_logits, val_labels)
    val_nll = calculate_nll(val_logits, val_labels)

    avg_val_loss = val_loss_sum / len(val_loader)
    logger.info(
        f"val loss: {avg_val_loss:.4f}, val acc: {val_acc:.4f}, "
        f"prec: {val_prec:.4f}, rec: {val_rec:.4f}, f1: {val_f1:.4f}, "
        f"ECE: {val_ece:.4f}, Brier: {val_brier:.4f}, NLL: {val_nll:.4f}"
    )

    # 写入 epoch_metrics.csv
    import csv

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
    with open(epoch_csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writerow(row)

    model.train()
