import json
import os
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

from src.data.dataset import get_medmnist_datasets
from src.evaluation.metrics import calculate_accuracy


def seed_everything(seed: int):
    """全局训练种子，只控制模型、dataloader shuffle；不干预数据集划分"""
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    # ===================== 配置（完全对齐项目约定） =====================
    TRAIN_SEED = 0
    DATA_SPLIT_SEED = 42  # 仅用于val切分为val/calibration，固定42
    BATCH_SIZE = 8
    MAX_EPOCH = 2
    MAX_TRAIN_STEPS_PER_EPOCH = 6  # 冒烟，每个epoch只跑前6个batch，不完整遍历数据集
    METHOD = "ce"

    seed_everything(TRAIN_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}, train_seed:{TRAIN_SEED}, data_split_seed:{DATA_SPLIT_SEED}")

    # ---------------------- 数据集加载（严格遵循B的接口文档） ----------------------
    datasets = get_medmnist_datasets(
        data_flag="pneumoniamnist",
        download=True,
        transform=transforms.ToTensor(),
        seed=DATA_SPLIT_SEED
    )
    # 冒烟阶段：只取 train val，calibration test 完全不触碰
    train_ds = datasets["train"]
    val_ds = datasets["val"]
    print(f"train size:{len(train_ds)}, val size:{len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ---------------------- 简单CNN主干，PneumoniaMNIST二分类输出2维logits ----------------------
    model = nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * 7 * 7, 2)
    ).to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # ---------------------- 输出目录 outputs/runs/ 约定 ----------------------
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join("outputs", "runs", f"{timestamp}_{METHOD}_seed{TRAIN_SEED}")
    os.makedirs(run_dir, exist_ok=True)

    # config.json保存全部关键配置
    config = {
        "method": METHOD,
        "train_seed": TRAIN_SEED,
        "data_split_seed": DATA_SPLIT_SEED,
        "batch_size": BATCH_SIZE,
        "max_epoch": MAX_EPOCH,
        "lr": 1e-3,
        "device": device,
        "train_dataset_len": len(train_ds),
        "val_dataset_len": len(val_ds),
    }
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf‑8") as f:
        json.dump(config, f, indent=2)

    csv_path = os.path.join(run_dir, "train_loss.csv")
    # 写入CSV表头 method,seed,split,step,loss
    with open(csv_path, "w", encoding="utf‑8") as f:
        f.write("method,seed,split,step,loss\n")

    global_step = 0

    # ===================== 训练循环（冒烟，少量step） =====================
    for epoch in range(MAX_EPOCH):
        model.train()
        for batch_idx, (img, label) in enumerate(train_loader):
            global_step += 1
            img, label = img.to(device), label.to(device)

            logits = model(img)
            loss = loss_fn(logits, label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 写入csv train loss
            with open(csv_path, "a", encoding="utf‑8") as f:
                row = f"{METHOD},{TRAIN_SEED},train,{global_step},{loss.item():.6f}\n"
                f.write(row)

            print(f"Epoch {epoch+1} step {global_step} | train loss {loss.item():.4f}")

            if batch_idx >= MAX_TRAIN_STEPS_PER_EPOCH -1:
                break

        # -------- val 评估（只跑1个batch做冒烟校验，不完整遍历val集） --------
        model.eval()
        with torch.no_grad():
            img_val, label_val = next(iter(val_loader))
            img_val, label_val = img_val.to(device), label_val.to(device)
            logits_val = model(img_val)
            loss_val = loss_fn(logits_val, label_val)
            acc_val = calculate_accuracy(logits_val, label_val)

            with open(csv_path, "a", encoding="utf‑8") as f:
                row = f"{METHOD},{TRAIN_SEED},val,{global_step},{loss_val.item():.6f}\n"
                f.write(row)

            print(f"---- val sample loss:{loss_val.item():.4f}, acc:{acc_val:.4f}")

    print(f"\n✅ CE冒烟训练完成！输出目录：{run_dir}")
    print("✅ 校验：没有访问calibration、test；未调用ECE/Brier等骨架函数")


if __name__ == "__main__":
    main()
