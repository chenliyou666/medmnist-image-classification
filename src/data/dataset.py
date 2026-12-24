"""
数据集划分说明（与课程指导书一致）：
1. 使用 MedMNIST 官方原始 split：
   - 官方 train：全部作为 train，不再二次切分
   - 官方 val：按标签分层划分为 val / calibration 两部分
   - 官方 test：直接作为最终测试集，**禁止用于调参、早停、拟合温度缩放 T**
2. 子集用途：
   train：网络训练
   val：早停、选择训练 epoch
   calibration：仅用于拟合温度缩放 T，不参与训练
   test：仅做最终一次性评估
3. 官方 val 再划分按标签**分层抽样**（stratified），默认 50%/50%，
   固定随机种子 42 保证可复现；使用 np.random.default_rng 而非
   np.random.seed，避免污染进程全局随机状态
4. 输出约定（A 角色训练代码可直接对接）：
   - 每个数据集 __getitem__ 返回 (image, label)
   - image：默认是原始 PIL.Image（28x28），像素级变换（ToTensor / Normalize /
     Resize）由调用方通过 transform 参数传入，本模块不做任何像素处理
   - label：恒为 Python int（MedMNIST 原生 target 是 shape (L,) 的 ndarray，
     此处统一展平），DataLoader 组批后为 torch.long、shape [B]，
     可直接喂给 CrossEntropyLoss
   - 四个子集均保留 .indices 属性，便于校验划分是否正确
支持数据集：pneumoniamnist(二分类), dermamnist(多分类)
"""

from collections.abc import Callable

import medmnist
import numpy as np
from medmnist import INFO
from torch.utils.data import Dataset

SEED = 42
# 官方 val 中划给 val 的比例；剩余部分作为 calibration
VAL_RATIO = 0.5


class LabeledSubset(Dataset):
    """从 base 数据集中取指定索引的样本，并把标签统一成 Python int。

    等价于 torch.utils.data.Subset，但额外保证标签是标量 int，
    避免 (L,) 形状的原始标签在 DataLoader 组批后变成 [B, 1]（会与 [B] 的
    预测结果发生广播，导致指标静默算错）。
    """

    def __init__(self, dataset: Dataset, indices) -> None:
        self.dataset = dataset
        self.indices = [int(i) for i in indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple:
        real_index = self.indices[index]
        image, target = self.dataset[real_index]
        return image, _flatten_label(target, real_index)


def _flatten_label(target, index: int) -> int:
    """把 MedMNIST 单标签 target（shape (1,) 的 ndarray）展平成标量 int。"""
    array = np.asarray(target).reshape(-1)
    if array.size != 1:
        raise ValueError(
            f"样本 {index} 的标签不是单值（shape={np.asarray(target).shape}），"
            "当前划分流程只支持单标签数据集"
        )
    return int(array[0])


def _stratified_val_calibration_indices(
    labels: np.ndarray,
    seed: int = SEED,
    val_ratio: float = VAL_RATIO,
) -> tuple[np.ndarray, np.ndarray]:
    """按类别分层切分官方 val 为 val / calibration 的索引。

    每个类别的样本数至少为 2，且保证两个子集各至少分到 1 个样本：
    否则 calibration 会静默变成空集，导致温度 T 无法拟合。
    """
    if labels.size == 0:
        raise ValueError("labels 为空，无法进行分层划分")

    rng = np.random.default_rng(seed)
    val_parts: list = []
    calib_parts: list = []

    for class_id in np.unique(labels):
        class_indices = rng.permutation(np.flatnonzero(labels == class_id))
        count = class_indices.size
        if count < 2:
            raise ValueError(
                f"类别 {class_id} 只有 {count} 个样本，"
                "无法同时保证 val / calibration 各至少 1 个，"
                "每个类别至少需要 2 个样本"
            )

        # 先按比例取整，再夹到 [1, count-1]，保证两个子集都非空
        n_val = max(1, min(int(round(val_ratio * count)), count - 1))
        val_parts.append(class_indices[:n_val])
        calib_parts.append(class_indices[n_val:])

    val_idx = np.sort(np.concatenate(val_parts))
    calib_idx = np.sort(np.concatenate(calib_parts))
    return val_idx, calib_idx


def get_medmnist_datasets(
    data_flag: str = "pneumoniamnist",
    download: bool = True,
    transform: Callable | None = None,
    target_transform: Callable | None = None,
    size: int | None = None,
    as_rgb: bool = False,
    seed: int = SEED,
) -> dict[str, LabeledSubset]:
    """构建 train / val / calibration / test 四个子集。
    > 实验口径说明（与课程指导书一致）：
    > 官方 train 全部作为训练集；
    > 官方 val 按标签分层划分为 val / calibration；
    > 官方 test 集单独保留，仅用于最终评估，禁止用于调参、早停。
    > 当前PR仅完整验证 pneumoniamnist；dermamnist多分类指标后续迭代补充。

    Args:
        data_flag: 数据集名，如 "pneumoniamnist" / "dermamnist"
        download: 本地缺失时是否自动下载（缓存目录为 medmnist 默认的 ~/.medmnist）
        transform: 作用于 PIL 图像的变换，如 torchvision 的 ToTensor + Normalize
        target_transform: 作用于标签的变换，在标签展平之后执行
        size: 图像尺寸，None 或 28 表示原始 28x28
        as_rgb: 是否把灰度图转成 3 通道
        seed: 官方 val 再划分为 val / calibration 的随机种子
    """
    if data_flag not in INFO:
        raise KeyError(f"未知数据集 {data_flag}，可选：{sorted(INFO)}")

    info = INFO[data_flag]
    if info.get("multi_label"):
        raise ValueError(f"{data_flag} 是多标签数据集，不适用当前单标签划分流程")

    data_class = getattr(medmnist, info["python_class"])
    build_kwargs = {
        "transform": transform,
        "target_transform": target_transform,
        "size": size,
        "as_rgb": as_rgb,
        "download": download,
    }

    # 官方训练集：全部作为 train，不再二次划分
    train_dataset = data_class(split="train", **build_kwargs)
    # 官方 val：按标签分层划分为 val / calibration
    val_dataset = data_class(split="val", **build_kwargs)
    # 官方测试集，完全保留，不做任何切分
    test_dataset = data_class(split="test", **build_kwargs)

    val_labels = np.asarray(val_dataset.labels).reshape(-1)
    if val_labels.size != len(val_dataset):
        raise ValueError(
            f"标签数量 {val_labels.size} 与样本数 {len(val_dataset)} 不一致，"
            "该数据集可能不是单标签格式"
        )

    val_idx, calib_idx = _stratified_val_calibration_indices(val_labels, seed=seed)

    return {
        "train": LabeledSubset(train_dataset, range(len(train_dataset))),
        "val": LabeledSubset(val_dataset, val_idx),
        "calibration": LabeledSubset(val_dataset, calib_idx),
        "test": LabeledSubset(test_dataset, range(len(test_dataset))),
    }


if __name__ == "__main__":
    datasets = get_medmnist_datasets("pneumoniamnist")
    official_val = len(datasets["val"]) + len(datasets["calibration"])
    print(f"train: {len(datasets['train'])} (official train, untouched)")
    for key in ("val", "calibration"):
        size = len(datasets[key])
        print(f"{key}: {size} ({size / official_val:.2%} of official val)")
    print(f"test: {len(datasets['test'])} (official test split, untouched)")
