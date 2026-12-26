"""单元测试：数据集划分 + 全套评估指标"""

import math

import numpy as np
import pytest
import torch
from medmnist import PneumoniaMNIST
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

from src.data.dataset import (
    _stratified_val_calibration_indices,
    get_medmnist_datasets,
)
from src.evaluation.metrics import (
    calculate_accuracy,
    calculate_binary_prf,
    calculate_brier_score,
    calculate_coverage,
    calculate_ece,
    calculate_nll,
    calculate_risk,
)

# pneumoniamnist 官方各 split 的样本数，用来确认划分没有被错误切分
PNEUMONIA_OFFICIAL_TRAIN_SIZE = 4708
PNEUMONIA_OFFICIAL_VAL_SIZE = 524
PNEUMONIA_OFFICIAL_TEST_SIZE = 624


@pytest.fixture(scope="module")
def pneumonia_splits():
    """整个模块只加载一次，避免重复读取 npz。

    download=True：队友/助教首次跑测试时自动拉取数据（缓存在 ~/.medmnist），
    不依赖本地是否已经手动下载过。
    """
    return get_medmnist_datasets(data_flag="pneumoniamnist", download=True)


# ---------------------------------------------------------------- 数据集划分


def test_dataset_subsets_non_empty(pneumonia_splits):
    """四个子集都非空"""
    for key in ("train", "val", "calibration", "test"):
        assert len(pneumonia_splits[key]) > 0


def test_dataset_uses_official_splits(pneumonia_splits):
    """官方 train 全量作 train；val / calibration 由官方 val 分层拆出"""
    train = pneumonia_splits["train"]
    val = pneumonia_splits["val"]
    calib = pneumonia_splits["calibration"]

    assert len(train) == PNEUMONIA_OFFICIAL_TRAIN_SIZE
    assert val.dataset is calib.dataset
    assert len(val.dataset) == PNEUMONIA_OFFICIAL_VAL_SIZE

    total = len(val) + len(calib)
    assert total == PNEUMONIA_OFFICIAL_VAL_SIZE
    assert abs(len(val) / total - 0.50) <= 0.02
    assert abs(len(calib) / total - 0.50) <= 0.02


def test_dataset_indices_no_overlap(pneumonia_splits):
    """train 覆盖官方 train；val / calibration 来自官方 val 且互不重叠"""
    train_idx = set(pneumonia_splits["train"].indices)
    val_idx = set(pneumonia_splits["val"].indices)
    calib_idx = set(pneumonia_splits["calibration"].indices)

    assert train_idx == set(range(PNEUMONIA_OFFICIAL_TRAIN_SIZE))
    assert val_idx.isdisjoint(calib_idx)
    assert val_idx | calib_idx == set(range(PNEUMONIA_OFFICIAL_VAL_SIZE))


def test_test_split_is_official(pneumonia_splits):
    """官方 test 集完整保留，长度等于官方标注值，且内容必须来自官方 test split"""

    assert len(pneumonia_splits["test"]) == PNEUMONIA_OFFICIAL_TEST_SIZE

    # 仅校验长度不够：若误用 train 数据切片，长度同样是 624，但会造成数据泄漏。
    # 这里逐样本比对标签序列，确保 test 子集确实来自官方 test split。
    official_test = PneumoniaMNIST(split="test", download=True)
    official_labels = np.asarray(official_test.labels).reshape(-1)
    subset_labels = np.array(
        [pneumonia_splits["test"][i][1] for i in range(len(pneumonia_splits["test"]))]
    )
    assert np.array_equal(subset_labels, official_labels)


def test_split_reproducible(pneumonia_splits):
    """同一 seed 下两次调用得到的划分完全一致"""
    again = get_medmnist_datasets(data_flag="pneumoniamnist", download=True)
    for key in ("train", "val", "calibration", "test"):
        assert pneumonia_splits[key].indices == again[key].indices


def test_label_is_scalar_int(pneumonia_splits):
    """单样本标签被展平成标量 int"""
    _, label = pneumonia_splits["train"][0]
    assert isinstance(label, int)


def test_default_returns_pil_image(pneumonia_splits):
    """不传 transform 时返回原始 PIL 图像，由调用方决定像素变换"""
    image, _ = pneumonia_splits["train"][0]
    assert isinstance(image, Image.Image)
    assert image.size == (28, 28)


def test_dataloader_batch_shapes():
    """传入 ToTensor 后，组批形状为图像 [B, 1, 28, 28]、标签 [B] 的 long 张量"""
    splits = get_medmnist_datasets(
        data_flag="pneumoniamnist", download=True, transform=transforms.ToTensor()
    )
    loader = DataLoader(splits["train"], batch_size=8, shuffle=False)
    images, labels = next(iter(loader))

    assert images.shape == (8, 1, 28, 28)
    assert labels.shape == (8,)
    assert labels.dtype == torch.long


# ---------------------------------------------------------------- 基础指标


def test_basic_metrics_exact_values():
    """构造满分样例，断言精确值而不只是落在 [0,1]"""
    logits = torch.tensor([[0.9, 0.1], [0.2, 0.8]])
    labels = torch.tensor([0, 1])

    assert calculate_accuracy(logits, labels) == 1.0
    precision, recall, f1 = calculate_binary_prf(logits, labels)
    assert abs(precision - 1.0) < 1e-6
    assert abs(recall - 1.0) < 1e-6
    assert abs(f1 - 1.0) < 1e-6


def test_basic_metrics_accept_b1_labels():
    """[B, 1] 形状的标签也要能算，且不会因为广播把 [B] 和 [B, 1] 乘成 [B, B]"""
    logits = torch.tensor([[0.9, 0.1], [0.2, 0.8]])
    labels = torch.tensor([[0], [1]])

    assert calculate_accuracy(logits, labels) == 1.0
    precision, recall, f1 = calculate_binary_prf(logits, labels)
    # 若发生广播，tp/fp/fn 会变成 2 而非 1，recall 会退化成错误值
    assert abs(precision - 1.0) < 1e-6
    assert abs(recall - 1.0) < 1e-6
    assert abs(f1 - 1.0) < 1e-6


def test_binary_prf_all_positive_prediction():
    """全部预测为正类的边界情况：precision=0.5, recall=1"""
    logits = torch.tensor([[-2.0, 2.0], [-2.0, 2.0]])
    labels = torch.tensor([0, 1])

    precision, recall, _ = calculate_binary_prf(logits, labels)
    assert abs(precision - 0.5) < 1e-6
    assert abs(recall - 1.0) < 1e-6


def test_binary_prf_all_negative_prediction():
    """全部预测为负类时不应除以零"""
    logits = torch.tensor([[2.0, -2.0], [2.0, -2.0]])
    labels = torch.tensor([0, 1])

    precision, recall, f1 = calculate_binary_prf(logits, labels)
    assert precision == 0.0
    assert recall == 0.0
    assert f1 == 0.0


def test_binary_prf_rejects_multiclass():
    """多分类 logits 传入二分类指标应直接报错，而不是算出无意义的数字"""
    with pytest.raises(ValueError):
        calculate_binary_prf(torch.randn(4, 7), torch.tensor([0, 1, 2, 3]))


# ---------------------------------------------------------------- 校准与选择性指标


def test_ece_known_value_and_default_15_bins():
    """手工构造 15-bin ECE，并确认默认不是 10 bins。"""
    logit_69 = math.log(0.69 / 0.31)
    logit_66 = math.log(0.66 / 0.34)
    logits = torch.tensor(
        [
            [logit_69, 0.0],
            [logit_69, 0.0],
            [logit_66, 0.0],
        ]
    )
    labels = torch.tensor([0, 0, 1])

    # 15 bins: 两个 0.69 样本正确落在 bin10，一个 0.66 样本错误落在 bin9
    expected_15 = (2 / 3) * abs(1.0 - 0.69) + (1 / 3) * abs(0.0 - 0.66)
    assert abs(calculate_ece(logits, labels) - expected_15) < 1e-6

    # 10 bins: 三个样本落在同一个 bin
    expected_10 = abs(2 / 3 - (0.69 * 2 + 0.66) / 3)
    assert abs(calculate_ece(logits, labels, n_bins=10) - expected_10) < 1e-6

    # 多分类：3 类均匀概率，正确但置信度只有 1/3，ECE 为 2/3
    assert abs(calculate_ece(torch.zeros(1, 3), torch.tensor([0])) - 2 / 3) < 1e-6


def test_brier_score_binary_and_multiclass():
    """二分类用正类概率，多分类用 one-hot 均方误差。"""
    logit9 = math.log(9.0)
    logits = torch.tensor([[logit9, 0.0], [0.0, logit9]])
    labels = torch.tensor([0, 1])
    assert abs(calculate_brier_score(logits, labels) - 0.01) < 1e-6

    expected_mc = ((2 / 3) ** 2 + (1 / 3) ** 2 + (1 / 3) ** 2) / 3
    assert (
        abs(calculate_brier_score(torch.zeros(1, 3), torch.tensor([0])) - expected_mc)
        < 1e-6
    )


def test_nll_binary_and_multiclass():
    """logits 全 0 时 NLL 等于 log(C)。"""
    assert abs(calculate_nll(torch.zeros(1, 2), torch.tensor([0])) - math.log(2)) < 1e-6
    assert abs(calculate_nll(torch.zeros(1, 3), torch.tensor([0])) - math.log(3)) < 1e-6


def test_coverage_thresholds():
    """Coverage(τ) = P(confidence >= τ)。"""
    confidence = torch.tensor([0.9, 0.8, 0.3])
    assert abs(calculate_coverage(confidence, 0.5) - 2 / 3) < 1e-6
    assert calculate_coverage(confidence, 0.95) == 0.0
    assert calculate_coverage(confidence, 0.3) == 1.0


def test_coverage_rejects_invalid_confidence():
    """空置信度或不在 [0,1] 的置信度必须报错。"""
    with pytest.raises(ValueError):
        calculate_coverage(torch.tensor([]), 0.5)
    with pytest.raises(ValueError):
        calculate_coverage(torch.tensor([0.9, 1.1]), 0.5)


def test_risk_and_empty_accepted_set():
    """Risk 只在满足阈值的子集上算错误率；无样本满足阈值时返回 None。"""
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0]])
    labels = torch.tensor([0, 0, 0])
    confidence = torch.tensor([0.9, 0.8, 0.3])

    assert abs(calculate_risk(confidence, logits, labels, 0.5) - 0.5) < 1e-6
    assert calculate_risk(confidence, logits, labels, 0.95) is None

    with pytest.raises(ValueError):
        calculate_risk(torch.tensor([0.9, 0.8]), logits, labels, 0.5)


# ---------------------------------------------------------------- 输入校验防回归
# 以下用例针对三类"静默算错"缺陷：若无校验，函数会返回看似合理的错误数值


def test_accuracy_rejects_non_2d_logits():
    """一维 logits 或 [B, 1] 的单 logit 输出必须报错，而不是静默算出一个数"""
    with pytest.raises(ValueError):
        calculate_accuracy(torch.tensor([0.9, 0.1]), torch.tensor([0, 1]))

    with pytest.raises(ValueError):
        calculate_accuracy(torch.randn(4, 1), torch.tensor([0, 1, 0, 1]))


def test_accuracy_rejects_out_of_range_labels():
    """标签越界时 argmax 永远命中不了该类别，必须报错，不能静默返回 0.0"""
    with pytest.raises(ValueError):
        calculate_accuracy(torch.randn(2, 2), torch.tensor([0, 5]))


def test_metrics_reject_float_labels():
    """非整数浮点标签（soft label / 标签平滑）不能被 .long() 静默截断"""
    with pytest.raises(ValueError):
        calculate_accuracy(torch.randn(2, 2), torch.tensor([0.7, 1.0]))

    with pytest.raises(ValueError):
        calculate_binary_prf(torch.randn(2, 2), np.array([[0.3], [0.9]]))


def test_metrics_reject_nan_inf_labels():
    """NaN/inf 标签必须显式报错，不能依赖转换后的静默结果。"""
    logits = torch.randn(2, 2)
    with pytest.raises(ValueError, match="NaN"):
        calculate_accuracy(logits, torch.tensor([float("nan"), 0.0]))
    with pytest.raises(ValueError, match="inf"):
        calculate_accuracy(logits, torch.tensor([float("inf"), 0.0]))


def test_metrics_accept_int_float_labels():
    """整数值的浮点标签（如 0.0 / 1.0）仍应正常计算，避免误伤 npz 读取的数组"""
    assert calculate_accuracy(torch.tensor([[0.9, 0.1]]), np.array([[1.0]])) == 0.0
    assert calculate_accuracy(torch.tensor([[0.9, 0.1]]), torch.tensor([0.0])) == 1.0


def test_stratified_val_calibration_indices_small_class_raises():
    """类别样本数少于 2 时必须报错，不能产生空的 calibration 子集"""
    with pytest.raises(ValueError):
        _stratified_val_calibration_indices(np.array([0, 0, 0, 1]))


def test_stratified_val_calibration_indices_all_subsets_non_empty():
    """每类 2 个样本时也要保证 val / calibration 各至少 1 个"""
    labels = np.array([0, 0, 1, 1, 2, 2])
    val_idx, calib_idx = _stratified_val_calibration_indices(labels)

    assert len(val_idx) >= 1
    assert len(calib_idx) >= 1
    assert val_idx.size + calib_idx.size == labels.size
    assert set(val_idx).isdisjoint(calib_idx)
    assert set(val_idx) | set(calib_idx) == set(range(labels.size))
    for class_id in np.unique(labels):
        assert np.any(labels[val_idx] == class_id)
        assert np.any(labels[calib_idx] == class_id)


def test_stratified_val_calibration_indices_ratio():
    """默认 50/50 分层：每类 4 个样本时两组各 2 个"""
    labels = np.array([0] * 4 + [1] * 4)
    val_idx, calib_idx = _stratified_val_calibration_indices(labels)

    assert val_idx.size == 4
    assert calib_idx.size == 4


def test_stratified_val_calibration_indices_empty_labels_raises():
    """空标签必须给出可读的错误，而不是 np.concatenate 的晦涩报错"""
    with pytest.raises(ValueError, match="labels 为空"):
        _stratified_val_calibration_indices(np.array([], dtype=int))
