"""
全部指标函数骨架（B 角色第一轮 PR 要求）
指标清单：
基础分类指标：accuracy, precision, recall, f1
校准指标：ECE, Brier Score, NLL
选择性预测指标：Coverage, Risk
输入约定：
y_pred_logits: torch.Tensor [B, C] 模型原始 logits
y_true: torch.Tensor [B] 或 [B, 1]，函数内部统一展平为 [B] 的 long 张量
confidence: torch.Tensor [B] 每个样本最大置信度（用于选择性预测）
threshold: float 置信度阈值 τ
说明：本轮交付的是"骨架"，校准类与选择性预测类函数暂未实现，返回 None；
    因此统一标注 `float | None`，第二轮实现完成后改为 `float` 并删除 TODO。
"""

import torch
import numpy as np

__all__ = [
    "calculate_accuracy",
    "calculate_binary_prf",
    "calculate_brier_score",
    "calculate_coverage",
    "calculate_ece",
    "calculate_nll",
    "calculate_risk",
]


def _as_label_vector(y_true: torch.Tensor | np.ndarray | list) -> torch.Tensor:
    """把 y_true 统一成 [B] 的 long 张量。

    MedMNIST 原生标签是 shape (1,) 的 ndarray，组批后为 [B, 1]；
    若不展平，[B] 的预测与 [B, 1] 的标签会广播成 [B, B]，指标静默算错。
    """
    if not torch.is_tensor(y_true):
        y_true = torch.as_tensor(y_true)
    return y_true.reshape(-1).long()


def _check_batch_size(pred_cls: torch.Tensor, labels: torch.Tensor) -> None:
    if labels.numel() == 0:
        raise ValueError("y_true 不能为空")
    if pred_cls.size(0) != labels.numel():
        raise ValueError(
            f"预测样本数 {pred_cls.size(0)} 与标签数 {labels.numel()} 不一致"
        )


def calculate_accuracy(y_pred_logits: torch.Tensor, y_true: torch.Tensor | np.ndarray | list) -> float:
    """准确率"""
    labels = _as_label_vector(y_true)
    pred_cls = torch.argmax(y_pred_logits, dim=1)
    _check_batch_size(pred_cls, labels)
    correct = torch.sum(pred_cls == labels.to(pred_cls.device)).item()
    return correct / float(labels.numel())


def calculate_binary_prf(y_pred_logits: torch.Tensor, y_true: torch.Tensor | np.ndarray | list) -> tuple[float, float, float]:
    """二分类 precision, recall, f1-score（正类固定为 1）
    当批次不存在正样本时，依靠 eps 防止除零报错，precision / recall 输出 0，课程项目场景可接受。
    """
    if y_pred_logits.dim() != 2 or y_pred_logits.size(1) != 2:
        raise ValueError("calculate_binary_prf 只支持二分类 logits，形状必须是 [B, 2]")
    labels = _as_label_vector(y_true)
    pred_cls = torch.argmax(y_pred_logits, dim=1)
    _check_batch_size(pred_cls, labels)
    labels = labels.to(pred_cls.device)

    tp = torch.sum((pred_cls == 1) & (labels == 1)).float()
    fp = torch.sum((pred_cls == 1) & (labels == 0)).float()
    fn = torch.sum((pred_cls == 0) & (labels == 1)).float()

    eps = 1e-8
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)
    return precision.item(), recall.item(), f1.item()


def calculate_ece(
    y_pred_logits: torch.Tensor, y_true: torch.Tensor | np.ndarray | list, n_bins: int = 10
) -> float | None:
    """期望校准误差 ECE，校准指标骨架（第二轮实现）"""
    # TODO: 按 n_bins 等宽分箱，累加 |acc - conf| * 箱内占比
    return None


def calculate_brier_score(y_pred_logits: torch.Tensor, y_true: torch.Tensor | np.ndarray | list) -> float | None:
    """Brier Score，校准指标骨架（第二轮实现）"""
    # TODO: 二分类用正类概率；多分类用 one-hot 的均方误差
    return None


def calculate_nll(y_pred_logits: torch.Tensor, y_true: torch.Tensor | np.ndarray | list) -> float | None:
    """负对数似然 NLL，校准指标骨架（第二轮实现）"""
    # TODO: log_softmax 后取真实类别的负对数概率均值
    return None


def calculate_coverage(confidence: torch.Tensor, threshold: float) -> float | None:
    """Coverage(τ) = P(s ≥ τ)，选择性预测骨架（第二轮实现）"""
    # TODO: (confidence >= threshold).float().mean()
    return None


def calculate_risk(
    confidence: torch.Tensor,
    y_pred_logits: torch.Tensor,
    y_true: torch.Tensor | np.ndarray | list,
    threshold: float,
) -> float | None:
    """Risk(τ) = E[ ŷ≠y | s≥τ ]，选择性预测骨架（第二轮实现）
    含义：置信度大于等于阈值的样本子集上的预测错误率
    注意：参数顺序为 (confidence, y_pred_logits, y_true, threshold)，
    与其余函数（logits 在首位）不同，调用时请按本签名传参。
    """
    # TODO: 取 s≥τ 的子集，计算该子集上的错误率
    return None
