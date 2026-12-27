"""
评估指标实现（B 角色）
指标清单：
基础分类指标：accuracy, precision, recall, f1, AUROC, Macro-F1
校准指标：ECE, Brier Score, NLL, reliability bins
选择性预测指标：Coverage, Risk, Risk-Coverage, AURC, AUGRC
输入约定：
y_pred_logits: torch.Tensor [B, C] 模型原始 logits
y_true: torch.Tensor [B] 或 [B, 1]，函数内部统一展平为 [B] 的 long 张量
confidence: torch.Tensor [B] 每个样本最大置信度（用于选择性预测）
threshold: float 置信度阈值 τ
说明：置信度 s 约定为每个样本的 max softmax probability。
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score

__all__ = [
    "calculate_accuracy",
    "calculate_auroc",
    "calculate_augrc",
    "calculate_aurc",
    "calculate_binary_prf",
    "calculate_brier_score",
    "calculate_coverage",
    "calculate_ece",
    "calculate_macro_f1",
    "calculate_nll",
    "calculate_reliability_bins",
    "calculate_risk",
    "calculate_risk_at_coverage",
    "calculate_risk_coverage_curve",
]


def _as_label_vector(y_true: torch.Tensor | np.ndarray | list) -> torch.Tensor:
    """把 y_true 统一成 [B] 的 long 张量。

    MedMNIST 原生标签是 shape (1,) 的 ndarray，组批后为 [B, 1]；
    若不展平，[B] 的预测与 [B, 1] 的标签会广播成 [B, B]，指标静默算错。

    同时拦截 NaN/inf 与非整数浮点标签：一旦引入标签平滑 / mixup / soft label，
    `.long()` 会把 0.7 静默截断成 0，导致指标全部算错且无任何提示。
    """
    if not torch.is_tensor(y_true):
        y_true = torch.as_tensor(y_true)
    y_true = y_true.reshape(-1)
    if y_true.is_floating_point():
        if bool(torch.isnan(y_true).any()):
            raise ValueError("y_true 不能包含 NaN 标签")
        if bool(torch.isinf(y_true).any()):
            raise ValueError("y_true 不能包含 inf 标签")
        if not bool(torch.equal(y_true, y_true.round())):
            raise ValueError(
                "y_true 必须是整数类别标签；检测到非整数浮点标签"
                "（如标签平滑 / mixup 的 soft label），"
                "直接转 long 会静默截断并算错全部指标"
            )
    return y_true.long()


def _validate_inputs(y_pred_logits: torch.Tensor, labels: torch.Tensor) -> None:
    """统一校验 logits 与标签的配对关系，避免静默算出错误指标。

    校验项：
    1. logits 必须是二维 [B, C]
       （一维或 [B, 1] 的 sigmoid 单 logit 会让 argmax 失去意义）
    2. 标签不能为空
    3. 样本数必须一致
    4. 标签取值必须落在 [0, C-1]
       （越界时 argmax 永远命中不了该类别，会静默返回偏低的准确率）
    """
    if y_pred_logits.dim() != 2:
        raise ValueError(
            f"y_pred_logits 必须是 [B, C] 的二维张量，"
            f"实际 shape={tuple(y_pred_logits.shape)}；"
            "若模型使用 sigmoid 单 logit 输出，请先转换为 [B, 2] 形式的 logits"
        )
    if labels.numel() == 0:
        raise ValueError("y_true 不能为空")
    if y_pred_logits.size(0) != labels.numel():
        raise ValueError(
            f"预测样本数 {y_pred_logits.size(0)} 与标签数 {labels.numel()} 不一致"
        )
    num_classes = y_pred_logits.size(1)
    if num_classes < 2:
        raise ValueError(
            f"y_pred_logits 只有 {num_classes} 个通道，无法做类别 argmax；"
            "若模型使用 sigmoid 单 logit 输出，请先拼接成 [B, 2] 形式的 logits"
        )
    min_label = int(labels.min().item())
    max_label = int(labels.max().item())
    if min_label < 0 or max_label >= num_classes:
        raise ValueError(
            f"标签取值越界：logits 只支持类别 [0, {num_classes - 1}]，"
            f"实际标签范围为 [{min_label}, {max_label}]"
        )


def _as_confidence_vector(confidence: torch.Tensor) -> torch.Tensor:
    """把 confidence 统一成非空、取值在 [0, 1] 内的 float 向量。"""
    if not torch.is_tensor(confidence):
        confidence = torch.as_tensor(confidence)
    confidence = confidence.reshape(-1).float()
    if confidence.numel() == 0:
        raise ValueError("confidence 不能为空")
    if not bool(torch.isfinite(confidence).all()):
        raise ValueError("confidence 不能包含 NaN 或 inf")
    if bool((confidence < 0).any()) or bool((confidence > 1).any()):
        raise ValueError("confidence 必须在 [0, 1] 范围内")
    return confidence


def calculate_accuracy(
    y_pred_logits: torch.Tensor,
    y_true: torch.Tensor | np.ndarray | list,
) -> float:
    """准确率"""
    labels = _as_label_vector(y_true)
    _validate_inputs(y_pred_logits, labels)
    pred_cls = torch.argmax(y_pred_logits, dim=1)
    correct = torch.sum(pred_cls == labels.to(pred_cls.device)).item()
    return correct / float(labels.numel())


def calculate_binary_prf(
    y_pred_logits: torch.Tensor,
    y_true: torch.Tensor | np.ndarray | list,
) -> tuple[float, float, float]:
    """二分类 precision, recall, f1-score（正类固定为 1）

    ⚠️ 仅限 PneumoniaMNIST 二分类使用；本项目不开展 DermaMNIST 多分类实验，
    多分类场景留作未来工作。

    当批次不存在正样本时，依靠 eps 防止除零报错，
    precision / recall 输出 0，课程项目场景可接受。
    """
    labels = _as_label_vector(y_true)
    _validate_inputs(y_pred_logits, labels)
    if y_pred_logits.size(1) != 2:
        raise ValueError("calculate_binary_prf 只支持二分类 logits，形状必须是 [B, 2]")
    pred_cls = torch.argmax(y_pred_logits, dim=1)
    labels = labels.to(pred_cls.device)

    tp = torch.sum((pred_cls == 1) & (labels == 1)).float()
    fp = torch.sum((pred_cls == 1) & (labels == 0)).float()
    fn = torch.sum((pred_cls == 0) & (labels == 1)).float()

    eps = 1e-8
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)
    return precision.item(), recall.item(), f1.item()


def calculate_auroc(
    y_pred_logits: torch.Tensor,
    y_true: torch.Tensor | np.ndarray | list,
) -> float:
    """二分类 AUROC（正类固定为 1）。"""
    labels = _as_label_vector(y_true)
    _validate_inputs(y_pred_logits, labels)
    if y_pred_logits.size(1) != 2:
        raise ValueError("calculate_auroc 只支持二分类 logits，形状必须是 [B, 2]")
    if torch.unique(labels).numel() < 2:
        raise ValueError("calculate_auroc 需要同时包含正类和负类标签")

    positive_scores = torch.softmax(y_pred_logits.detach(), dim=1)[:, 1]
    return float(
        roc_auc_score(
            labels.cpu().numpy(),
            positive_scores.cpu().numpy(),
        )
    )


def calculate_macro_f1(
    y_pred_logits: torch.Tensor,
    y_true: torch.Tensor | np.ndarray | list,
) -> float:
    """Macro-F1：对每个类别分别计算 F1 后取平均。"""
    labels = _as_label_vector(y_true)
    _validate_inputs(y_pred_logits, labels)
    predictions = torch.argmax(y_pred_logits, dim=1)
    num_classes = y_pred_logits.size(1)
    return float(
        f1_score(
            labels.cpu().numpy(),
            predictions.cpu().numpy(),
            labels=list(range(num_classes)),
            average="macro",
            zero_division=0,
        )
    )


def calculate_reliability_bins(
    y_pred_logits: torch.Tensor,
    y_true: torch.Tensor | np.ndarray | list,
    n_bins: int = 15,
) -> dict[str, np.ndarray | float]:
    """按置信度等宽分箱，返回可靠性图所需统计量与 ECE。"""
    if not isinstance(n_bins, int) or n_bins <= 0:
        raise ValueError("n_bins 必须为正整数")

    labels = _as_label_vector(y_true)
    _validate_inputs(y_pred_logits, labels)
    labels = labels.to(y_pred_logits.device)

    probs = torch.softmax(y_pred_logits.detach(), dim=1)
    confidences, predictions = probs.max(dim=1)
    correct = (predictions == labels).float()
    bin_indices = torch.clamp((confidences * n_bins).long(), 0, n_bins - 1)

    bin_counts = np.zeros(n_bins, dtype=np.int64)
    bin_confidences = np.full(n_bins, np.nan, dtype=float)
    bin_accuracies = np.full(n_bins, np.nan, dtype=float)
    ece = 0.0
    num_samples = labels.numel()

    for bin_id in range(n_bins):
        in_bin = bin_indices == bin_id
        count = int(in_bin.sum().item())
        if count == 0:
            continue
        bin_conf = float(confidences[in_bin].mean().item())
        bin_acc = float(correct[in_bin].mean().item())
        bin_counts[bin_id] = count
        bin_confidences[bin_id] = bin_conf
        bin_accuracies[bin_id] = bin_acc
        ece += (count / num_samples) * abs(bin_acc - bin_conf)

    return {
        "bin_edges": np.linspace(0.0, 1.0, n_bins + 1),
        "bin_counts": bin_counts,
        "bin_confidences": bin_confidences,
        "bin_accuracies": bin_accuracies,
        "ece": float(ece),
    }


def calculate_ece(
    y_pred_logits: torch.Tensor,
    y_true: torch.Tensor | np.ndarray | list,
    n_bins: int = 15,
) -> float:
    """期望校准误差 ECE（等宽分箱）。

    按置信度（最大 softmax 概率）把样本分到 n_bins 个等宽区间；
    对每个非空区间计算 |平均准确率 - 平均置信度|，再按区间样本占比加权。
    默认 15 bins，符合课程指导书口径。
    """
    bins = calculate_reliability_bins(y_pred_logits, y_true, n_bins=n_bins)
    return float(bins["ece"])


def calculate_brier_score(
    y_pred_logits: torch.Tensor,
    y_true: torch.Tensor | np.ndarray | list,
) -> float:
    """Brier Score。

    二分类：使用正类概率与标签的平方误差均值；
    多分类：使用 one-hot 标签与预测概率的均方误差（对样本和类别取平均）。
    """
    labels = _as_label_vector(y_true)
    _validate_inputs(y_pred_logits, labels)
    labels = labels.to(y_pred_logits.device)
    probs = torch.softmax(y_pred_logits, dim=1)

    if probs.size(1) == 2:
        p_pos = probs[:, 1]
        return ((p_pos - labels.float()) ** 2).mean().item()

    one_hot = F.one_hot(labels, num_classes=probs.size(1)).float()
    return ((probs - one_hot) ** 2).mean().item()


def calculate_nll(
    y_pred_logits: torch.Tensor,
    y_true: torch.Tensor | np.ndarray | list,
) -> float:
    """负对数似然 NLL：log_softmax 后取真实类别负对数概率的均值。"""
    labels = _as_label_vector(y_true)
    _validate_inputs(y_pred_logits, labels)
    labels = labels.to(y_pred_logits.device)

    log_probs = F.log_softmax(y_pred_logits, dim=1)
    target_log_probs = log_probs[
        torch.arange(labels.numel(), device=log_probs.device), labels
    ]
    return -target_log_probs.mean().item()


def calculate_coverage(confidence: torch.Tensor, threshold: float) -> float:
    """Coverage(τ) = P(s ≥ τ)。

    confidence 不能为空，且取值必须在 [0, 1] 内。
    """
    confidence = _as_confidence_vector(confidence)
    return (confidence >= threshold).float().mean().item()


def calculate_risk(
    y_pred_logits: torch.Tensor,
    y_true: torch.Tensor | np.ndarray | list,
    confidence: torch.Tensor,
    threshold: float,
) -> float | None:
    """Risk(τ) = E[ ŷ≠y | s≥τ ]。

    含义：置信度大于等于阈值的样本子集上的预测错误率
    若没有任何样本满足 confidence >= threshold，返回 None（风险未定义），
    此时对应的 coverage 为 0。
    """
    labels = _as_label_vector(y_true)
    _validate_inputs(y_pred_logits, labels)
    confidence = _as_confidence_vector(confidence)
    if confidence.numel() != labels.numel():
        raise ValueError(
            f"confidence 样本数 {confidence.numel()} 与标签数 {labels.numel()} 不一致"
        )

    labels = labels.to(y_pred_logits.device)
    confidence = confidence.to(y_pred_logits.device)
    accepted = confidence >= threshold
    if not bool(accepted.any()):
        return None

    predictions = torch.argmax(y_pred_logits, dim=1)
    return (predictions[accepted] != labels[accepted]).float().mean().item()


def _sorted_errors(
    confidence: torch.Tensor,
    y_pred_logits: torch.Tensor,
    y_true: torch.Tensor | np.ndarray | list,
) -> tuple[np.ndarray, np.ndarray]:
    """按置信度降序排序，返回排序后的置信度与错误指示。"""
    labels = _as_label_vector(y_true)
    _validate_inputs(y_pred_logits, labels)
    confidence = _as_confidence_vector(confidence)
    if confidence.numel() != labels.numel():
        raise ValueError(
            f"confidence 样本数 {confidence.numel()} 与标签数 {labels.numel()} 不一致"
        )

    predictions = torch.argmax(y_pred_logits.detach(), dim=1)
    errors = (predictions.cpu().numpy() != labels.cpu().numpy()).astype(np.float64)
    confidences = confidence.cpu().numpy()
    order = np.argsort(-confidences, kind="mergesort")
    return confidences[order], errors[order]


def calculate_risk_coverage_curve(
    confidence: torch.Tensor,
    y_pred_logits: torch.Tensor,
    y_true: torch.Tensor | np.ndarray | list,
) -> dict[str, np.ndarray]:
    """计算 Risk-Coverage 曲线。

    返回：
    - confidence: 按置信度降序排序后的置信度；
    - coverage: 覆盖率 k/N（k=1..N）；
    - selective_risk: 前 k 个样本上的错误率；
    - generalized_risk: 前 k 个样本的错误数 / N。
    """
    confidences, errors = _sorted_errors(confidence, y_pred_logits, y_true)
    n = errors.size
    k = np.arange(1, n + 1, dtype=np.float64)
    cumulative_errors = np.cumsum(errors)
    return {
        "confidence": confidences,
        "coverage": k / n,
        "selective_risk": cumulative_errors / k,
        "generalized_risk": cumulative_errors / n,
    }


def calculate_aurc(
    confidence: torch.Tensor,
    y_pred_logits: torch.Tensor,
    y_true: torch.Tensor | np.ndarray | list,
) -> float:
    """AURC：Selective Risk-Coverage 曲线下面积（经验估计）。"""
    curve = calculate_risk_coverage_curve(confidence, y_pred_logits, y_true)
    return float(np.mean(curve["selective_risk"]))


def calculate_augrc(
    confidence: torch.Tensor,
    y_pred_logits: torch.Tensor,
    y_true: torch.Tensor | np.ndarray | list,
) -> float:
    """AUGRC：Generalized Risk-Coverage 曲线下面积（经验估计）。"""
    curve = calculate_risk_coverage_curve(confidence, y_pred_logits, y_true)
    return float(np.mean(curve["generalized_risk"]))


def calculate_risk_at_coverage(
    confidence: torch.Tensor,
    y_pred_logits: torch.Tensor,
    y_true: torch.Tensor | np.ndarray | list,
    coverage: float,
) -> float:
    """给定覆盖率下的 Risk：取置信度最高的 ceil(coverage*N) 个样本。"""
    if not np.isfinite(coverage) or coverage <= 0 or coverage > 1:
        raise ValueError("coverage 必须在 (0, 1] 范围内")
    _, errors = _sorted_errors(confidence, y_pred_logits, y_true)
    k = max(1, int(np.ceil(coverage * errors.size)))
    return float(errors[:k].mean())
