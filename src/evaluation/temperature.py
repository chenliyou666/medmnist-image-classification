"""温度缩放：仅在校准集上拟合标量温度 T。"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar

from src.evaluation.metrics import _as_label_vector, _validate_inputs

__all__ = ["apply_temperature", "fit_temperature"]


def apply_temperature(y_pred_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """对 logits 除以温度 T（T > 0）。"""
    temperature = float(temperature)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature 必须为正的有限数值")
    return y_pred_logits / temperature


def fit_temperature(
    y_pred_logits: torch.Tensor,
    y_true: torch.Tensor | np.ndarray | list,
    bounds: tuple[float, float] = (0.01, 100.0),
) -> float:
    """在给定的 calibration logits / labels 上最小化 NLL，返回拟合的 T。

    调用方必须保证传入的是 calibration 数据，不能用 test 拟合。
    """
    if len(bounds) != 2 or bounds[0] <= 0 or bounds[1] <= bounds[0]:
        raise ValueError("bounds 必须为 (lower, upper)，且 0 < lower < upper")

    labels = _as_label_vector(y_true)
    _validate_inputs(y_pred_logits, labels)
    logits = y_pred_logits.detach().double()
    labels = labels.to(logits.device)

    def objective(temperature: float) -> float:
        return float(F.cross_entropy(logits / temperature, labels).item())

    result = minimize_scalar(
        objective,
        bounds=bounds,
        method="bounded",
        options={"xatol": 1e-6},
    )
    if not result.success:
        raise RuntimeError(f"温度缩放优化失败：{result.message}")
    return float(result.x)
