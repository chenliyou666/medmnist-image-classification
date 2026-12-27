import torch
import torch.nn as nn
import torch.nn.functional as F


class BSCEGRA_Ablate(nn.Module):
    """
    A‑1关键消融实验：移除不确定性加权，权重恒等于1，等价原生交叉熵CE
    目的：校验BSCE‑GRA中ug_bs不确定性加权带来的性能增益；
    alpha、beta保留仅用于yaml配置兼容，本类内部不再使用。
    """

    def __init__(self, alpha: float, beta: float):
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # 权重固定为1，完全不计算广义Brier不确定性ug_bs
        ce = F.cross_entropy(logits, targets, reduction="none")
        loss = 1.0 * ce
        return torch.mean(loss)
