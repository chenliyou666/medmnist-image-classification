import torch
import torch.nn as nn
import torch.nn.functional as F


class BSCEGRA_Ablate(nn.Module):
    """
    BSCE‑GRA 消融版本：不做 stop‑gradient，不确定性权重参与梯度更新
    原BSCE‑GRA: weight = ug_bs.detach()
    Ablation: weight = ug_bs  # no detach
    Args:
        alpha: 广义Brier范数阶数
        beta: 外层指数
    """

    def __init__(self, alpha: float, beta: float):
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: shape [B, num_classes] raw network logits
            targets: shape [B] class index labels
        Returns:
            scalar loss
        """
        probs = F.softmax(logits, dim=-1)
        num_classes = logits.size(-1)

        # one‑hot label
        y_onehot = F.one_hot(targets, num_classes).float()

        # generalized Brier uncertainty
        brier_per_sample = torch.sum(torch.abs(probs - y_onehot) ** self.alpha, dim=-1)
        ug_bs = brier_per_sample**self.beta

        # ========== Ablation 关键：没有 detach，权重参与梯度 ==========
        weight = ug_bs

        ce = F.cross_entropy(logits, targets, reduction="none")
        loss = weight * ce
        return torch.mean(loss)
