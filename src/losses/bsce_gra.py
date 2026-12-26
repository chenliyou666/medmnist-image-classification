import torch
import torch.nn as nn
import torch.nn.functional as F


class BSCEGRA(nn.Module):
    """
    BSCE‑GRA: Uncertainty‑Weighted Gradients for Model Calibration
    stop-gradient(detach) on uncertainty weight, only weight gradient of CE.
    """

    def __init__(self, alpha: float, beta: float):
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        B, C = logits.shape
        probs = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(targets, num_classes=C).float()

        diff = torch.abs(probs - one_hot) ** self.alpha
        ug_bs = torch.sum(diff, dim=1) ** self.beta

        ce_per_sample = F.cross_entropy(logits, targets, reduction="none")
        weight = ug_bs.detach()
        loss = (weight * ce_per_sample).mean()
        return loss
