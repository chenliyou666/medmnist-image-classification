import torch
import torch.nn as nn

from src.losses import BSCEGRA, BSCEGRA_Ablate


def test_bsce_gra_gradient_stopgradient():
    """验证BSCE‑GRA stop‑gradient生效，对比有无detach的梯度差异"""
    torch.manual_seed(42)
    model = nn.Linear(5, 2)
    x = torch.randn(4, 5)
    y = torch.tensor([0, 1, 0, 1])

    # -------- BSCE‑GRA (带 detach stop‑gradient) --------
    model.zero_grad()
    out = model(x)
    loss_fn = BSCEGRA(alpha=1.0, beta=2.0)
    loss = loss_fn(out, y)
    loss.backward()
    grad_bsce_gra = [p.grad.clone() for p in model.parameters()]

    # -------- BSCE‑Ablate (无detach，权重参与梯度) --------
    model.zero_grad()
    out = model(x)
    loss_ablate = BSCEGRA_Ablate(alpha=1.0, beta=2.0)(out, y)
    loss_ablate.backward()
    grad_ablate = [p.grad.clone() for p in model.parameters()]

    # 验证两组梯度不相等，证明detach起作用
    for g1, g2 in zip(grad_bsce_gra, grad_ablate):
        assert not torch.allclose(g1, g2), "BSCE‑GRA与ablation版本梯度应当不一致"
