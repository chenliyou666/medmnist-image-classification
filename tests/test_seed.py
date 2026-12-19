import torch

from src.training.seed import seed_everything


def test_seed_everything():
    seed_everything(123)
    a = torch.rand(3)

    seed_everything(123)
    b = torch.rand(3)

    assert torch.allclose(a, b)
