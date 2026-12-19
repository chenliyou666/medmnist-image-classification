import torch

from src.models.simple_cnn import SimpleCNN


def test_forward_shape():
    model = SimpleCNN(num_classes=4)
    x = torch.randn(2, 1, 28, 28)

    out = model(x)

    assert out.shape == (2, 4)
