"""Fashion-MNIST as one tensor in [-1, 1]."""

from __future__ import annotations

from pathlib import Path


def load_fashion_mnist(root: Path, train: bool = True, device="cpu"):
    from torchvision.datasets import FashionMNIST

    ds = FashionMNIST(str(root), train=train, download=True)
    return (ds.data[:, None].float() / 127.5 - 1).to(device), ds.targets.to(device)
