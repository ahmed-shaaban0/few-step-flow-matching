"""Sample quality in the feature space of a small Fashion-MNIST classifier.

The Inception network behind the usual FID was trained on colour photographs, so
its features fit 28x28 clothing badly. These scores use a classifier trained on
Fashion-MNIST instead. They rank the methods in this repository against each
other and are NOT comparable with FID values from papers.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class FeatureNet(nn.Module):
    """LeNet-style classifier, 64-dimensional penultimate layer."""

    def __init__(self):
        super().__init__()

        def block(a, b):
            return [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)]

        self.body = nn.Sequential(
            *block(1, 32), *block(32, 64), *block(64, 128), nn.Flatten(), nn.Linear(128 * 9, 64), nn.ReLU()
        )
        self.head = nn.Linear(64, 10)

    def forward(self, x):
        return self.head(self.body(x))

    @torch.no_grad()
    def features(self, x, batch=1000):
        self.eval()
        return torch.cat([self.body(x[i : i + batch]) for i in range(0, len(x), batch)]).double().cpu().numpy()


def train_feature_net(x, y, epochs=5, batch=256, seed=0):
    torch.manual_seed(seed)
    net = FeatureNet().to(x.device)
    steps = epochs * (len(x) // batch)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)
    for _ in range(epochs):
        for idx in torch.randperm(len(x), device=x.device)[: len(x) // batch * batch].view(-1, batch):
            opt.zero_grad()
            nn.functional.cross_entropy(net(x[idx]), y[idx]).backward()
            opt.step()
            sched.step()
    return net.eval()


def frechet_distance(a, b):
    """Frechet distance between Gaussians fitted to two feature sets [N, D].

    tr sqrt(Ca Cb) is computed from the symmetric matrix sqrt(Ca) Cb sqrt(Ca). That stays
    accurate when a feature never fires and the covariance is singular.
    """
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    w, v = np.linalg.eigh(ca)
    root = (v * np.sqrt(w.clip(0))) @ v.T
    cross = np.sqrt(np.linalg.eigvalsh(root @ cb @ root).clip(0)).sum()
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(ca) + np.trace(cb) - 2 * cross)


def precision_recall(real, fake, k=5, n=2000):
    """Improved precision (fidelity) and recall (coverage), Kynkaanniemi et al. (2019)."""
    r, f = (torch.as_tensor(v[:n]) for v in (real, fake))

    def radii(v):
        return torch.cdist(v, v).kthvalue(k + 1, dim=1).values

    d = torch.cdist(r, f)
    precision = (d <= radii(r)[:, None]).any(0).double().mean().item()
    recall = (d <= radii(f)[None, :]).any(1).double().mean().item()
    return precision, recall
