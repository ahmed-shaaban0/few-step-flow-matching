"""Three ways to train the same network, and the samplers that go with them.

Time runs from noise (t = 0) to data (t = 1) for every method.
"""

from __future__ import annotations

import math

import torch
from scipy.optimize import linear_sum_assignment


def _view(t, x):
    return t.view(-1, *([1] * (x.dim() - 1)))


# ----------------------------------------------------------------- diffusion
class Diffusion:
    """Variance-preserving diffusion with the cosine schedule, noise prediction, DDIM sampling."""

    name = "diffusion"
    solvers = ("ddim",)
    t_min = 0.004  # signal level never reaches exactly zero, where eps -> x0 is ill-posed

    @staticmethod
    def alpha_sigma(t):
        """Signal and noise scale. t = 0 is (almost) pure noise, t = 1 is clean data."""
        a = torch.sin(0.5 * math.pi * t)
        return a, torch.sqrt((1 - a**2).clamp_min(0))

    def loss(self, net, x1):
        t = self.t_min + (1 - self.t_min) * torch.rand(len(x1), device=x1.device)
        a, s = self.alpha_sigma(t)
        eps = torch.randn_like(x1)
        return (net(_view(a, x1) * x1 + _view(s, x1) * eps, t) - eps).pow(2).mean()

    @torch.no_grad()
    def sample(self, net, x, nfe, solver="ddim"):
        ts = torch.linspace(self.t_min, 1.0, nfe + 1, device=x.device)
        for i in range(nfe):
            t, u = ts[i], ts[i + 1]
            (a, s), (a2, s2) = self.alpha_sigma(t), self.alpha_sigma(u)
            eps = net(x, t.expand(len(x)))
            x1 = ((x - s * eps) / a).clamp(-1, 1)
            eps = (x - a * x1) / s  # keep x = a x1 + s eps consistent after clipping
            x = a2 * x1 + s2 * eps
        return x


# ------------------------------------------------------------- flow matching
class FlowMatching:
    """Conditional flow matching on straight paths x_t = (1 - t) x0 + t x1 (Lipman et al., 2023)."""

    name = "flow"
    solvers = ("euler", "heun")

    def couple(self, x0, x1):
        return x0, x1

    def loss(self, net, x1):
        x0, x1 = self.couple(torch.randn_like(x1), x1)
        t = torch.rand(len(x1), device=x1.device)
        xt = (1 - _view(t, x1)) * x0 + _view(t, x1) * x1
        return (net(xt, t) - (x1 - x0)).pow(2).mean()

    @torch.no_grad()
    def sample(self, net, x, nfe, solver="euler"):
        """`nfe` counts network evaluations: a Heun step costs two."""
        steps = nfe if solver == "euler" else nfe // 2
        if steps < 1:
            raise ValueError("Heun needs at least 2 function evaluations")
        ts = torch.linspace(0, 1, steps + 1, device=x.device)
        for t, u in zip(ts[:-1], ts[1:]):
            v = net(x, t.expand(len(x)))
            if solver == "heun":
                v = 0.5 * (v + net(x + (u - t) * v, u.expand(len(x))))
            x = x + (u - t) * v
        return x

    @torch.no_grad()
    def curvature(self, net, x, steps=50):
        """Mean of |v(x_t, t) - (x_1 - x_0)|^2 along the learned ODE. Zero for perfectly straight paths."""
        x0, vs = x, []
        for i in range(steps):
            v = net(x, torch.full((len(x),), i / steps, device=x.device))
            vs.append(v)
            x = x + v / steps
        chord = x - x0
        return torch.stack([(v - chord).pow(2).mean() for v in vs]).mean().item()


class OTFlowMatching(FlowMatching):
    """Pairs noise and data inside each mini-batch by optimal transport (Tong et al., 2024; Pooladian et al., 2023)."""

    name = "ot_flow"

    def couple(self, x0, x1):
        cost = torch.cdist(x0.flatten(1), x1.flatten(1)).pow(2).cpu().numpy()
        i, j = linear_sum_assignment(cost)
        return x0[torch.as_tensor(i, device=x0.device)], x1[torch.as_tensor(j, device=x1.device)]


METHODS = {m.name: m for m in (Diffusion, FlowMatching, OTFlowMatching)}
