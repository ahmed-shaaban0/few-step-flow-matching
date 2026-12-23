"""Samplers are checked on Gaussian data, where the optimal network is known in closed form."""

import math

import numpy as np
import pytest
import torch

from fsfm.methods import Diffusion, FlowMatching, OTFlowMatching
from fsfm.metrics import frechet_distance, precision_recall
from fsfm.unet import UNet

MU, SD = 0.3, 0.2  # data ~ N(MU, SD^2) per pixel


def flow_oracle(x, t):
    """E[x1 - x0 | x_t] for Gaussian data on the path x_t = (1 - t) x0 + t x1."""
    t = t.view(-1, 1, 1, 1)
    var = (1 - t) ** 2 + (t * SD) ** 2
    return MU + (t * SD**2 - (1 - t)) / var * (x - t * MU)


def eps_oracle(x, t):
    """E[eps | x_t] for Gaussian data under the cosine schedule."""
    a, s = Diffusion.alpha_sigma(t.view(-1, 1, 1, 1))
    return s / (s**2 + (a * SD) ** 2) * (x - a * MU)


@pytest.mark.parametrize("solver,nfe", [("euler", 100), ("heun", 40)])
def test_flow_sampler_recovers_the_data_distribution(solver, nfe):
    torch.manual_seed(0)
    x = FlowMatching().sample(flow_oracle, torch.randn(200, 1, 16, 16), nfe, solver)
    assert x.mean().item() == pytest.approx(MU, abs=0.01)
    assert x.std().item() == pytest.approx(SD, abs=0.01)


def test_ddim_recovers_the_data_distribution():
    torch.manual_seed(0)
    x = Diffusion().sample(eps_oracle, torch.randn(200, 1, 16, 16), 200)
    assert x.mean().item() == pytest.approx(MU, abs=0.01)
    assert x.std().item() == pytest.approx(SD, abs=0.015)


def test_heun_is_more_accurate_than_euler_at_equal_cost():
    z = torch.randn(50, 1, 8, 8, generator=torch.Generator().manual_seed(1))
    exact = MU + SD * z  # the exact flow map between the two Gaussians
    err = {s: (FlowMatching().sample(flow_oracle, z, 16, s) - exact).abs().mean().item() for s in ("euler", "heun")}
    assert err["heun"] < 0.5 * err["euler"]


def test_nfe_is_what_the_sampler_really_spends():
    for method, solver, nfe in ((Diffusion(), "ddim", 7), (FlowMatching(), "euler", 7), (FlowMatching(), "heun", 8)):
        calls = []
        method.sample(lambda x, t, c=calls: c.append(1) or torch.zeros_like(x), torch.randn(2, 1, 8, 8), nfe, solver)
        assert len(calls) == nfe


def test_ot_coupling_is_a_permutation_that_shortens_paths():
    torch.manual_seed(0)
    x0, x1 = torch.randn(64, 1, 4, 4), torch.randn(64, 1, 4, 4) + 1
    a, b = OTFlowMatching().couple(x0, x1)
    assert torch.equal(a.flatten(1).sum(1).sort().values, x0.flatten(1).sum(1).sort().values)
    assert torch.equal(b.flatten(1).sum(1).sort().values, x1.flatten(1).sum(1).sort().values)
    assert (a - b).pow(2).sum() < 0.9 * (x0 - x1).pow(2).sum()


def test_curvature_is_zero_for_a_constant_field():
    field = lambda x, t: torch.full_like(x, 0.7)  # noqa: E731
    assert FlowMatching().curvature(field, torch.randn(4, 1, 8, 8)) < 1e-10


def test_unet_shape_and_zero_output_at_init():
    net = UNet()
    y = net(torch.randn(3, 1, 28, 28), torch.rand(3))
    assert y.shape == (3, 1, 28, 28) and y.abs().max() == 0


def test_a_few_steps_reduce_the_loss():
    torch.manual_seed(0)
    net, method = UNet(base=16), FlowMatching()
    data = torch.zeros(32, 1, 28, 28) + 0.5
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    losses = []
    for _ in range(40):
        loss = method.loss(net, data)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.mean(losses[-5:]) < 0.5 * losses[0]


def test_frechet_distance_matches_the_formula():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, (60000, 3)), rng.normal(0.5, 2, (60000, 3))
    assert frechet_distance(a, b) == pytest.approx(3 * (0.25 + 1.0), rel=0.03)  # |dmu|^2 + (s1 - s2)^2 per axis
    assert frechet_distance(a, a) == pytest.approx(0, abs=1e-6)


def test_frechet_distance_handles_a_feature_that_never_fires():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, (5000, 4)), rng.normal(0.5, 2, (5000, 4))
    full = frechet_distance(a, b)
    pad = np.zeros((5000, 3))
    assert frechet_distance(np.hstack([a, pad]), np.hstack([b, pad])) == pytest.approx(full, rel=1e-6)


def test_precision_and_recall_catch_mode_collapse():
    rng = np.random.default_rng(0)
    real = np.concatenate([rng.normal(-5, 1, (500, 2)), rng.normal(5, 1, (500, 2))])
    rng.shuffle(real)
    p, r = precision_recall(real, rng.normal(5, 1, (1000, 2)))
    assert p > 0.9 and 0.3 < r < 0.7
    assert math.isclose(precision_recall(real, real)[1], 1.0)
