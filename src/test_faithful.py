"""Tests for the faithful loss (Stirn et al. 2023), synthetic data only: pytest src/test_faithful.py"""

import copy

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models import DeterministicMLP, HeteroscedasticMLP, faithful_loss, gaussian_nll_loss
from src.train import train_epoch_heteroscedastic


def _data(scale=1.0):
    torch.manual_seed(0)
    x = torch.randn(96, 6)
    return x, scale * (0.3 * x[:, :2] + 0.1 * torch.randn(96, 2))


def _train(net, x, y, stage, faithful, epochs=5):
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    torch.manual_seed(1)                                 # same batches and dropout masks for every run
    for _ in range(epochs):
        train_epoch_heteroscedastic(net, DataLoader(TensorDataset(x, y), 32, shuffle=True), opt,
                                    torch.device("cpu"), stage=stage, faithful=faithful)
    return net


@pytest.mark.parametrize("scale", [1.0, 1000.0])         # 1000: gradient clipping is active
def test_mean_is_trained_exactly_as_with_mse(scale):
    x, y = _data(scale)
    net = HeteroscedasticMLP(6, 16, 0.2)
    a = _train(copy.deepcopy(net), x, y, "nll", True)
    b = _train(copy.deepcopy(net), x, y, "warmup", False)  # MSE only
    c = _train(copy.deepcopy(net), x, y, "nll", False)     # plain NLL
    mean = lambda n: torch.cat([p.flatten() for p in n.backbone.parameters()] + [n.head.weight[:2].flatten(), n.head.bias[:2]])  # noqa: E731
    torch.testing.assert_close(mean(a), mean(b), rtol=1e-5, atol=1e-6)
    assert (mean(c) - mean(b)).abs().max() > 1e-4
    assert (a.head.weight[2:] - b.head.weight[2:]).abs().max() > 1e-4


def test_sigma_gets_the_plain_nll_gradient():
    x, y = _data()
    net = HeteroscedasticMLP(6, 16, 0.0)
    faithful_loss(*net(x, faithful=True), y).backward()
    got = net.head.weight.grad[2:].clone()
    net.zero_grad()
    gaussian_nll_loss(*net(x), y).backward()
    torch.testing.assert_close(got, net.head.weight.grad[2:])


def test_faithful_forward_gives_the_same_values():
    x, _ = _data()
    net = HeteroscedasticMLP(6, 16, 0.0)
    for p, q in zip(net(x), net(x, faithful=True)):
        torch.testing.assert_close(p, q)


def test_matched_twin_starts_like_the_heteroscedastic_head():
    torch.manual_seed(0)
    spread = lambda net: net.head.weight[:2].detach().std().item()  # noqa: E731
    hetero, matched, default = HeteroscedasticMLP(64, 128), DeterministicMLP(64, 128, head_init="hetero"), DeterministicMLP(64, 128)
    assert spread(matched) == pytest.approx(spread(hetero), rel=0.15)
    assert spread(matched) > 2 * spread(default)
    assert matched.head.weight.requires_grad and matched.head.bias.abs().max() == 0
