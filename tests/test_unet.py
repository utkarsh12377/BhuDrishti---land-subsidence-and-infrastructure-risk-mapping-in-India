import math

import pytest
import torch

from bhudrishti.ml.losses import masked_gaussian_nll, masked_mse
from bhudrishti.ml.unet import UNet, count_parameters, enable_mc_dropout


def test_unet_shapes_and_clamped_variance():
    model = UNet(in_channels=34, base=16, depth=3)
    mean, log_var = model(torch.randn(2, 34, 64, 64))
    assert mean.shape == log_var.shape == (2, 64, 64)
    assert log_var.min() >= -10 and log_var.max() <= 10
    assert count_parameters(model) > 10_000


def test_patch_size_check():
    with pytest.raises(ValueError):
        UNet(in_channels=4, base=8, depth=3)(torch.randn(1, 4, 60, 60))


def test_mc_dropout_gives_different_samples_but_eval_is_deterministic():
    torch.manual_seed(0)
    model = UNet(in_channels=4, base=8, depth=2, dropout=0.5)
    x = torch.randn(1, 4, 32, 32)
    model.eval()
    a, _ = model(x)
    b, _ = model(x)
    assert torch.equal(a, b)
    enable_mc_dropout(model)
    c, _ = model(x)
    d, _ = model(x)
    assert not torch.equal(c, d)


def test_gaussian_nll_values_and_masking():
    mean = torch.zeros(1, 2, 2)
    target = torch.tensor([[[1.0, 100.0], [1.0, 1.0]]])
    mask = torch.tensor([[[1, 0], [1, 1]]], dtype=torch.bool)
    log_var = torch.zeros(1, 2, 2)
    expected = 0.5 * (1 + math.log(2 * math.pi))
    assert masked_gaussian_nll(mean, log_var, target, mask).item() == pytest.approx(expected)
    assert masked_mse(mean, target, mask).item() == pytest.approx(1.0)


def test_nll_prefers_honest_variance():
    mean = torch.zeros(1, 1, 1)
    target = torch.full((1, 1, 1), 2.0)
    mask = torch.ones(1, 1, 1, dtype=torch.bool)
    honest = masked_gaussian_nll(mean, torch.full((1, 1, 1), math.log(4.0)), target, mask)
    overconfident = masked_gaussian_nll(mean, torch.full((1, 1, 1), math.log(0.1)), target, mask)
    assert honest < overconfident
