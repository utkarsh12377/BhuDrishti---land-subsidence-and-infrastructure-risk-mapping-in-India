"""Losses on valid (coherent) pixels only."""

from __future__ import annotations

import math

import torch


def masked_gaussian_nll(
    mean: torch.Tensor, log_var: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Heteroscedastic Gaussian negative log-likelihood, averaged over masked pixels.

    Minimising it makes ``mean`` accurate and ``exp(log_var)`` match the actual squared error, so
    the predicted uncertainty is meaningful (and can be checked: see ``evaluate.coverage``).
    """
    m = mask.to(mean.dtype)
    n = m.sum().clamp_min(1.0)
    nll = 0.5 * (log_var + (target - mean) ** 2 * torch.exp(-log_var) + math.log(2 * math.pi))
    return (nll * m).sum() / n


def masked_mse(mean: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(mean.dtype)
    return (((mean - target) ** 2) * m).sum() / m.sum().clamp_min(1.0)
