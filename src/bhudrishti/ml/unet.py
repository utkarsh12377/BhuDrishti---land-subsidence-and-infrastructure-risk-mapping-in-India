"""A compact U-Net that predicts a velocity map and its uncertainty.

Why a U-Net: atmosphere and deformation differ mainly in *space-time pattern* (atmosphere changes
completely from one date to the next; a subsidence bowl grows steadily in one place). The encoder
sees large spatial context across all dates at once, and the skip connections keep the bowl
edges sharp.

Outputs two channels per pixel:

* ``mean``: LOS velocity in cm/yr;
* ``log_var``: log of the predicted variance (aleatoric uncertainty, from noise in the data).

Dropout layers stay active at inference time when ``mc_dropout=True``, which gives the epistemic
uncertainty (from the model's own ignorance) by sampling several forward passes.
"""

from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(8 if c_out % 8 == 0 else 1, c_out),
            nn.SiLU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(8 if c_out % 8 == 0 else 1, c_out),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet(nn.Module):
    def __init__(
        self, in_channels: int, base: int = 32, depth: int = 3, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.depth = depth
        chans = [base * 2**i for i in range(depth + 1)]
        self.down = nn.ModuleList()
        c = in_channels
        for ch in chans[:-1]:
            self.down.append(ConvBlock(c, ch, dropout))
            c = ch
        self.pool = nn.MaxPool2d(2)
        self.bottom = ConvBlock(chans[-2], chans[-1], dropout)
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(depth - 1, -1, -1):
            self.up.append(nn.ConvTranspose2d(chans[i + 1], chans[i], 2, stride=2))
            self.dec.append(ConvBlock(chans[i] * 2, chans[i], dropout))
        self.head = nn.Conv2d(chans[0], 2, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.shape[-1] % 2**self.depth or x.shape[-2] % 2**self.depth:
            raise ValueError(f"Patch size must be divisible by {2**self.depth}")
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottom(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips), strict=True):
            x = dec(torch.cat([up(x), skip], dim=1))
        out = self.head(x)
        mean, log_var = out[:, 0], out[:, 1].clamp(-10.0, 10.0)
        return mean, log_var


def enable_mc_dropout(model: nn.Module) -> None:
    """Eval mode everywhere except dropout layers (for Monte-Carlo dropout sampling)."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout | nn.Dropout2d):
            m.train()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
