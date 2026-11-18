"""Spatially correlated random fields with a power-law spectrum.

Many natural signals have power that falls off with spatial frequency ``k`` as ``k**-beta``:
turbulent atmosphere (beta ~ 8/3, Kolmogorov turbulence; Hanssen 2001), topography (beta ~ 2-3)
and the patchiness of land cover. One generator covers all of them.
"""

from __future__ import annotations

import numpy as np


def power_law_field(
    shape: tuple[int, int],
    beta: float,
    pixel_m: float,
    rng: np.random.Generator,
    rms: float = 1.0,
    outer_scale_m: float | None = None,
) -> np.ndarray:
    """Zero-mean Gaussian random field with power spectrum ~ k**-beta, scaled to ``rms``.

    ``outer_scale_m`` flattens the spectrum at scales larger than that length, which stops a
    single huge wave from dominating a small scene.
    """
    ny, nx = shape
    ky = np.fft.fftfreq(ny, d=pixel_m)[:, None]
    kx = np.fft.rfftfreq(nx, d=pixel_m)[None, :]
    k2 = kx**2 + ky**2
    if outer_scale_m:
        k2 = k2 + (1.0 / outer_scale_m) ** 2
    with np.errstate(divide="ignore"):
        amp = np.where(k2 > 0, k2 ** (-beta / 4.0), 0.0)  # sqrt of k**-beta
    spectrum = (rng.normal(size=amp.shape) + 1j * rng.normal(size=amp.shape)) * amp
    field = np.fft.irfft2(spectrum, s=shape)
    field -= field.mean()
    std = field.std()
    return field * (rms / std) if std > 0 else field


def smooth_mask(
    shape: tuple[int, int],
    fraction: float,
    pixel_m: float,
    rng: np.random.Generator,
    beta: float = 3.0,
) -> np.ndarray:
    """Boolean patches covering ``fraction`` of the scene (e.g. built-up areas)."""
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be in [0, 1]")
    if fraction == 0:
        return np.zeros(shape, bool)
    f = power_law_field(shape, beta, pixel_m, rng, outer_scale_m=20 * pixel_m)
    return f >= np.quantile(f, 1 - fraction)
