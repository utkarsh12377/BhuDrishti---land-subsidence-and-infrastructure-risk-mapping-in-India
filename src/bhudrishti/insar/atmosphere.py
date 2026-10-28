"""Classical atmospheric corrections used by the baseline (the same ideas as MintPy's options).

* ``remove_height_correlation``: the *stratified* part of the troposphere is proportional to
  ground height, so fit ``value = a + b*height`` (or a higher-order polynomial) on each map and
  remove the height term. This is MintPy's ``troposphericDelay.method = height_correlation``.
* ``deramp``: remove a plane (or quadratic surface) per map, which takes out orbital ramps and
  very long-wavelength atmosphere. It also removes any deformation that looks like a plane, so we
  only use it on small areas where the bowl is much smaller than the scene.

Neither can remove *turbulent* atmosphere. That needs averaging many dates (SBAS) or a learned
filter, which is what the U-Net is for.
"""

from __future__ import annotations

import numpy as np


def _fit_remove(
    maps: np.ndarray,
    design_cols: list[np.ndarray],
    mask: np.ndarray | None,
    keep_cols: int = 0,
    min_pixels: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares fit of each map on the design columns; subtract all but the first
    ``keep_cols`` columns' contribution. Returns (corrected, coefficients)."""
    maps = np.asarray(maps, dtype=float)
    single = maps.ndim == 2
    stack = maps[None] if single else maps
    G_full = np.stack([c.ravel() for c in design_cols], axis=1)
    out = stack.copy()
    coefs = np.full((stack.shape[0], G_full.shape[1]), np.nan)
    base_mask = np.ones(stack.shape[1:], bool) if mask is None else np.asarray(mask, bool)
    for i, m in enumerate(stack):
        use = (base_mask & np.isfinite(m)).ravel()
        if use.sum() < max(min_pixels, G_full.shape[1] + 1):
            continue
        c, *_ = np.linalg.lstsq(G_full[use], m.ravel()[use], rcond=None)
        coefs[i] = c
        model = (G_full[:, keep_cols:] @ c[keep_cols:]).reshape(m.shape)
        out[i] = m - model
    return (out[0] if single else out), coefs


def remove_height_correlation(
    maps: np.ndarray, dem: np.ndarray, mask: np.ndarray | None = None, order: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Remove the part of each map that is a polynomial in height. Returns (corrected, coefs).

    The constant term is kept so the reference level is not disturbed. Use a mask that excludes
    the deforming area, otherwise a bowl that happens to sit low will be partly removed too.
    """
    dem = np.asarray(dem, dtype=float)
    h = (dem - np.nanmean(dem)) / 1000.0  # km, centred, for conditioning
    cols = [np.ones_like(h)] + [h**k for k in range(1, order + 1)]
    return _fit_remove(maps, cols, mask, keep_cols=1)


def deramp(
    maps: np.ndarray, mask: np.ndarray | None = None, order: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Remove a plane (order 1) or quadratic surface (order 2) from each map."""
    maps = np.asarray(maps, dtype=float)
    rows, cols = maps.shape[-2:]
    yy, xx = np.mgrid[0:rows, 0:cols].astype(float)
    yy, xx = yy / max(rows - 1, 1) - 0.5, xx / max(cols - 1, 1) - 0.5
    design = [np.ones_like(xx), xx, yy]
    if order == 2:
        design += [xx**2, yy**2, xx * yy]
    elif order != 1:
        raise ValueError("order must be 1 or 2")
    return _fit_remove(maps, design, mask, keep_cols=0)
