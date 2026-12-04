"""Classical baseline computed from exactly the same input the network sees.

Steps (the MintPy-equivalent chain for a short stack, minus weather models):

1. the SBAS-inverted, median-referenced displacement slots (already in the input),
2. stratified-troposphere removal by height correlation on each date (``height_correlation``),
3. least-squares straight line through each pixel's slots -> velocity and its formal std.

On real data the full MintPy run is the baseline; this function is its stand-in on simulations and
on short NISAR windows, so model and baseline always see identical data.
"""

from __future__ import annotations

import numpy as np

from bhudrishti.insar.atmosphere import remove_height_correlation
from bhudrishti.ml.features import DEFAULT_SLOTS, SLOT_DAYS


def baseline_velocity(
    x: np.ndarray,
    n_slots: int = DEFAULT_SLOTS,
    height_correction: bool = True,
    min_coherence: float = 0.3,
) -> tuple[np.ndarray, np.ndarray]:
    """Velocity (cm/yr) and its 1-sigma from the model-input array ``x`` (C, H, W)."""
    disp = x[:n_slots].astype(float)  # cm
    # A slot is present if any pixel has data in it (a single corner pixel may be masked).
    present = x[n_slots : 2 * n_slots].reshape(n_slots, -1).max(axis=1) > 0.5
    coh, height = x[2 * n_slots], x[2 * n_slots + 1]
    disp = disp[present]
    t = np.flatnonzero(present) * SLOT_DAYS / 365.25
    if t.size < 3:
        raise ValueError("Need at least 3 dates for a velocity fit")

    if height_correction:
        dem_m = height * 100.0
        disp, _ = remove_height_correlation(disp, dem_m, mask=coh >= min_coherence)

    G = np.stack([t, np.ones_like(t)], axis=1)
    rows, cols = disp.shape[1:]
    sol, *_ = np.linalg.lstsq(G, disp.reshape(t.size, -1), rcond=None)
    resid = disp.reshape(t.size, -1) - G @ sol
    sigma2 = (resid**2).sum(axis=0) / max(t.size - 2, 1)
    std = np.sqrt(sigma2 * np.linalg.inv(G.T @ G)[0, 0])
    velocity = sol[0].reshape(rows, cols)
    return velocity - np.median(velocity), std.reshape(rows, cols)
