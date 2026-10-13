"""Choose and apply the reference point.

InSAR only measures motion *relative* to one place. Whatever the reference pixel does is
subtracted from every other pixel, so a reference inside a sinking zone makes the whole map look
like it is rising. The rules (explained in ``docs/reference_point.md``):

1. High coherence (MintPy's default threshold is 0.85), and a whole window of good pixels around
   it, so one noisy pixel cannot set the zero level.
2. Far enough from known or suspected deformation (``exclude_centres``).
3. Inside the reference search box from ``configs/regions.yaml`` (ground we expect to be stable).
4. If a first-pass velocity map exists: locally smooth (small spread in the window).

If no pixel passes, the coherence threshold is relaxed in steps and the relaxation is reported.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter

EARTH_RADIUS_KM = 6371.0


def haversine_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = (
        np.deg2rad(np.asarray(v, dtype=float)) for v in (lon1, lat1, lon2, lat2)
    )
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


@dataclass(frozen=True)
class ReferenceChoice:
    row: int
    col: int
    lon: float
    lat: float
    coherence: float
    local_velocity_std: float | None
    min_coherence_used: float
    n_candidates: int
    nearest_deformation_km: float | None

    def explain(self) -> str:
        lines = [
            f"Reference pixel (row {self.row}, col {self.col}) at {self.lat:.5f} N, {self.lon:.5f} E",
            f"  window-mean coherence {self.coherence:.2f} (threshold used {self.min_coherence_used:.2f}),"
            f" chosen from {self.n_candidates} candidates",
        ]
        if self.nearest_deformation_km is not None:
            lines.append(
                f"  {self.nearest_deformation_km:.1f} km from the nearest known deformation centre"
            )
        if self.local_velocity_std is not None:
            lines.append(
                f"  first-pass velocity spread in window: {self.local_velocity_std * 100:.2f} cm/yr"
            )
        return "\n".join(lines)


def _grid(lon, lat, shape):
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    if lon.ndim == 1 and lat.ndim == 1:
        lon, lat = np.meshgrid(lon, lat)
    if lon.shape != shape or lat.shape != shape:
        raise ValueError("lon/lat must match the raster shape (or be 1-D axes)")
    return lon, lat


def choose_reference(
    coherence: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    valid: np.ndarray | None = None,
    search_box: tuple[float, float, float, float] | None = None,
    exclude_centres: Sequence[tuple[float, float]] = (),
    exclude_radius_km: float = 5.0,
    velocity: np.ndarray | None = None,
    window: int = 5,
    min_coherence: float = 0.85,
    relax_steps: Sequence[float] = (0.8, 0.75, 0.7, 0.65, 0.6),
) -> ReferenceChoice:
    coh = np.nan_to_num(np.asarray(coherence, dtype=float), nan=0.0)
    lon2, lat2 = _grid(lon, lat, coh.shape)
    base = np.ones(coh.shape, bool) if valid is None else np.asarray(valid, bool).copy()

    if search_box is not None:
        w, s, e, n = search_box
        base &= (lon2 >= w) & (lon2 <= e) & (lat2 >= s) & (lat2 <= n)

    nearest = None
    if exclude_centres:
        dists = np.stack([haversine_km(lon2, lat2, c[0], c[1]) for c in exclude_centres])
        nearest = dists.min(axis=0)
        base &= nearest >= exclude_radius_km

    vel_std = None
    if velocity is not None:
        v = np.asarray(velocity, dtype=float)
        finite = np.isfinite(v)
        v0 = np.where(finite, v, 0.0)
        mean = uniform_filter(v0, window)
        mean_sq = uniform_filter(v0**2, window)
        vel_std = np.sqrt(np.maximum(mean_sq - mean**2, 0.0))
        vel_std = np.where(uniform_filter(finite.astype(float), window) > 0.999, vel_std, np.inf)

    for threshold in (min_coherence, *relax_steps):
        if threshold > min_coherence:
            continue
        good = (coh >= threshold) & base
        # every pixel in the window must be good
        window_good = uniform_filter(good.astype(float), window, mode="constant") > 0.999
        window_coh = uniform_filter(coh, window, mode="constant")
        cand = window_good & good
        if not cand.any():
            continue
        score = np.where(cand, window_coh, -np.inf)
        if vel_std is not None:
            # trade 0.1 coherence for 1 cm/yr of local spread
            score = score - 10.0 * np.where(np.isfinite(vel_std), vel_std, 1e3)
        r, c = np.unravel_index(int(np.argmax(score)), score.shape)
        return ReferenceChoice(
            row=int(r),
            col=int(c),
            lon=float(lon2[r, c]),
            lat=float(lat2[r, c]),
            coherence=float(window_coh[r, c]),
            local_velocity_std=None if vel_std is None else float(vel_std[r, c]),
            min_coherence_used=float(threshold),
            n_candidates=int(cand.sum()),
            nearest_deformation_km=None if nearest is None else float(nearest[r, c]),
        )
    raise RuntimeError(
        "No reference pixel satisfies the rules even after relaxing coherence; widen the search "
        "box or check the coherence maps."
    )


def apply_reference(data: np.ndarray, row: int, col: int, window: int = 5) -> np.ndarray:
    """Subtract the window mean at (row, col) from every 2-D map in ``data`` (last two axes)."""
    data = np.asarray(data, dtype=float)
    h = window // 2
    patch = data[..., max(row - h, 0) : row + h + 1, max(col - h, 0) : col + h + 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN window is handled below
        ref = np.nanmean(patch, axis=(-2, -1))
    if np.any(~np.isfinite(ref)):
        raise ValueError("Reference window has no valid data in at least one map")
    return data - ref[..., None, None]
