"""Sanity checks run on every velocity map before it is reported."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from bhudrishti.insar.reference import haversine_km


@dataclass(frozen=True)
class AreaStats:
    n_pixels: int
    median: float
    peak: float  # most negative value after a 3x3 median filter (robust to single noisy pixels)


def area_stats(values, lon, lat, centre, radius_km: float) -> AreaStats:
    v = np.asarray(values, dtype=float)
    d = haversine_km(lon, lat, centre[0], centre[1])
    inside = (d <= radius_km) & np.isfinite(v)
    if not inside.any():
        return AreaStats(0, float("nan"), float("nan"))
    smooth = median_filter(np.where(np.isfinite(v), v, np.nan), size=3, mode="nearest")
    smooth_inside = smooth[inside]
    smooth_inside = smooth_inside[np.isfinite(smooth_inside)]
    peak = float(smooth_inside.min()) if smooth_inside.size else float(np.min(v[inside]))
    return AreaStats(int(inside.sum()), float(np.median(v[inside])), peak)


class SignConventionError(RuntimeError):
    pass


def check_subsidence_sign(velocity, lon, lat, centre, radius_km: float = 1.5) -> AreaStats:
    """The known bowl must come out negative (sinking). A positive median means a sign flip."""
    stats = area_stats(velocity, lon, lat, centre, radius_km)
    if stats.n_pixels == 0:
        raise SignConventionError("No valid pixels near the known bowl; cannot check the sign")
    if stats.median > 0:
        raise SignConventionError(
            f"Median velocity near the known bowl is +{stats.median * 100:.1f} cm/yr (rising). "
            "Check the phase sign convention of this product type before using it."
        )
    return stats


def stable_area_offset(velocity, lon, lat, centres, min_distance_km: float = 10.0) -> float:
    """Median velocity of pixels far from every deformation centre. Should be close to zero."""
    v = np.asarray(velocity, dtype=float)
    far = np.ones(v.shape, bool)
    for c in centres:
        far &= haversine_km(lon, lat, c[0], c[1]) >= min_distance_km
    far &= np.isfinite(v)
    return float(np.median(v[far])) if far.any() else float("nan")
