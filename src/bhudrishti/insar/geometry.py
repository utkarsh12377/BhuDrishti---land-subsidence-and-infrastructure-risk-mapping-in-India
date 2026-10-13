"""Line-of-sight (LOS) geometry and conversion to vertical motion.

InSAR measures one number per pixel: motion along the line from the ground to the satellite.
If the ground motion vector is ``d = (east, north, up)`` and ``u`` is the unit vector pointing from
the ground to the satellite, then ``d_los = d . u`` (positive towards the satellite).

Two ways to get vertical motion:

1. **Vertical-only assumption** (one track): ``up = d_los / cos(incidence)``. Fine for
   groundwater subsidence, where motion is mostly vertical. Wrong where there is real horizontal
   motion, e.g. on the flanks of a deep, steep bowl.
2. **Ascending + descending decomposition**: the two tracks look from opposite sides, so east-west
   motion has opposite signs in them. Solve for (east, up) per pixel. North is dropped because
   Sentinel-1's near-polar orbits are almost blind to it.

Angle conventions supported:

* HyP3 look vectors (radians): ``lv_theta`` = elevation of the look vector, -pi/2 (down) to pi/2
  (up); ``lv_phi`` = orientation angle, counter-clockwise from east (north = pi/2).
* MintPy geometry (degrees): ``incidenceAngle`` from vertical; ``azimuthAngle`` of the
  ground-to-satellite vector, measured from north, counter-clockwise positive.
"""

from __future__ import annotations

import numpy as np


def los_unit_from_hyp3(lv_theta: np.ndarray, lv_phi: np.ndarray) -> np.ndarray:
    """ENU unit vector (ground -> satellite) from HyP3 look-vector angles, shape (3, ...)."""
    lv_theta = np.asarray(lv_theta, dtype=float)
    lv_phi = np.asarray(lv_phi, dtype=float)
    horiz = np.cos(lv_theta)
    return np.stack([horiz * np.cos(lv_phi), horiz * np.sin(lv_phi), np.sin(lv_theta)])


def incidence_from_hyp3(lv_theta: np.ndarray) -> np.ndarray:
    """Incidence angle (radians from vertical) from HyP3's look-vector elevation angle."""
    return np.pi / 2 - np.asarray(lv_theta, dtype=float)


def los_unit_from_mintpy(incidence_deg: np.ndarray, azimuth_deg: np.ndarray) -> np.ndarray:
    """ENU unit vector (ground -> satellite) from MintPy incidence and azimuth angles."""
    inc = np.deg2rad(np.asarray(incidence_deg, dtype=float))
    az = np.deg2rad(np.asarray(azimuth_deg, dtype=float))
    return np.stack([-np.sin(inc) * np.sin(az), np.sin(inc) * np.cos(az), np.cos(inc)])


def enu_to_los(east, north, up, unit: np.ndarray) -> np.ndarray:
    """Project a ground motion vector onto the LOS."""
    return unit[0] * east + unit[1] * north + unit[2] * up


def los_to_vertical(d_los: np.ndarray, incidence_rad: np.ndarray, max_incidence_deg: float = 60):
    """Vertical motion assuming there is no horizontal motion.

    The result is larger in magnitude than the LOS value by 1/cos(incidence), i.e. 1.15x at 30
    degrees and 1.39x at 44 degrees for Sentinel-1.
    """
    inc = np.asarray(incidence_rad, dtype=float)
    if np.nanmax(np.abs(np.rad2deg(inc))) > max_incidence_deg:
        raise ValueError("Incidence angle too large for a stable vertical conversion")
    return np.asarray(d_los, dtype=float) / np.cos(inc)


def decompose_asc_desc(
    d_asc: np.ndarray,
    d_desc: np.ndarray,
    unit_asc: np.ndarray,
    unit_desc: np.ndarray,
    min_conditioning: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve ``[d_asc, d_desc] = [[e_a, u_a], [e_d, u_d]] @ [east, up]`` per pixel.

    The north component is ignored (assumed zero). Pixels where the 2x2 system is close to singular
    (``|det| < min_conditioning``) or either input is NaN are returned as NaN.
    """
    d_asc = np.asarray(d_asc, dtype=float)
    d_desc = np.asarray(d_desc, dtype=float)
    ea, ua = unit_asc[0], unit_asc[2]
    ed, ud = unit_desc[0], unit_desc[2]
    det = ea * ud - ua * ed
    ok = np.abs(det) >= min_conditioning
    safe_det = np.where(ok, det, np.nan)
    east = (ud * d_asc - ua * d_desc) / safe_det
    up = (-ed * d_asc + ea * d_desc) / safe_det
    return east, up
