"""Radar constants and phase <-> displacement conversion.

Sign convention used everywhere in BhuDrishti (the same as MintPy):

* **LOS displacement is positive towards the satellite.** Ground sinking moves the pixel away from
  the satellite, so it shows up as *negative* LOS displacement.
* **Phase increases with range** (distance to the satellite), so
  ``d_los = -wavelength / (4*pi) * phase``.

Some processors use the opposite phase sign. Readers take a ``phase_sign`` argument, and the
pipeline checks that the known Kapashera bowl comes out negative before trusting a new product
type (see ``bhudrishti.insar.checks``).
"""

from __future__ import annotations

import numpy as np

SPEED_OF_LIGHT = 299_792_458.0  # m/s
SENTINEL1_CENTER_FREQUENCY_HZ = 5.405e9
SENTINEL1_WAVELENGTH_M = SPEED_OF_LIGHT / SENTINEL1_CENTER_FREQUENCY_HZ  # ~0.05547 m
# NISAR L-band is ~24 cm. Always prefer the centerFrequency stored in each GUNW file.
NISAR_L_NOMINAL_WAVELENGTH_M = 0.24

DAYS_PER_YEAR = 365.25


def wavelength_from_frequency(freq_hz: float) -> float:
    return SPEED_OF_LIGHT / float(freq_hz)


def phase_to_los(phase_rad, wavelength_m: float, phase_sign: int = 1):
    """Unwrapped phase (radians) -> LOS displacement (metres, + towards satellite)."""
    if phase_sign not in (1, -1):
        raise ValueError("phase_sign must be +1 or -1")
    return -phase_sign * np.asarray(phase_rad) * wavelength_m / (4 * np.pi)


def los_to_phase(los_m, wavelength_m: float, phase_sign: int = 1):
    """Inverse of :func:`phase_to_los`."""
    if phase_sign not in (1, -1):
        raise ValueError("phase_sign must be +1 or -1")
    return -phase_sign * np.asarray(los_m) * 4 * np.pi / wavelength_m


def fringe_size_m(wavelength_m: float) -> float:
    """Motion along the LOS for one full 2*pi colour cycle: half a wavelength."""
    return wavelength_m / 2


def wrap(phase_rad):
    """Wrap phase into [-pi, pi)."""
    return (np.asarray(phase_rad) + np.pi) % (2 * np.pi) - np.pi


def m_per_year_to_cm_per_year(v):
    return np.asarray(v) * 100.0
