"""Synthetic ground motion: subsidence bowls with trend, seasonal swing and acceleration.

Groundwater-driven subsidence in the Indo-Gangetic plain looks like smooth, roughly elliptical
bowls a few km across, sinking steadily (Kapashera: >11 cm/yr) with a seasonal rebound after the
monsoon recharges the aquifer. Each bowl here has:

* a 2-D elliptical Gaussian shape (centre, two widths, rotation),
* a linear rate (m/yr, negative = sinking), the label the model must recover,
* a seasonal sine (amplitude, phase), which biases short records,
* an optional acceleration (m/yr^2), as when pumping increases.

All motion is vertical; LOS conversion happens in ``bhudrishti.sim.scene``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Bowl:
    row: float
    col: float
    sigma_major_px: float
    sigma_minor_px: float
    angle_rad: float
    rate_m_yr: float
    seasonal_amp_m: float = 0.0
    seasonal_phase_rad: float = 0.0
    accel_m_yr2: float = 0.0

    def shape(self, grid: tuple[int, int]) -> np.ndarray:
        """Normalised footprint, 1 at the centre."""
        rows, cols = np.mgrid[0 : grid[0], 0 : grid[1]].astype(float)
        dy, dx = rows - self.row, cols - self.col
        c, s = np.cos(self.angle_rad), np.sin(self.angle_rad)
        u = c * dx + s * dy
        v = -s * dx + c * dy
        return np.exp(-0.5 * ((u / self.sigma_major_px) ** 2 + (v / self.sigma_minor_px) ** 2))

    def displacement(self, t_years: np.ndarray) -> np.ndarray:
        """Vertical displacement at the centre (m) at times ``t_years`` since the first date."""
        t = np.asarray(t_years, dtype=float)
        return (
            self.rate_m_yr * t
            + 0.5 * self.accel_m_yr2 * t**2
            + self.seasonal_amp_m
            * (np.sin(2 * np.pi * t + self.seasonal_phase_rad) - np.sin(self.seasonal_phase_rad))
        )


def random_bowls(
    rng: np.random.Generator,
    grid: tuple[int, int],
    n_range: tuple[int, int] = (0, 3),
    rate_range_m_yr: tuple[float, float] = (-0.15, -0.005),
    sigma_range_px: tuple[float, float] = (2.0, 12.0),
    seasonal_fraction: float = 0.3,
    accel_probability: float = 0.2,
) -> list[Bowl]:
    """Random bowls. Rates are drawn log-uniformly so slow (mm/yr) bowls are as common as fast."""
    n = int(rng.integers(n_range[0], n_range[1] + 1))
    lo, hi = sorted(abs(r) for r in rate_range_m_yr)
    bowls = []
    for _ in range(n):
        rate = -float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        major = float(rng.uniform(*sigma_range_px))
        minor = major * float(rng.uniform(0.4, 1.0))
        bowls.append(
            Bowl(
                row=float(rng.uniform(0, grid[0])),
                col=float(rng.uniform(0, grid[1])),
                sigma_major_px=major,
                sigma_minor_px=minor,
                angle_rad=float(rng.uniform(0, np.pi)),
                rate_m_yr=rate,
                seasonal_amp_m=abs(rate) * seasonal_fraction * float(rng.uniform(0, 1)),
                seasonal_phase_rad=float(rng.uniform(0, 2 * np.pi)),
                accel_m_yr2=(
                    rate * float(rng.uniform(0.05, 0.3))
                    if rng.random() < accel_probability
                    else 0.0
                ),
            )
        )
    return bowls


def velocity_map(bowls: list[Bowl], grid: tuple[int, int]) -> np.ndarray:
    """The label: long-term linear vertical rate (m/yr) at every pixel."""
    out = np.zeros(grid)
    for b in bowls:
        out += b.rate_m_yr * b.shape(grid)
    return out


def displacement_series(
    bowls: list[Bowl], grid: tuple[int, int], t_years: np.ndarray
) -> np.ndarray:
    """Vertical displacement (T, rows, cols) in metres, zero at t = 0."""
    t = np.asarray(t_years, dtype=float)
    out = np.zeros((t.size, *grid))
    for b in bowls:
        out += b.displacement(t)[:, None, None] * b.shape(grid)[None]
    return out
