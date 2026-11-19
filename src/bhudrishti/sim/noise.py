"""Nuisance signals that hide ground motion in real interferograms.

Per-*date* screens (the same screen enters every interferogram that uses that date, so network
closure is preserved, as in real data):

* turbulent troposphere: power-law field, beta = 8/3, metres of LOS delay (non-dispersive, so the
  same in metres for C- and L-band);
* stratified troposphere: proportional to height, random coefficient per date;
* ionosphere: long-wavelength field, scales with 1/frequency^2, so it matters for NISAR L-band;
* orbital ramp: small random plane;
* DEM error: fixed height error times a per-date perpendicular baseline.

Per-*pair* terms:

* decorrelation noise from a coherence model (urban vs farmland, decay with time, monsoon loss);
* unwrapping errors: whole-cycle jumps in low-coherence patches.

The default numbers are **assumptions** chosen to be plausible for north India, not measurements.
``docs/simulator.md`` lists them and how they will be calibrated against real coherence and
residual maps once real data are processed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np

from bhudrishti.sim.fields import power_law_field, smooth_mask


@dataclass(frozen=True)
class CoherenceModel:
    """gamma(dt) = (g0 - ginf) * exp(-dt / tau) + ginf, per land-cover class."""

    urban_g0: float
    urban_ginf: float
    urban_tau_days: float
    rural_g0: float
    rural_ginf: float
    rural_tau_days: float
    monsoon_rural_factor: float  # multiplies rural coherence if either date is Jul-Sep

    def pair_coherence(self, urban: np.ndarray, d1: date, d2: date) -> np.ndarray:
        dt = abs((d2 - d1).days)
        u = (self.urban_g0 - self.urban_ginf) * np.exp(-dt / self.urban_tau_days) + self.urban_ginf
        r = (self.rural_g0 - self.rural_ginf) * np.exp(-dt / self.rural_tau_days) + self.rural_ginf
        if d1.month in (7, 8, 9) or d2.month in (7, 8, 9):
            r *= self.monsoon_rural_factor
        return np.where(urban, u, r)


C_BAND_COHERENCE = CoherenceModel(0.85, 0.55, 300, 0.70, 0.10, 24, 0.4)
L_BAND_COHERENCE = CoherenceModel(0.90, 0.65, 600, 0.80, 0.25, 90, 0.7)


@dataclass(frozen=True)
class NoiseConfig:
    turbulence_rms_m: tuple[float, float] = (0.003, 0.02)  # per-date range, drawn uniformly
    turbulence_beta: float = 8 / 3
    stratified_m_per_km: float = 0.01  # std of the per-date height coefficient
    ionosphere_rms_m: float = 0.0  # set by the sensor preset (L-band >> C-band)
    orbital_ramp_m: float = 0.002  # std of the corner-to-corner ramp per date
    dem_error_rms_m: float = 3.0
    bperp_std_m: float = 70.0
    slant_range_m: float = 850e3
    looks: int = 20
    unwrap_error_probability: float = 0.1
    coherence: CoherenceModel = field(default=C_BAND_COHERENCE)


def phase_std_from_coherence(gamma: np.ndarray, looks: int) -> np.ndarray:
    """Cramer-Rao bound on interferometric phase noise (radians) for ``looks`` looks."""
    g = np.clip(np.asarray(gamma, dtype=float), 0.05, 0.999)
    return np.sqrt((1 - g**2) / (2 * looks * g**2))


@dataclass
class DateScreens:
    """Per-date nuisance delay (T, rows, cols) in metres of LOS, and its parts for diagnostics."""

    total: np.ndarray
    turbulent: np.ndarray
    stratified: np.ndarray
    ionosphere: np.ndarray
    other: np.ndarray  # orbit ramps + DEM error


def date_screens(
    n_dates: int,
    dem: np.ndarray,
    pixel_m: float,
    incidence_rad: float,
    rng: np.random.Generator,
    cfg: NoiseConfig,
) -> DateScreens:
    grid = dem.shape
    rows, cols = np.mgrid[0 : grid[0], 0 : grid[1]].astype(float)
    xn, yn = cols / max(grid[1] - 1, 1) - 0.5, rows / max(grid[0] - 1, 1) - 0.5
    h_km = (dem - dem.mean()) / 1000.0
    dem_error = power_law_field(grid, 2.0, pixel_m, rng, rms=cfg.dem_error_rms_m)

    turb = np.empty((n_dates, *grid))
    strat = np.empty_like(turb)
    iono = np.zeros_like(turb)
    other = np.empty_like(turb)
    for i in range(n_dates):
        rms = rng.uniform(*cfg.turbulence_rms_m)
        turb[i] = power_law_field(
            grid, cfg.turbulence_beta, pixel_m, rng, rms=rms, outer_scale_m=50 * pixel_m
        )
        strat[i] = rng.normal(0, cfg.stratified_m_per_km) * h_km
        if cfg.ionosphere_rms_m > 0:
            iono[i] = power_law_field(
                grid, 3.5, pixel_m, rng, rms=cfg.ionosphere_rms_m, outer_scale_m=500 * pixel_m
            )
        ramp = rng.normal(0, cfg.orbital_ramp_m, size=2)
        bperp = rng.normal(0, cfg.bperp_std_m)
        dem_term = bperp * dem_error / (cfg.slant_range_m * np.sin(incidence_rad))
        other[i] = ramp[0] * xn + ramp[1] * yn + dem_term
    total = turb + strat + iono + other
    return DateScreens(total, turb, strat, iono, other)


def pair_noise(
    coherence: np.ndarray,
    wavelength_m: float,
    rng: np.random.Generator,
    cfg: NoiseConfig,
    pixel_m: float,
) -> np.ndarray:
    """Decorrelation noise plus occasional unwrapping errors for one interferogram (metres)."""
    sigma_phase = phase_std_from_coherence(coherence, cfg.looks)
    noise = rng.normal(size=coherence.shape) * sigma_phase * wavelength_m / (4 * np.pi)
    if rng.random() < cfg.unwrap_error_probability:
        patch = smooth_mask(coherence.shape, float(rng.uniform(0.03, 0.12)), pixel_m, rng)
        patch &= coherence < 0.35
        noise = noise + patch * rng.choice([-1.0, 1.0]) * wavelength_m / 2
    return noise
