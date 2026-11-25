"""Generate one simulated interferogram stack with its ground truth.

Output arrays are in metres of LOS displacement (+ towards the satellite), the same unit our real
pipeline produces, so models trained on simulations can be applied to C-band and L-band data
alike. Every stack is tagged ``simulated=True``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date, timedelta

import numpy as np
import xarray as xr

from bhudrishti.data.network import select_sbas_pairs
from bhudrishti.insar.phase import NISAR_L_NOMINAL_WAVELENGTH_M, SENTINEL1_WAVELENGTH_M
from bhudrishti.insar.sbas import decimal_years
from bhudrishti.sim import SIMULATED_FLAG
from bhudrishti.sim.deformation import Bowl, displacement_series, random_bowls, velocity_map
from bhudrishti.sim.fields import power_law_field, smooth_mask
from bhudrishti.sim.noise import (
    C_BAND_COHERENCE,
    L_BAND_COHERENCE,
    NoiseConfig,
    date_screens,
    pair_noise,
)


@dataclass(frozen=True)
class SensorPreset:
    name: str
    wavelength_m: float
    revisit_days: int
    incidence_deg: tuple[float, float]
    pixel_m: float
    noise: NoiseConfig


SENTINEL1 = SensorPreset(
    "sentinel1",
    SENTINEL1_WAVELENGTH_M,
    12,
    (30.0, 46.0),
    80.0,
    NoiseConfig(ionosphere_rms_m=0.001, coherence=C_BAND_COHERENCE, slant_range_m=850e3),
)
# Ionosphere: GUNW includes a phase screen that is not applied by default; 1.5 cm rms is an
# assumed residual for an uncorrected 12-day L-band pair at Delhi's latitude.
NISAR = SensorPreset(
    "nisar",
    NISAR_L_NOMINAL_WAVELENGTH_M,
    12,
    (33.0, 47.0),
    80.0,
    NoiseConfig(ionosphere_rms_m=0.015, coherence=L_BAND_COHERENCE, slant_range_m=950e3),
)
PRESETS = {p.name: p for p in (SENTINEL1, NISAR)}


@dataclass(frozen=True)
class SceneConfig:
    sensor: SensorPreset = SENTINEL1
    grid: tuple[int, int] = (64, 64)
    n_dates: int = 16
    n_dates_range: tuple[int, int] | None = None  # if set, length drawn per scene
    first_date_range: tuple[date, date] = (date(2015, 1, 1), date(2026, 1, 1))
    drop_date_probability: float = 0.05
    urban_fraction: tuple[float, float] = (0.1, 0.5)
    relief_rms_m: tuple[float, float] = (5.0, 40.0)
    n_bowls: tuple[int, int] = (0, 3)
    rate_range_m_yr: tuple[float, float] = (-0.15, -0.005)
    seasonal_fraction: float = 0.3
    accel_probability: float = 0.2
    n_neighbours: int = 3


@dataclass
class SimulatedStack:
    dates: list[date]
    pairs: list[tuple[date, date]]
    ifgs: np.ndarray  # (P, H, W) unwrapped LOS displacement, metres
    coherence: np.ndarray  # (P, H, W)
    dem: np.ndarray  # (H, W) metres
    urban: np.ndarray  # (H, W) bool
    incidence_rad: float
    true_vertical_velocity: np.ndarray  # (H, W) m/yr, the label
    true_los_velocity: np.ndarray  # (H, W) m/yr
    true_los_deformation: np.ndarray  # (T, H, W) metres, deformation only
    nuisance: np.ndarray  # (T, H, W) metres, per-date screens
    bowls: list[Bowl]
    sensor: str
    wavelength_m: float
    seed: int | None
    meta: dict = field(default_factory=lambda: {SIMULATED_FLAG: True})

    @property
    def simulated(self) -> bool:
        return bool(self.meta.get(SIMULATED_FLAG))

    def to_dataset(self) -> xr.Dataset:
        pair_ids = [f"{a:%Y%m%d}_{b:%Y%m%d}" for a, b in self.pairs]
        return xr.Dataset(
            {
                "ifgs": (("pair", "y", "x"), self.ifgs.astype("float32")),
                "coherence": (("pair", "y", "x"), self.coherence.astype("float32")),
                "dem": (("y", "x"), self.dem.astype("float32")),
                "true_vertical_velocity": (
                    ("y", "x"),
                    self.true_vertical_velocity.astype("float32"),
                ),
                "true_los_velocity": (("y", "x"), self.true_los_velocity.astype("float32")),
            },
            coords={"pair": pair_ids, "time": [np.datetime64(d) for d in self.dates]},
            attrs={
                SIMULATED_FLAG: 1,
                "WARNING": "SIMULATED DATA - not a measurement of any real place",
                "sensor": self.sensor,
                "wavelength_m": self.wavelength_m,
                "incidence_deg": float(np.rad2deg(self.incidence_rad)),
                "seed": -1 if self.seed is None else self.seed,
            },
        )


def _dates(cfg: SceneConfig, rng: np.random.Generator) -> list[date]:
    lo, hi = cfg.first_date_range
    start = lo + timedelta(days=int(rng.integers(0, max((hi - lo).days, 1))))
    n = cfg.n_dates
    if cfg.n_dates_range is not None:
        n = int(rng.integers(cfg.n_dates_range[0], cfg.n_dates_range[1] + 1))
    dates = [start + timedelta(days=cfg.sensor.revisit_days * i) for i in range(n)]
    keep = [dates[0]] + [d for d in dates[1:-1] if rng.random() >= cfg.drop_date_probability]
    return keep + [dates[-1]]


def simulate_stack(cfg: SceneConfig | None = None, seed: int | None = None) -> SimulatedStack:
    cfg = cfg or SceneConfig()
    rng = np.random.default_rng(seed)
    grid, px, sensor = cfg.grid, cfg.sensor.pixel_m, cfg.sensor

    dates = _dates(cfg, rng)
    t = decimal_years(dates)
    dem = 220.0 + power_law_field(grid, 3.0, px, rng, rms=rng.uniform(*cfg.relief_rms_m))
    urban = smooth_mask(grid, float(rng.uniform(*cfg.urban_fraction)), px, rng)
    inc = np.deg2rad(rng.uniform(*sensor.incidence_deg))

    bowls = random_bowls(
        rng,
        grid,
        n_range=cfg.n_bowls,
        rate_range_m_yr=cfg.rate_range_m_yr,
        seasonal_fraction=cfg.seasonal_fraction,
        accel_probability=cfg.accel_probability,
    )
    v_up = velocity_map(bowls, grid)
    los_def = displacement_series(bowls, grid, t) * np.cos(inc)  # vertical-only motion

    screens = date_screens(len(dates), dem, px, inc, rng, sensor.noise)
    net = select_sbas_pairs(
        dates, n_neighbours=cfg.n_neighbours, max_temporal_days=10_000, annual=False
    )
    idx = {d: i for i, d in enumerate(dates)}
    texture = 1 + 0.15 * power_law_field(grid, 2.0, px, rng)  # pixel-to-pixel coherence variation

    ifgs = np.empty((net.n_pairs, *grid))
    coh = np.empty_like(ifgs)
    signal = los_def + screens.total
    for k, (a, b) in enumerate(net.pairs):
        coh[k] = np.clip(sensor.noise.coherence.pair_coherence(urban, a, b) * texture, 0.02, 0.99)
        ifgs[k] = (
            signal[idx[b]]
            - signal[idx[a]]
            + pair_noise(coh[k], sensor.wavelength_m, rng, sensor.noise, px)
        )
    return SimulatedStack(
        dates=dates,
        pairs=net.pairs,
        ifgs=ifgs,
        coherence=coh,
        dem=dem,
        urban=urban,
        incidence_rad=float(inc),
        true_vertical_velocity=v_up,
        true_los_velocity=v_up * np.cos(inc),
        true_los_deformation=los_def,
        nuisance=screens.total,
        bowls=bowls,
        sensor=sensor.name,
        wavelength_m=sensor.wavelength_m,
        seed=seed,
    )


def nisar_config(**overrides) -> SceneConfig:
    """Short NISAR-like record: ~6 months of 12-day L-band pairs from mid-2026."""
    base = SceneConfig(
        sensor=NISAR, n_dates=15, first_date_range=(date(2026, 6, 17), date(2026, 7, 1))
    )
    return replace(base, **overrides)
