"""Sample a velocity map along stretches and inside hexagons.

Conventions: ``rate`` is vertical velocity in cm/yr, **negative = sinking**. ``std`` is its 1-sigma
uncertainty in cm/yr. Pixels that were masked (low coherence, water) are NaN and count against
coverage, so a stretch through decorrelated farmland is reported as "insufficient data" rather
than as "stable".
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import xarray as xr
from shapely.geometry import Polygon


@dataclass
class VelocityGrid:
    rate: np.ndarray  # (H, W) cm/yr, negative = sinking
    std: np.ndarray | None
    x: np.ndarray  # (W,) pixel-centre coordinates, metric CRS
    y: np.ndarray  # (H,)
    crs: str

    @property
    def pixel_m(self) -> float:
        return float(abs(self.x[1] - self.x[0]))

    @classmethod
    def from_dataset(cls, ds: xr.Dataset, rate: str, std: str | None = None) -> VelocityGrid:
        return cls(
            rate=ds[rate].values.astype(float),
            std=None if std is None else ds[std].values.astype(float),
            x=ds.x.values.astype(float),
            y=ds.y.values.astype(float),
            crs=ds.attrs["crs"],
        )

    def window(self, bounds) -> tuple[slice, slice]:
        minx, miny, maxx, maxy = bounds
        cols = np.flatnonzero((self.x >= minx) & (self.x <= maxx))
        rows = np.flatnonzero((self.y >= miny) & (self.y <= maxy))
        if cols.size == 0 or rows.size == 0:
            return slice(0, 0), slice(0, 0)
        return slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)

    def inside(self, geom) -> tuple[np.ndarray, np.ndarray | None, int]:
        """Values (and stds) of the pixel centres inside ``geom``, and the total pixel count."""
        rs, cs = self.window(geom.bounds)
        xx, yy = np.meshgrid(self.x[cs], self.y[rs])
        hit = shapely.contains_xy(geom, xx, yy)
        vals = self.rate[rs, cs][hit]
        stds = None if self.std is None else self.std[rs, cs][hit]
        return vals, stds, int(hit.sum())


def _nanpct(v: np.ndarray, q: float) -> float:
    return float(np.percentile(v, q)) if v.size else math.nan


def along_gradient(line, grid: VelocityGrid) -> float:
    """Robust maximum change of rate along the line, in mm/yr per 100 m.

    The centreline is sampled every pixel; each sample averages the valid pixels within one
    pixel; the 90th percentile of |difference| / distance is reported (less sensitive to a single
    noisy pixel than the maximum).
    """
    step = grid.pixel_m
    if line.length < 2 * step:
        return math.nan
    dists = np.arange(0.0, line.length + 1e-6, step)
    samples = []
    for d in dists:
        p = line.interpolate(d)
        vals, _, _ = grid.inside(p.buffer(step))
        vals = vals[np.isfinite(vals)]
        samples.append(vals.mean() if vals.size else np.nan)
    s = np.array(samples)
    ok = np.isfinite(s)
    if ok.sum() < 3:
        return math.nan
    ds = np.diff(dists[ok])
    dv = np.abs(np.diff(s[ok]))
    grad = dv / ds * 100.0 * 10.0  # cm/yr per m -> mm/yr per 100 m
    return float(np.percentile(grad, 90))


def stretch_metrics(
    stretches: gpd.GeoDataFrame, grid: VelocityGrid, buffer_m: float = 100.0
) -> gpd.GeoDataFrame:
    if str(stretches.crs) != str(grid.crs) and stretches.crs != grid.crs:
        stretches = stretches.to_crs(grid.crs)
    rows = []
    for geom in stretches.geometry:
        vals, stds, total = grid.inside(geom.buffer(buffer_m))
        ok = np.isfinite(vals)
        v = vals[ok]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rows.append(
                dict(
                    n_pixels=int(ok.sum()),
                    coverage=float(ok.sum() / total) if total else 0.0,
                    mean_rate=float(v.mean()) if v.size else math.nan,
                    p10_rate=_nanpct(v, 10),
                    min_rate=float(v.min()) if v.size else math.nan,
                    mean_std=float(np.nanmean(stds[ok]))
                    if stds is not None and v.size
                    else math.nan,
                    gradient=along_gradient(geom, grid),
                )
            )
    return gpd.GeoDataFrame(
        pd.concat([stretches.reset_index(drop=True), pd.DataFrame(rows)], axis=1),
        geometry="geometry",
        crs=stretches.crs,
    )


# --- hexagon neighbourhoods -------------------------------------------------------------------

SQRT3 = math.sqrt(3.0)


def _axial(x: np.ndarray, y: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray]:
    """Pointy-top hexagon of circumradius ``size`` containing each point (cube rounding)."""
    q = (SQRT3 / 3 * x - y / 3) / size
    r = (2 / 3 * y) / size
    cx, cz = q, r
    cy = -cx - cz
    rx, ry, rz = np.round(cx), np.round(cy), np.round(cz)
    dx, dy, dz = np.abs(rx - cx), np.abs(ry - cy), np.abs(rz - cz)
    fix_x = (dx > dy) & (dx > dz)
    fix_z = ~fix_x & (dz >= dy)
    rx = np.where(fix_x, -ry - rz, rx)
    rz = np.where(fix_z, -rx - ry, rz)
    return rx.astype(np.int64), rz.astype(np.int64)


def hexagon(q: int, r: int, size: float) -> Polygon:
    cx = size * SQRT3 * (q + r / 2)
    cy = size * 1.5 * r
    angles = np.deg2rad(30 + 60 * np.arange(6))
    return Polygon(np.column_stack([cx + size * np.cos(angles), cy + size * np.sin(angles)]))


def hex_metrics(grid: VelocityGrid, size_m: float = 300.0, min_pixels: int = 8) -> gpd.GeoDataFrame:
    """Statistics per hexagon (circumradius ``size_m``; 300 m gives ~0.23 km^2 cells)."""
    xx, yy = np.meshgrid(grid.x, grid.y)
    q, r = _axial(xx.ravel(), yy.ravel(), size_m)
    df = pd.DataFrame(
        dict(
            q=q,
            r=r,
            rate=grid.rate.ravel(),
            std=np.nan if grid.std is None else grid.std.ravel(),
        )
    )
    df["valid"] = np.isfinite(df.rate)
    agg = df.groupby(["q", "r"]).agg(
        total=("valid", "size"),
        n_pixels=("valid", "sum"),
        median_rate=("rate", "median"),
        p10_rate=("rate", lambda v: np.nanpercentile(v, 10) if np.isfinite(v).any() else np.nan),
        mean_std=("std", "mean"),
    )
    agg = agg[agg.n_pixels >= min_pixels].reset_index()
    agg["coverage"] = agg.n_pixels / agg.total
    agg["hex_id"] = [f"H{q:+05d}{r:+05d}" for q, r in zip(agg.q, agg.r, strict=True)]
    geoms = [hexagon(int(a), int(b), size_m) for a, b in zip(agg.q, agg.r, strict=True)]
    return gpd.GeoDataFrame(agg.drop(columns="total"), geometry=geoms, crs=grid.crs)
