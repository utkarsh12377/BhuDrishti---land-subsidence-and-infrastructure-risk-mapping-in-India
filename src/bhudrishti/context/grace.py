"""Terrestrial water storage anomaly from GRACE / GRACE-FO (JPL mascon RL06.3 v04, CRI-filtered).

Collection ``TELLUS_GRAC-GRFO_MASCON_CRI_GRID_RL06.3_V4`` on PO.DAAC; one NetCDF file holds every
month (2002-04 .. 2026-10 in the file listed on 2026-12-18, 44 MB, Earthdata Login).

Read with care:

* it measures **all** water (soil moisture, surface water, groundwater), not groundwater alone;
* the native mascons are about 3 degrees (~300 km) across, much larger than Kapashera or
  Kurukshetra. It shows the regional water budget (the well-known north-west India decline),
  not anything about one neighbourhood.
"""

from __future__ import annotations

from datetime import date, timedelta

import h5py
import numpy as np

COLLECTION = ("TELLUS_GRAC-GRFO_MASCON_CRI_GRID_RL06.3_V4", "RL06.3Mv04")


def _time_axis(var) -> list[date]:
    units = var.attrs.get("units", b"")
    units = units.decode() if isinstance(units, bytes) else str(units)
    if not units.startswith("days since "):
        raise ValueError(f"Unexpected GRACE time units {units!r}")
    origin = date.fromisoformat(units[len("days since ") :][:10])
    return [origin + timedelta(days=float(v)) for v in var[()]]


def tws_series(path_or_file, bbox: tuple[float, float, float, float]) -> list[tuple[date, float]]:
    """Area-weighted mean equivalent water height (cm) over the grid cells whose centres fall in
    ``bbox``; if none do, the single nearest cell."""
    w, s, e, n = bbox
    with h5py.File(path_or_file, "r") as f:
        lat = f["lat"][()]
        lon = f["lon"][()]
        times = _time_axis(f["time"])
        var = f["lwe_thickness"]
        units = var.attrs.get("units", b"")
        units = (units.decode() if isinstance(units, bytes) else str(units)).lower()
        if units not in ("cm", "centimeters"):
            raise ValueError(f"Unexpected lwe_thickness units {units!r}")
        lon360 = np.mod(lon, 360.0)
        w360, e360 = w % 360.0, e % 360.0
        ilat = np.flatnonzero((lat >= s) & (lat <= n))
        ilon = np.flatnonzero((lon360 >= w360) & (lon360 <= e360))
        if ilat.size == 0:
            ilat = np.array([np.argmin(np.abs(lat - (s + n) / 2))])
        if ilon.size == 0:
            ilon = np.array([np.argmin(np.abs(lon360 - ((w360 + e360) / 2)))])
        block = var[:, ilat[0] : ilat[-1] + 1, ilon[0] : ilon[-1] + 1].astype(float)
        fill = var.attrs.get("_FillValue")
    if fill is not None:
        block[block == float(np.ravel(fill)[0])] = np.nan
    weights = np.cos(np.deg2rad(lat[ilat[0] : ilat[-1] + 1]))[:, None] * np.ones(block.shape[2])
    values = [float(np.nansum(b * weights) / np.sum(weights[np.isfinite(b)])) for b in block]
    return list(zip(times, values, strict=True))


def trend_cm_per_year(series: list[tuple[date, float]], start: date, end: date) -> float:
    pts = [(d, v) for d, v in series if start <= d <= end and np.isfinite(v)]
    if len(pts) < 3:
        raise ValueError("Not enough GRACE months in the window")
    t = np.array([(d - pts[0][0]).days / 365.25 for d, _ in pts])
    v = np.array([v for _, v in pts])
    return float(np.polyfit(t, v, 1)[0])
