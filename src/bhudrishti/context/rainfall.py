"""Monthly rainfall over a study area from GPM IMERG.

Products (NASA CMR, checked 2026-12-18):

* ``GPM_3IMERGM`` V07 - IMERG **Final** monthly, 0.1 degree, HDF5. The latest granule is
  September 2025, so it does not cover the NISAR period;
* ``GPM_3IMERGDL`` V07 - IMERG **Late** daily, 0.1 degree, NetCDF4, near-real-time (latest
  granule 2026-12-16). Used after the Final record ends, summed into months and labelled as such.

The reader does not assume units or axis order: it reads the ``units`` attribute and matches the
array shape against the lat/lon axes, and fails clearly if either is unexpected.
"""

from __future__ import annotations

import calendar
from collections.abc import Callable
from datetime import date

import h5py
import numpy as np

from bhudrishti.context.cmr import Granule, search_granules

FINAL_MONTHLY = ("GPM_3IMERGM", "07")
LATE_DAILY = ("GPM_3IMERGDL", "07")
FINAL_LAST_MONTH = date(2025, 9, 1)


def _first(f: h5py.File, names: tuple[str, ...]):
    for n in names:
        if n in f:
            return f[n]
    raise KeyError(f"None of {names} found; the IMERG file layout may have changed")


def _units(ds) -> str:
    u = ds.attrs.get("units", b"")
    return (u.decode() if isinstance(u, bytes) else str(u)).strip().lower()


def read_aoi_total(fileobj, bbox: tuple[float, float, float, float], period_days: float) -> float:
    """Area-mean rainfall total (mm) over ``bbox`` for one IMERG file covering ``period_days``."""
    w, s, e, n = bbox
    with h5py.File(fileobj, "r") as f:
        lat = _first(f, ("Grid/lat", "lat"))[()]
        lon = _first(f, ("Grid/lon", "lon"))[()]
        var = _first(f, ("Grid/precipitation", "precipitation"))
        units = _units(var)
        shape = var.shape[-2:]
        ilat = np.flatnonzero((lat >= s - 0.05) & (lat <= n + 0.05))
        ilon = np.flatnonzero((lon >= w - 0.05) & (lon <= e + 0.05))
        if ilat.size == 0 or ilon.size == 0:
            raise ValueError("Study area is outside the IMERG grid")
        la, lo = slice(ilat[0], ilat[-1] + 1), slice(ilon[0], ilon[-1] + 1)
        if shape == (lon.size, lat.size):
            block = var[0, lo, la] if var.ndim == 3 else var[lo, la]
        elif shape == (lat.size, lon.size):
            block = var[0, la, lo] if var.ndim == 3 else var[la, lo]
        else:
            raise ValueError(f"Unexpected precipitation shape {var.shape}")
        fill = var.attrs.get("_FillValue")
    block = np.asarray(block, dtype=float)
    if fill is not None:
        block[block == float(np.ravel(fill)[0])] = np.nan
    block[block < 0] = np.nan
    mean = float(np.nanmean(block))
    if units in ("mm/hr", "mm/h", "mm hr-1"):
        return mean * 24.0 * period_days
    if units in ("mm/day", "mm/d", "mm day-1"):
        return mean * period_days
    if units == "mm":
        return mean
    raise ValueError(f"Unknown IMERG units {units!r}")


def month_start(d: date) -> date:
    return date(d.year, d.month, 1)


def monthly_rainfall(
    bbox: tuple[float, float, float, float],
    start: date,
    end: date,
    opener: Callable[[str], object],
    search: Callable[..., list[Granule]] = search_granules,
) -> list[dict]:
    """[{month, rainfall_mm, source, days}] from Final monthly where available, Late daily after.

    ``opener(url)`` returns a file object (normally an ``HTTPRangeFile`` with an Earthdata
    session, so only the study-area chunks are read).
    """
    rows: list[dict] = []
    final_end = min(end, date(2025, 9, 30))
    if start <= final_end:
        for g in search(*FINAL_MONTHLY, start, final_end, bbox):
            days = calendar.monthrange(g.start.year, g.start.month)[1]
            total = read_aoi_total(opener(g.url), bbox, days)
            rows.append(
                dict(
                    month=month_start(g.start),
                    rainfall_mm=total,
                    source="IMERG Final V07 monthly",
                    days=days,
                )
            )
    late_start = max(start, date(2025, 10, 1))
    if late_start <= end:
        sums: dict[date, list[float]] = {}
        for g in search(*LATE_DAILY, late_start, end, bbox):
            sums.setdefault(month_start(g.start), []).append(read_aoi_total(opener(g.url), bbox, 1))
        for m, values in sorted(sums.items()):
            days = calendar.monthrange(m.year, m.month)[1]
            rows.append(
                dict(
                    month=m,
                    rainfall_mm=float(np.sum(values)),
                    source="IMERG Late V07 daily (near-real-time), summed",
                    days=len(values),
                    complete=len(values) == days,
                )
            )
    return rows
