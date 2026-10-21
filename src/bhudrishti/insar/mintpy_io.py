"""Read MintPy outputs into xarray with proper map coordinates.

MintPy stores metadata as HDF5 root attributes. For geocoded data the grid is described by
``X_FIRST``/``Y_FIRST`` (outer corner of the first pixel), ``X_STEP``/``Y_STEP``, ``WIDTH``/``LENGTH``
and either ``EPSG``, ``UTM_ZONE`` (e.g. ``43N``) or degrees (``X_UNIT = degrees``).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import xarray as xr


def _attrs(h5: h5py.File) -> dict:
    out = {}
    for k, v in h5.attrs.items():
        out[k] = v.decode() if isinstance(v, bytes) else (v.item() if hasattr(v, "item") else v)
    return out


def crs_from_attrs(attrs: dict) -> str:
    if attrs.get("EPSG"):
        return f"EPSG:{int(attrs['EPSG'])}"
    if attrs.get("UTM_ZONE"):
        zone = str(attrs["UTM_ZONE"]).upper()
        number, hemi = int(zone[:-1]), zone[-1]
        return f"EPSG:{32600 + number if hemi == 'N' else 32700 + number}"
    if str(attrs.get("X_UNIT", "")).lower().startswith("deg"):
        return "EPSG:4326"
    raise ValueError("Cannot tell the coordinate system from MintPy attributes")


def grid_coords(attrs: dict) -> tuple[np.ndarray, np.ndarray]:
    """Pixel-centre x and y coordinates."""
    width, length = int(attrs["WIDTH"]), int(attrs["LENGTH"])
    x0, y0 = float(attrs["X_FIRST"]), float(attrs["Y_FIRST"])
    dx, dy = float(attrs["X_STEP"]), float(attrs["Y_STEP"])
    return x0 + dx * (np.arange(width) + 0.5), y0 + dy * (np.arange(length) + 0.5)


def _lonlat(x: np.ndarray, y: np.ndarray, crs: str) -> tuple[np.ndarray, np.ndarray]:
    xx, yy = np.meshgrid(x, y)
    if crs == "EPSG:4326":
        return xx, yy
    from pyproj import Transformer

    t = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    return t.transform(xx, yy)


def _coords(attrs: dict) -> dict:
    x, y = grid_coords(attrs)
    crs = crs_from_attrs(attrs)
    lon, lat = _lonlat(x, y, crs)
    return {"x": x, "y": y, "lon": (("y", "x"), lon), "lat": (("y", "x"), lat)}, crs


def read_velocity(path: str | Path) -> xr.Dataset:
    """``velocity.h5`` -> Dataset with velocity and its std in m/year (LOS, + towards satellite)."""
    with h5py.File(path, "r") as f:
        attrs = _attrs(f)
        data = {name: f[name][()] for name in ("velocity", "velocityStd") if name in f}
    coords, crs = _coords(attrs)
    ds = xr.Dataset(
        {k: (("y", "x"), v.astype("float32")) for k, v in data.items()},
        coords=coords,
        attrs={
            "crs": crs,
            **{k: attrs[k] for k in ("REF_LAT", "REF_LON", "REF_DATE") if k in attrs},
        },
    )
    ds["velocity"].attrs["units"] = "m/year"
    return ds


def read_timeseries(path: str | Path) -> xr.DataArray:
    """``timeseries*.h5`` -> (time, y, x) LOS displacement in metres relative to the first date."""
    with h5py.File(path, "r") as f:
        attrs = _attrs(f)
        ts = f["timeseries"][()]
        dates = [datetime.strptime(d.decode(), "%Y%m%d") for d in f["date"][()]]
    coords, crs = _coords(attrs)
    return xr.DataArray(
        ts.astype("float32"),
        dims=("time", "y", "x"),
        coords={"time": np.array(dates, dtype="datetime64[ns]"), **coords},
        attrs={"crs": crs, "units": "m"},
        name="displacement",
    )


def read_single(path: str | Path, dataset: str | None = None) -> xr.DataArray:
    """A single 2-D layer, e.g. ``temporalCoherence.h5`` or ``inputs/geometryGeo.h5:incidenceAngle``."""
    with h5py.File(path, "r") as f:
        attrs = _attrs(f)
        name = dataset or next(iter(f.keys()))
        data = f[name][()]
    coords, crs = _coords(attrs)
    return xr.DataArray(data, dims=("y", "x"), coords=coords, attrs={"crs": crs}, name=name)
