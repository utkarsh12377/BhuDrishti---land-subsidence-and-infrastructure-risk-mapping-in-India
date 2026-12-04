"""Copernicus GLO-30 DEM on any product grid (needed for the model's height channel on NISAR, whose
GUNW files carry no DEM on the 80 m grid).

Source: the public Copernicus DEM bucket on AWS Open Data (Cloud Optimized GeoTIFF, 1x1 degree
tiles, no login). Checked 2026-12-18:
https://copernicus-dem-30m.s3.amazonaws.com/readme.html

The Copernicus DEM is a surface model (it includes buildings and trees). That is fine here: it is
only used to recognise height-correlated atmospheric delay, not to measure ground height.

Attribution required when shown: "Produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and
(c) Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and
ESA; all rights reserved."
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

BUCKET_URL = "https://copernicus-dem-30m.s3.amazonaws.com"


def tile_name(lat_floor: int, lon_floor: int) -> str:
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lon_floor >= 0 else "W"
    return f"Copernicus_DSM_COG_10_{ns}{abs(lat_floor):02d}_00_{ew}{abs(lon_floor):03d}_00_DEM"


def tile_url(name: str) -> str:
    return f"/vsicurl/{BUCKET_URL}/{name}/{name}.tif"


def tiles_for_bbox(bbox: Sequence[float]) -> list[str]:
    """bbox = (west, south, east, north) in degrees -> names of the 1x1 degree tiles covering it."""
    w, s, e, n = bbox
    lats = range(math.floor(s), max(math.ceil(n), math.floor(s) + 1))
    lons = range(math.floor(w), max(math.ceil(e), math.floor(w) + 1))
    return [tile_name(la, lo) for la in lats for lo in lons]


def dem_on_grid(
    x: np.ndarray,
    y: np.ndarray,
    crs: str,
    source: Callable[[str], str] = tile_url,
    margin_deg: float = 0.01,
) -> np.ndarray:
    """Bilinear-resample the DEM onto the grid of pixel centres ``x`` (columns) and ``y`` (rows).

    ``source`` maps a tile name to something rasterio can open (default: the public HTTP COG;
    tests pass local files).
    """
    import rasterio
    from pyproj import Transformer
    from rasterio.merge import merge
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject

    x = np.asarray(x, float)
    y = np.asarray(y, float)
    dx = abs(x[1] - x[0]) if x.size > 1 else 1.0
    dy = abs(y[1] - y[0]) if y.size > 1 else 1.0
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    w, s, e, n = to_ll.transform_bounds(x.min() - dx, y.min() - dy, x.max() + dx, y.max() + dy)
    names = tiles_for_bbox((w - margin_deg, s - margin_deg, e + margin_deg, n + margin_deg))

    datasets = [rasterio.open(source(name)) for name in names]
    try:
        mosaic, transform = merge(
            datasets, bounds=(w - margin_deg, s - margin_deg, e + margin_deg, n + margin_deg)
        )
        src_crs = datasets[0].crs
    finally:
        for d in datasets:
            d.close()

    out = np.full((y.size, x.size), np.nan, dtype="float32")
    dst_transform = from_origin(x.min() - dx / 2, y.max() + dy / 2, dx, dy)
    reproject(
        mosaic[0].astype("float32"),
        out,
        src_transform=transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=crs,
        resampling=Resampling.bilinear,
        dst_nodata=np.nan,
    )
    # Rows were written north-up; flip if the product's y axis increases downward in index.
    if y.size > 1 and y[1] > y[0]:
        out = out[::-1]
    return out
