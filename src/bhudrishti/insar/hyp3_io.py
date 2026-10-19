"""Find, clip and load HyP3 interferogram products (unzipped GeoTIFF folders).

Every product folder holds one GeoTIFF per layer, named ``<product>_<layer>.tif``. MintPy needs all
products on exactly the same grid, so we clip them to their common overlap first (the same step
as ASF's "HyP3 InSAR stack for time-series analysis" tutorial) and write ``*_clipped.tif`` copies.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import numpy as np
import xarray as xr

LAYERS = ("unw_phase", "corr", "conncomp", "dem", "lv_theta", "lv_phi", "water_mask", "amp")
_DATES = re.compile(r"_(\d{8})(?:T\d{6})?_(\d{8})(?:T\d{6})?_")


def _rasterio():
    import rasterio

    return rasterio


@dataclass
class Product:
    name: str
    folder: Path
    reference: date
    secondary: date
    layers: dict[str, Path] = field(default_factory=dict)

    @property
    def temporal_baseline_days(self) -> int:
        return (self.secondary - self.reference).days


def parse_dates(product_name: str) -> tuple[date, date]:
    """Reference and secondary dates from a GAMMA or ISCE burst product name."""
    m = _DATES.search(product_name + "_")
    if not m:
        raise ValueError(f"No date pair in product name {product_name!r}")
    d1, d2 = (datetime.strptime(x, "%Y%m%d").date() for x in m.groups())
    return (d1, d2) if d1 <= d2 else (d2, d1)


def find_products(root: Path, suffix: str = ".tif") -> list[Product]:
    """Every product folder under ``root`` that has an unwrapped phase layer."""
    products = []
    for unw in sorted(Path(root).glob(f"*/*_unw_phase{suffix}")):
        folder = unw.parent
        name = unw.name[: -len(f"_unw_phase{suffix}")]
        ref, sec = parse_dates(name)
        p = Product(name=name, folder=folder, reference=ref, secondary=sec)
        for layer in LAYERS:
            f = folder / f"{name}_{layer}{suffix}"
            if f.exists():
                p.layers[layer] = f
        products.append(p)
    return sorted(products, key=lambda p: (p.reference, p.secondary))


def common_overlap(paths: Iterable[Path]) -> tuple[float, float, float, float]:
    """(left, bottom, right, top) shared by all rasters; they must share CRS and pixel size."""
    rasterio = _rasterio()
    bounds, crs, res = [], None, None
    for path in paths:
        with rasterio.open(path) as src:
            if crs is None:
                crs, res = src.crs, src.res
            elif src.crs != crs:
                raise ValueError(f"{path.name} has CRS {src.crs}, expected {crs}")
            elif not np.allclose(src.res, res):
                raise ValueError(f"{path.name} has pixel size {src.res}, expected {res}")
            bounds.append(src.bounds)
    if not bounds:
        raise ValueError("No rasters given")
    left = max(b.left for b in bounds)
    bottom = max(b.bottom for b in bounds)
    right = min(b.right for b in bounds)
    top = min(b.top for b in bounds)
    if left >= right or bottom >= top:
        raise ValueError("Products do not overlap")
    return left, bottom, right, top


def clip_products(products: Sequence[Product], layers: Sequence[str] = LAYERS) -> list[Product]:
    """Write ``*_clipped.tif`` for each layer, all on the common overlap grid."""
    rasterio = _rasterio()
    from rasterio.windows import from_bounds

    overlap = common_overlap(p.layers["unw_phase"] for p in products)
    out = []
    for p in products:
        clipped = Product(p.name, p.folder, p.reference, p.secondary)
        for layer in layers:
            if layer not in p.layers:
                continue
            src_path = p.layers[layer]
            dst_path = src_path.with_name(f"{p.name}_{layer}_clipped.tif")
            with rasterio.open(src_path) as src:
                window = (
                    from_bounds(*overlap, transform=src.transform).round_offsets().round_lengths()
                )
                data = src.read(1, window=window)
                profile = src.profile | {
                    "height": data.shape[0],
                    "width": data.shape[1],
                    "transform": src.window_transform(window),
                }
            with rasterio.open(dst_path, "w", **profile) as dst:
                dst.write(data, 1)
            clipped.layers[layer] = dst_path
        out.append(clipped)
    shapes = {_shape(p.layers["unw_phase"]) for p in out}
    if len(shapes) != 1:
        raise ValueError(f"Clipped products have different shapes {shapes}; grids are not aligned")
    return out


def _shape(path: Path) -> tuple[int, int]:
    with _rasterio().open(path) as src:
        return src.height, src.width


def load_layer_stack(products: Sequence[Product], layer: str) -> xr.DataArray:
    """Stack one layer of every product into a (pair, y, x) DataArray with map coordinates."""
    rasterio = _rasterio()
    arrays, transform, crs, nodata = [], None, None, None
    for p in products:
        with rasterio.open(p.layers[layer]) as src:
            a = src.read(1).astype("float32")
            if src.nodata is not None:
                a[a == src.nodata] = np.nan
            arrays.append(a)
            transform, crs = src.transform, src.crs
            nodata = src.nodata
    data = np.stack(arrays)
    rows, cols = data.shape[1:]
    x = transform.c + transform.a * (np.arange(cols) + 0.5)
    y = transform.f + transform.e * (np.arange(rows) + 0.5)
    return xr.DataArray(
        data,
        dims=("pair", "y", "x"),
        coords={
            "pair": [f"{p.reference:%Y%m%d}_{p.secondary:%Y%m%d}" for p in products],
            "reference": ("pair", [np.datetime64(p.reference) for p in products]),
            "secondary": ("pair", [np.datetime64(p.secondary) for p in products]),
            "y": y,
            "x": x,
        },
        attrs={"layer": layer, "crs": str(crs), "nodata": nodata},
        name=layer,
    )
