"""Velocity map + OSM lines -> ranked stretches and hexagon neighbourhoods, exported for the website.

Input velocity is **vertical, cm/yr, negative = sinking**, on a metric (UTM) grid:

* Sentinel-1: MintPy ``velocity.h5`` of one track (LOS converted with the incidence angle);
* NISAR: the NetCDF written by ``bhudrishti nisar-run`` (model or baseline layer).

Every output carries the data source, the period, the score settings and the OSM attribution.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import xarray as xr
from shapely.geometry import box

from bhudrishti.config import REPO_ROOT, Region
from bhudrishti.risk.exposure import VelocityGrid, hex_metrics, stretch_metrics
from bhudrishti.risk.osm import ATTRIBUTION
from bhudrishti.risk.score import RiskConfig, score_hexagons, score_stretches
from bhudrishti.risk.stretches import make_stretches

STRETCH_COLUMNS = [
    "stretch_id", "asset", "subtype", "name", "ref", "bridge", "tunnel", "length_m",
    "n_pixels", "coverage", "mean_rate", "p10_rate", "min_rate", "mean_std", "gradient",
    "score", "risk_class", "confidence", "rank",
]  # fmt: skip
HEX_COLUMNS = [
    "hex_id", "n_pixels", "coverage", "median_rate", "p10_rate", "mean_std", "score",
    "risk_class", "confidence", "rank",
]  # fmt: skip


def grid_from_mintpy(work: Path) -> VelocityGrid:
    """Vertical velocity (cm/yr) from a MintPy work folder, masked by temporal coherence."""
    from bhudrishti.insar.geometry import los_to_vertical
    from bhudrishti.insar.mintpy_io import read_single, read_velocity

    vel = read_velocity(work / "velocity.h5")
    inc = np.deg2rad(read_single(work / "inputs" / "geometryGeo.h5", "incidenceAngle").values)
    mask = read_single(work / "maskTempCoh.h5").values.astype(bool)
    v_los = np.where(mask, vel.velocity.values, np.nan)
    std_los = vel.velocityStd.values if "velocityStd" in vel else None
    return VelocityGrid(
        rate=los_to_vertical(v_los, inc) * 100.0,
        std=None if std_los is None else los_to_vertical(std_los, inc) * 100.0,
        x=vel.x.values.astype(float),
        y=vel.y.values.astype(float),
        crs=vel.attrs["crs"],
    )


def grid_from_nisar(path: Path, method: str = "model") -> VelocityGrid:
    with xr.open_dataset(path, engine="scipy") as ds:
        ds = ds.load()
    if f"{method}_vertical" not in ds:
        raise KeyError(f"{path.name} has no {method}_vertical layer")
    return VelocityGrid.from_dataset(ds, f"{method}_vertical", f"{method}_vertical_std")


def _round(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = gdf.copy()
    for col in out.columns:
        if col != "geometry" and out[col].dtype.kind == "f":
            out[col] = out[col].round(3)
    out["geometry"] = out.geometry.simplify(5.0)  # metres; keeps files small
    return out


def write_geojson(gdf: gpd.GeoDataFrame, path: Path, columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [c for c in columns if c in gdf.columns]
    out = _round(gdf[cols + ["geometry"]]).to_crs(4326)
    if "rank" in out:
        out["rank"] = out["rank"].astype("float").where(out["rank"].notna(), None)
    out.to_file(path, driver="GeoJSON", COORDINATE_PRECISION=6)


def run_risk(
    region: Region,
    grid: VelocityGrid,
    lines: gpd.GeoDataFrame,
    source: dict,
    out_dir: Path | None = None,
    cfg: RiskConfig | None = None,
    stretch_m: float = 500.0,
    hex_size_m: float = 300.0,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, Path]:
    cfg = cfg or RiskConfig.load()
    out_dir = out_dir or REPO_ROOT / "results" / region.key / "risk"
    aoi = gpd.GeoSeries([box(*region.aoi)], crs=4326).to_crs(grid.crs).iloc[0]
    lines_m = lines.to_crs(grid.crs)
    lines_m = lines_m[lines_m.intersects(aoi)].copy()
    lines_m["geometry"] = lines_m.geometry.intersection(aoi)
    lines_m = lines_m[~lines_m.geometry.is_empty]

    stretches = score_stretches(
        stretch_metrics(make_stretches(lines_m, length_m=stretch_m), grid), cfg
    )
    hexes = score_hexagons(hex_metrics(grid, size_m=hex_size_m), cfg)
    hexes = hexes[hexes.intersects(aoi)]

    write_geojson(stretches, out_dir / "stretches.geojson", STRETCH_COLUMNS)
    write_geojson(hexes, out_dir / "hexagons.geojson", HEX_COLUMNS)
    top = stretches[stretches["rank"].notna()].head(50)
    top[[c for c in STRETCH_COLUMNS if c in top]].to_csv(out_dir / "top_stretches.csv", index=False)
    meta = {
        "region": region.key,
        "generated": date.today().isoformat(),
        "source": source,
        "units": "vertical velocity, cm/yr, negative = sinking",
        "stretch_length_m": stretch_m,
        "hexagon_circumradius_m": hex_size_m,
        "score_settings": cfg.describe(),
        "counts": {
            "stretches": int(len(stretches)),
            "stretches_by_class": stretches.risk_class.value_counts().to_dict(),
            "hexagons": int(len(hexes)),
            "hexagons_by_class": hexes.risk_class.value_counts().to_dict(),
        },
        "attribution": [ATTRIBUTION],
        "caution": (
            "Screening index for stretches and neighbourhoods, not an engineering assessment, "
            "and never a statement about a single building."
        ),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return stretches, hexes, out_dir
