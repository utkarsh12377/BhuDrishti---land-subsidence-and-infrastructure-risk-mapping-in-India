"""Write the static website's data folder (``web/data``).

* ``regions.json``: study areas, the published benchmark, and whether real results exist;
* ``<region>/osm_lines.geojson``: railway and road lines (OpenStreetMap, ODbL);
* ``<region>/stretches.geojson``, ``hexagons.geojson``, ``meta.json``: only if the risk pipeline
  has produced them from **real** radar data;
* ``simulated/``: the simulator experiment and a risk demo on a **made-up 10 km square with local
  coordinates**, so simulated risk can never be drawn over a real place.
"""

from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np

from bhudrishti.config import REPO_ROOT, Region, load_regions
from bhudrishti.risk.osm import ATTRIBUTION, parse_overpass

WEB_DATA = REPO_ROOT / "web" / "data"
RESULTS = REPO_ROOT / "results"

PENDING_NOTE = (
    "No real velocity map yet. Sentinel-1 processing is planned (HyP3 credits await approval) and "
    "NISAR subsets need an Earthdata login. The map shows the study area, the railway and road "
    "network, and the published benchmark only."
)


def region_entry(region: Region) -> dict:
    risk = RESULTS / region.key / "risk" / "meta.json"
    entry = {
        "key": region.key,
        "name": region.name,
        "state": region.state,
        "role": region.role,
        "centre": list(region.centre),
        "aoi": list(region.aoi),
        "status": "results" if risk.exists() else "pending",
        "status_note": "" if risk.exists() else PENDING_NOTE,
    }
    if region.benchmark:
        b = region.benchmark
        entry["benchmark"] = {
            "citation": b.citation,
            "doi": b.doi,
            "rate_cm_per_year": b.rate_cm_per_year,
            "rate_is_lower_bound": b.rate_is_lower_bound,
            "component": b.component,
            "period": [d.isoformat() for d in b.period],
        }
    if risk.exists():
        entry["risk_meta"] = json.loads(risk.read_text(encoding="utf-8"))
    return entry


def export_osm(region: Region, out: Path, tolerance_m: float = 10.0) -> int:
    cache = REPO_ROOT / "data" / "osm" / f"{region.key}.json"
    if not cache.exists():
        return 0
    lines = parse_overpass(json.loads(cache.read_text(encoding="utf-8")))
    utm = lines.estimate_utm_crs()
    simple = lines.to_crs(utm)
    simple["geometry"] = simple.geometry.simplify(tolerance_m)
    simple = simple.to_crs(4326)[["asset", "subtype", "name", "ref", "geometry"]]
    out.mkdir(parents=True, exist_ok=True)
    simple.to_file(out / "osm_lines.geojson", driver="GeoJSON", COORDINATE_PRECISION=5)
    return len(simple)


def export_risk(region: Region, out: Path) -> bool:
    src = RESULTS / region.key / "risk"
    if not (src / "meta.json").exists():
        for name in ("stretches.geojson", "hexagons.geojson", "meta.json"):
            (out / name).unlink(missing_ok=True)  # never leave stale layers behind
        return False
    out.mkdir(parents=True, exist_ok=True)
    for name in ("stretches.geojson", "hexagons.geojson", "meta.json"):
        shutil.copy2(src / name, out / name)
    return True


# --- simulated demo -----------------------------------------------------------------------------


def _synthetic_lines(rng: np.random.Generator, size_m: float) -> gpd.GeoDataFrame:
    from shapely.geometry import LineString

    rows = []
    for i in range(3):
        y0, y1 = rng.uniform(0.1, 0.9, 2) * size_m
        pts = [(0.0, y0), (size_m * 0.5, (y0 + y1) / 2 + rng.normal(0, 400)), (size_m, y1)]
        rows.append(
            dict(
                asset="railway",
                subtype="rail",
                name=f"Synthetic rail {i + 1}",
                ref="",
                bridge=False,
                tunnel=False,
                geometry=LineString(pts),
            )
        )
    for i in range(4):
        x0, x1 = rng.uniform(0.05, 0.95, 2) * size_m
        rows.append(
            dict(
                asset="road",
                subtype="primary",
                name=f"Synthetic road {i + 1}",
                ref="",
                bridge=False,
                tunnel=False,
                geometry=LineString([(x0, 0.0), (x1, size_m)]),
            )
        )
    # a local metric CRS is needed by the geometry code; coordinates are exported as km offsets
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:32643")


def simulated_risk_demo(seed: int = 7, n: int = 125, px: float = 80.0) -> dict:
    from bhudrishti.risk.exposure import VelocityGrid, stretch_metrics
    from bhudrishti.risk.score import RiskConfig, score_stretches
    from bhudrishti.risk.stretches import make_stretches
    from bhudrishti.sim.deformation import random_bowls, velocity_map

    rng = np.random.default_rng(seed)
    size_m = n * px
    bowls = random_bowls(
        rng, (n, n), n_range=(3, 3), rate_range_m_yr=(-0.12, -0.02), sigma_range_px=(6.0, 16.0)
    )
    rate = velocity_map(bowls, (n, n)) * 100.0  # cm/yr, vertical
    noise = rng.normal(0, 0.3, rate.shape)
    x = px * (np.arange(n) + 0.5)
    y = size_m - px * (np.arange(n) + 0.5)
    grid = VelocityGrid(rate=rate + noise, std=np.full(rate.shape, 0.3), x=x, y=y, crs="EPSG:32643")
    lines = _synthetic_lines(rng, size_m)
    scored = score_stretches(stretch_metrics(make_stretches(lines, 500.0), grid), RiskConfig())

    def km(coords):
        return [[round(cx / 1000, 3), round(cy / 1000, 3)] for cx, cy in coords]

    stretches = [
        dict(
            id=r.stretch_id,
            name=r["name"],
            asset=r.asset,
            risk_class=r.risk_class,
            rank=None if r["rank"] is None or r["rank"] != r["rank"] else int(r["rank"]),
            p10_rate=round(float(r.p10_rate), 2),
            gradient=round(float(r.gradient), 2) if np.isfinite(r.gradient) else None,
            coords=km(r.geometry.coords),
        )
        for _, r in scored.iterrows()
    ]
    step = 5  # send a 25 x 25 thumbnail of the field
    return {
        "label": "SIMULATED: synthetic ground motion and synthetic lines on a made-up "
        f"{size_m / 1000:.0f} km square. Not a real place.",
        "size_km": size_m / 1000,
        "field": {
            "step_km": step * px / 1000,
            "values": np.round(grid.rate[::step, ::step], 2).tolist(),
        },
        "stretches": stretches,
    }


def export_simulated(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    demo = {"simulated": True, "risk_demo": simulated_risk_demo()}
    metrics = RESULTS / "simulated" / "metrics.json"
    if metrics.exists():
        demo["experiment"] = json.loads(metrics.read_text(encoding="utf-8"))
    for png in ("rmse_vs_record_length.png", "example_nisar_scene.png"):
        if (RESULTS / "simulated" / png).exists():
            shutil.copy2(RESULTS / "simulated" / png, out / png)
    (out / "demo.json").write_text(json.dumps(demo), encoding="utf-8")


def export_all(out: Path = WEB_DATA, log=print) -> None:
    out.mkdir(parents=True, exist_ok=True)
    entries = []
    for region in load_regions().values():
        entries.append(region_entry(region))
        n = export_osm(region, out / region.key)
        has_risk = export_risk(region, out / region.key)
        log(f"{region.key}: {n} OSM lines, real risk layers: {'yes' if has_risk else 'no'}")
    index = {
        "generated": date.today().isoformat(),
        "regions": entries,
        "attribution": [ATTRIBUTION],
    }
    (out / "regions.json").write_text(json.dumps(index, indent=1, default=str), encoding="utf-8")
    export_simulated(out / "simulated")
    log(f"Wrote {out}")
