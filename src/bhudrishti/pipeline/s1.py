"""Sentinel-1 pipeline: plan -> (approve) -> submit -> download -> clip -> MintPy config -> compare.

Folder layout (all under ``data/`` and git-ignored)::

    data/work/<region>/<A027>/plan.json      network, budget, granule lists
    data/hyp3/<region>/<A027>/<product>/     unzipped HyP3 products
    mintpy_work/<region>_<A027>/             MintPy run directory
    results/<region>/<A027>/                 small JSON summaries (committed)
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date
from pathlib import Path

import numpy as np

from bhudrishti.config import REPO_ROOT, Region
from bhudrishti.data.budget import Budget, plan_budget
from bhudrishti.data.network import Network, select_sbas_pairs
from bhudrishti.data.s1_search import BurstStack, build_burst_stack, search_bursts

DATA = REPO_ROOT / "data"
RESULTS = REPO_ROOT / "results"
MINTPY_WORK = REPO_ROOT / "mintpy_work"


def track_tag(direction: str, path: int) -> str:
    return f"{direction.upper()[0]}{path:03d}"


def plan_path(region: Region, direction: str, path: int) -> Path:
    return DATA / "work" / region.key / track_tag(direction, path) / "plan.json"


def make_plan(
    region: Region,
    direction: str,
    path: int,
    n_neighbours: int = 3,
    max_temporal_days: int = 60,
    annual: bool = True,
    looks: str = "20x4",
    search=None,
) -> tuple[BurstStack, Network, Budget]:
    """Search bursts, build the stack and network, and estimate the cost. Submits nothing."""
    records = search_bursts(region, flight_direction=direction, search=search)
    stack = build_burst_stack(records, direction, path)
    network = select_sbas_pairs(
        stack.dates, n_neighbours=n_neighbours, max_temporal_days=max_temporal_days, annual=annual
    )
    budget = plan_budget(network.n_pairs, looks=looks, n_bursts=len(stack.burst_ids))
    return stack, network, budget


def save_plan(
    file: Path, region: Region, stack: BurstStack, network: Network, budget: Budget
) -> Path:
    file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "region": region.key,
        "direction": stack.direction,
        "path": stack.path,
        "burst_ids": list(stack.burst_ids),
        "granules": {d.isoformat(): list(g) for d, g in sorted(stack.granules.items())},
        "dropped_dates": [d.isoformat() for d in stack.dropped_dates],
        "pairs": [[a.isoformat(), b.isoformat()] for a, b in network.pairs],
        "bridges": [[a.isoformat(), b.isoformat()] for a, b in network.bridges],
        "budget": asdict(budget),
    }
    file.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return file


def load_plan(file: Path) -> tuple[str, BurstStack, Network, dict]:
    raw = json.loads(Path(file).read_text(encoding="utf-8"))
    stack = BurstStack(raw["direction"], int(raw["path"]), tuple(raw["burst_ids"]))
    stack.granules = {date.fromisoformat(d): tuple(g) for d, g in raw["granules"].items()}
    stack.dropped_dates = [date.fromisoformat(d) for d in raw["dropped_dates"]]
    net = Network(
        dates=stack.dates,
        pairs=[(date.fromisoformat(a), date.fromisoformat(b)) for a, b in raw["pairs"]],
        bridges=[(date.fromisoformat(a), date.fromisoformat(b)) for a, b in raw["bridges"]],
    )
    return raw["region"], stack, net, raw["budget"]


def prepare_mintpy(
    region: Region, direction: str, path: int, tropo_method: str = "height_correlation"
):
    """Clip downloaded products, choose the reference point and write the MintPy config."""
    from pyproj import Transformer

    from bhudrishti.insar.hyp3_io import clip_products, find_products, load_layer_stack
    from bhudrishti.insar.mintpy_cfg import MintPyOptions, hyp3_config_text, write_config
    from bhudrishti.insar.reference import choose_reference

    tag = track_tag(direction, path)
    data_dir = DATA / "hyp3" / region.key / tag
    products = find_products(data_dir)
    if len(products) < 10:
        raise RuntimeError(f"Only {len(products)} products in {data_dir}; download more first")
    clipped = clip_products(products)

    coh = load_layer_stack(clipped, "corr")
    mean_coh = np.nanmean(coh.values, axis=0)
    xx, yy = np.meshgrid(coh.x.values, coh.y.values)
    lon, lat = Transformer.from_crs(coh.attrs["crs"], "EPSG:4326", always_xy=True).transform(xx, yy)
    choice = choose_reference(
        mean_coh, lon, lat, search_box=region.reference_search, exclude_centres=[region.centre]
    )
    w, s, e, n = region.aoi
    opts = MintPyOptions(
        reference_lalo=(choice.lat, choice.lon), subset_lalo=(s, n, w, e), tropo_method=tropo_method
    )
    work = MINTPY_WORK / f"{region.key}_{tag}"
    cfg = write_config(work / f"{region.key}_{tag}.cfg", hyp3_config_text(data_dir, opts))
    out = RESULTS / region.key / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "reference_point.txt").write_text(choice.explain() + "\n", encoding="utf-8")
    return cfg, choice


def compare_run(region: Region, direction: str, path: int) -> dict:
    """Read MintPy's velocity, run the sign check and the benchmark comparison, save a summary."""
    from bhudrishti.insar.benchmark import compare_with_benchmark
    from bhudrishti.insar.checks import check_subsidence_sign, stable_area_offset
    from bhudrishti.insar.geometry import los_to_vertical
    from bhudrishti.insar.mintpy_io import read_single, read_timeseries, read_velocity

    tag = track_tag(direction, path)
    work = MINTPY_WORK / f"{region.key}_{tag}"
    vel = read_velocity(work / "velocity.h5")
    inc = np.deg2rad(read_single(work / "inputs" / "geometryGeo.h5", "incidenceAngle").values)
    mask = read_single(work / "maskTempCoh.h5").values.astype(bool)
    ts = read_timeseries(work / "timeseries.h5")
    period = (
        np.datetime64(ts.time.values[0], "D").astype(date),
        np.datetime64(ts.time.values[-1], "D").astype(date),
    )
    v_los = np.where(mask, vel.velocity.values, np.nan)
    lon, lat = vel.lon.values, vel.lat.values
    v_up = los_to_vertical(v_los, inc)

    sign = check_subsidence_sign(v_up, lon, lat, region.centre)
    summary = {
        "region": region.key,
        "track": tag,
        "period": [period[0].isoformat(), period[1].isoformat()],
        "pixels_kept": int(np.isfinite(v_los).sum()),
        "pixels_total": int(v_los.size),
        "bowl_median_vertical_cm_yr": round(sign.median * 100, 2),
        "stable_area_offset_cm_yr": round(
            stable_area_offset(v_up, lon, lat, [region.centre]) * 100, 2
        ),
        "reference": {"lat": vel.attrs.get("REF_LAT"), "lon": vel.attrs.get("REF_LON")},
    }
    if region.benchmark:
        cmp = compare_with_benchmark(region, v_los, inc, lon, lat, period)
        summary["benchmark"] = {
            "consistent": cmp.consistent(),
            "peak_los_cm_yr": round(cmp.peak_los_cm_yr, 2),
            "peak_vertical_cm_yr": round(cmp.peak_vertical_cm_yr, 2),
            "report": cmp.report(),
        }
    out = RESULTS / region.key / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary
