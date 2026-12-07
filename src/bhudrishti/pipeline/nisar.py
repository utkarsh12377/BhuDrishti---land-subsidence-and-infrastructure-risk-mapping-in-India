"""NISAR short-record pipeline: GUNW search -> continuous 12-day chain -> AOI subsets -> stack ->
U-Net and baseline velocity on identical input.

Why a "chain": NISAR GUNW products pair each acquisition with the next one on the same track and
frame (12 days later). A displacement time series needs those pairs to join end to end. A missed
acquisition (for example the permanent data gap of 2026-07-27 to 2026-08-10) breaks the chain, and
pairs on either side cannot be tied together without an extra interferogram. So we use the longest
unbroken segment and report its length.

Maturity: VALIDATED and PROVISIONAL products may be combined into one segment, but the mix is
recorded in every output (``maturities`` attribute) so a reader can see it.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path

import numpy as np
import xarray as xr

from bhudrishti.config import REPO_ROOT, Region
from bhudrishti.data.nisar import GunwRecord, read_gunw, search_gunw
from bhudrishti.insar.masking import MaskReport, quality_mask
from bhudrishti.ml.features import ModelInput, stack_to_input

MATURITY_ORDER = ("VALIDATED", "PROVISIONAL", "BETA")
MAX_MODEL_DATES = 15  # the NISAR fine-tuning saw 5-15 dates
MAX_SPAN_DAYS = 15 * 12  # 16 slots of 12 days


@dataclass
class Segment:
    direction: str
    track: int | None
    frame: int | None
    records: list[GunwRecord] = field(default_factory=list)

    @property
    def dates(self) -> list[date]:
        return [self.records[0].reference] + [r.secondary for r in self.records]

    @property
    def pairs(self) -> list[tuple[date, date]]:
        return [(r.reference, r.secondary) for r in self.records]

    @property
    def maturities(self) -> list[str]:
        return sorted({r.maturity for r in self.records})

    @property
    def span_days(self) -> int:
        return (self.dates[-1] - self.dates[0]).days

    @property
    def tag(self) -> str:
        return f"{self.direction[:1]}{self.track or 0:03d}_F{self.frame or 0:03d}"

    def describe(self) -> str:
        return (
            f"{self.tag}: {len(self.dates)} dates ({self.dates[0]} .. {self.dates[-1]}, "
            f"{self.span_days} days), {len(self.records)} interferograms, "
            f"maturity {'+'.join(self.maturities)}"
        )


def search_by_maturity(
    region: Region,
    levels: Sequence[str] = ("VALIDATED", "PROVISIONAL"),
    search: Callable | None = None,
) -> list[GunwRecord]:
    """Search each maturity level separately so every record is tagged with its level."""
    out = []
    for level in levels:
        out += [
            replace(r, maturity=level) for r in search_gunw(region, maturity=level, search=search)
        ]
    return out


def _rank(maturity: str) -> int:
    m = maturity.upper()
    return MATURITY_ORDER.index(m) if m in MATURITY_ORDER else len(MATURITY_ORDER)


def chain_segments(records: Sequence[GunwRecord]) -> list[Segment]:
    """Group by track and frame, keep one product per pair (the most mature), and split into
    unbroken chains. Longest first."""
    groups: dict[tuple, dict[tuple[date, date], GunwRecord]] = defaultdict(dict)
    for r in records:
        if r.reference is None or r.secondary is None:
            continue
        key = (r.direction, r.track, r.frame)
        pair = (r.reference, r.secondary)
        old = groups[key].get(pair)
        if old is None or _rank(r.maturity) < _rank(old.maturity):
            groups[key][pair] = r

    segments: list[Segment] = []
    for (direction, track, frame), by_pair in groups.items():
        edges = dict(by_pair)
        # Products can overlap (a 24-day pair next to two 12-day pairs), so a simple left-to-right
        # pass would break chains that do connect. Take the longest path through the date graph,
        # remove its pairs, and repeat to list the remaining chains.
        while edges:
            path = _longest_path(edges)
            segments.append(Segment(direction, track, frame, path))
            for r in path:
                del edges[(r.reference, r.secondary)]
    return sorted(segments, key=lambda s: (-len(s.dates), -s.dates[-1].toordinal()))


def _longest_path(edges: dict[tuple[date, date], GunwRecord]) -> list[GunwRecord]:
    """Chain with the most dates (ties: more mature products, then the most recent end)."""
    incoming: dict[date, list[tuple[date, date]]] = defaultdict(list)
    for a, b in edges:
        incoming[b].append((a, b))
    nodes = sorted({d for pair in edges for d in pair})
    # score = (dates in chain, -sum of maturity ranks); prev = edge used to reach the node
    best: dict[date, tuple[tuple[int, int], tuple[date, date] | None]] = {
        d: ((1, 0), None) for d in nodes
    }
    for d in nodes:  # ascending, so every predecessor is final
        for a, b in incoming[d]:
            (n, m), _ = best[a]
            score = (n + 1, m - _rank(edges[(a, b)].maturity))
            if score > best[d][0]:
                best[d] = (score, (a, b))
    end = max(nodes, key=lambda d: (best[d][0], d))
    path = []
    while best[end][1] is not None:
        a, b = best[end][1]
        path.append(edges[(a, b)])
        end = a
    return path[::-1]


def latest_window(
    segment: Segment, max_dates: int = MAX_MODEL_DATES, max_span_days: int = MAX_SPAN_DAYS
) -> Segment:
    """The most recent part of a segment with at most ``max_dates`` dates and a span that fits
    the model's 16 twelve-day slots."""
    keep = list(segment.records[-(max_dates - 1) :])
    while len(keep) > 1 and (keep[-1].secondary - keep[0].reference).days > max_span_days:
        keep.pop(0)
    return replace(segment, records=keep)


# --- reading the AOI ------------------------------------------------------------------------


def subset_dir(region: Region, segment: Segment) -> Path:
    return REPO_ROOT / "data" / "nisar" / region.key / segment.tag


def fetch_subsets(
    region: Region,
    segment: Segment,
    open_remote: Callable[[GunwRecord], object],
    out_dir: Path | None = None,
    log=print,
) -> list[Path]:
    """Read the AOI window of every GUNW in the segment and save it as a small NetCDF file.

    ``open_remote(record)`` returns a file object (normally ``HTTPRangeFile(record.url,
    earthdata_session())``); files already saved are skipped.
    """
    out_dir = out_dir or subset_dir(region, segment)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for rec in segment.records:
        target = out_dir / f"{Path(rec.granule).stem}.nc"
        if not target.exists():
            fh = open_remote(rec)
            ds = read_gunw(fh, subset_lonlat=region.aoi)
            ds.attrs["maturity"] = rec.maturity
            ds.attrs["granule"] = rec.granule
            _to_netcdf(ds, target)
            fetched = getattr(fh, "bytes_fetched", None)
            if fetched is not None:
                log(f"  {rec.granule[:60]}...: {fetched / 1e6:.1f} MB read")
        paths.append(target)
    return paths


def _to_netcdf(ds: xr.Dataset, path: Path) -> None:
    # NetCDF3 (scipy engine) has no unsigned ints.
    ds = ds.assign(connected_components=ds.connected_components.astype("int32"))
    ds.to_netcdf(path, engine="scipy")


# --- stack ------------------------------------------------------------------------------------


@dataclass
class NisarStack:
    los: np.ndarray  # (P, H, W) metres, + towards the satellite
    coherence: np.ndarray  # (P, H, W)
    conncomp: np.ndarray  # (P, H, W)
    incidence_deg: np.ndarray  # (H, W)
    x: np.ndarray
    y: np.ndarray
    crs: str
    wavelength_m: float
    dates: list[date]
    pairs: list[tuple[date, date]]
    maturities: list[str]
    sources: list[str]


def _common_axis(axes: Sequence[np.ndarray]) -> np.ndarray:
    common = np.round(axes[0], 3)
    for a in axes[1:]:
        common = np.intersect1d(common, np.round(a, 3))
    if common.size == 0:
        raise ValueError("The interferograms do not overlap")
    return common


def stack_datasets(datasets: Sequence[xr.Dataset]) -> NisarStack:
    """Combine per-pair datasets (from ``read_gunw``) into one stack on their common grid."""
    if not datasets:
        raise ValueError("No interferograms")
    crs = {d.attrs["crs"] for d in datasets}
    if len(crs) != 1:
        raise ValueError(f"Interferograms are in different projections: {sorted(crs)}")
    xs = _common_axis([d.x.values for d in datasets])
    ys = _common_axis([d.y.values for d in datasets])[::-1]  # north-up
    aligned = [
        d.assign_coords(x=np.round(d.x.values, 3), y=np.round(d.y.values, 3)).sel(x=xs, y=ys)
        for d in datasets
    ]
    order = np.argsort([d.attrs["reference_date"] for d in aligned])
    aligned = [aligned[i] for i in order]
    pairs = [
        (
            date.fromisoformat(d.attrs["reference_date"]),
            date.fromisoformat(d.attrs["secondary_date"]),
        )
        for d in aligned
    ]
    dates = sorted({d for p in pairs for d in p})
    return NisarStack(
        los=np.stack([d.los_displacement.values for d in aligned]).astype("float64"),
        coherence=np.stack([d.coherence.values for d in aligned]).astype("float32"),
        conncomp=np.stack([d.connected_components.values for d in aligned]),
        incidence_deg=np.nanmean(np.stack([d.incidence_deg.values for d in aligned]), axis=0),
        x=xs,
        y=ys,
        crs=aligned[0].attrs["crs"],
        wavelength_m=float(aligned[0].attrs["wavelength_m"]),
        dates=dates,
        pairs=pairs,
        maturities=sorted({str(d.attrs.get("maturity", "unknown")) for d in aligned}),
        sources=[str(d.attrs.get("granule", d.attrs.get("source", ""))) for d in aligned],
    )


def load_stack(paths: Sequence[Path]) -> NisarStack:
    datasets = []
    for p in paths:
        with xr.open_dataset(p, engine="scipy") as ds:
            datasets.append(ds.load())
    return stack_datasets(datasets)


def stack_model_input(
    stack: NisarStack,
    dem: np.ndarray,
    min_coherence: float = 0.4,
    min_fraction: float = 0.7,
    n_slots: int = 16,
) -> tuple[ModelInput, np.ndarray, MaskReport]:
    """Mask low-coherence and badly unwrapped pixels, invert the chain, build the model input."""
    keep, report = quality_mask(
        stack.coherence,
        min_coherence=min_coherence,
        min_fraction=min_fraction,
        conncomp_stack=stack.conncomp,
    )
    los = np.where(keep[None], stack.los, np.nan)
    los = np.where(stack.conncomp > 0, los, np.nan)  # component 0 = not unwrapped
    model_input = stack_to_input(
        los, stack.coherence, stack.dates, stack.pairs, dem, n_slots=n_slots
    )
    model_input.valid &= keep
    return model_input, keep, report


# --- velocity -----------------------------------------------------------------------------------


def estimate_velocity(
    stack: NisarStack,
    dem: np.ndarray,
    model=None,
    mc_samples: int = 16,
    n_slots: int = 16,
    log=print,
) -> xr.Dataset:
    """Model (if given) and baseline LOS velocity in cm/yr on the same input, plus the vertical
    equivalent assuming purely vertical motion (d_v = d_LOS / cos(incidence)).

    Both maps are relative to the scene median (most ground is assumed stable); the reference
    point is applied afterwards by the caller (``bhudrishti.insar.reference``).
    """
    from bhudrishti.ml.baseline import baseline_velocity

    mi, keep, report = stack_model_input(stack, dem, n_slots=n_slots)
    log(report.describe())
    if mi.slots_used < 3:
        raise ValueError(f"Only {mi.slots_used} dates usable; need at least 3")

    cos_inc = np.cos(np.deg2rad(stack.incidence_deg))
    bl_v, bl_s = baseline_velocity(mi.x, n_slots=n_slots)
    data = {
        "baseline_los": bl_v,
        "baseline_los_std": bl_s,
        "baseline_vertical": bl_v / cos_inc,
        "baseline_vertical_std": bl_s / cos_inc,
    }
    if model is not None:
        from bhudrishti.ml.infer import predict_scene

        pred = predict_scene(model, mi.x, mc_samples=mc_samples)
        offset = np.median(pred.mean[mi.valid]) if mi.valid.any() else 0.0
        model_los = pred.mean - offset
        data.update(
            model_los=model_los,
            model_los_std=pred.total_std,
            model_los_epistemic_std=pred.epistemic_std,
            model_vertical=model_los / cos_inc,
            model_vertical_std=pred.total_std / cos_inc,
        )

    ds = xr.Dataset(
        {k: (("y", "x"), np.where(mi.valid, v, np.nan).astype("float32")) for k, v in data.items()},
        coords={"x": stack.x, "y": stack.y},
    )
    ds["valid"] = (("y", "x"), mi.valid.astype("int8"))
    ds["mean_coherence"] = (("y", "x"), np.nanmean(stack.coherence, axis=0).astype("float32"))
    ds["incidence_deg"] = (("y", "x"), stack.incidence_deg.astype("float32"))
    ds.attrs.update(
        crs=stack.crs,
        units="cm/yr",
        sign="LOS: + towards the satellite; vertical: + up (assumes no horizontal motion)",
        dates=",".join(d.isoformat() for d in stack.dates),
        n_dates=len(stack.dates),
        span_days=(stack.dates[-1] - stack.dates[0]).days,
        maturities="+".join(stack.maturities),
        model="none"
        if model is None
        else "U-Net trained on SIMULATED data (see docs/simulator.md)",
        reference="scene median (stable-majority assumption)",
        caution=(
            "Short record: a velocity from a few months mixes in seasonal motion. "
            "Compare with the Sentinel-1 long-record result before trusting it."
        ),
        mask=json.dumps(report.reasons),
    )
    return ds


def lonlat_grid(x: np.ndarray, y: np.ndarray, crs: str) -> tuple[np.ndarray, np.ndarray]:
    from pyproj import Transformer

    xx, yy = np.meshgrid(x, y)
    return Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(xx, yy)


def reference_velocity(
    ds: xr.Dataset, region: Region, exclude_radius_km: float = 5.0
) -> tuple[xr.Dataset, str]:
    """Re-reference every velocity map to one stable, coherent pixel (same rules as Sentinel-1:
    high coherence, inside ``reference_search``, at least 5 km from the known subsidence centre,
    smooth first-pass velocity). Returns the new dataset and a plain-language explanation."""
    from bhudrishti.insar.reference import apply_reference, choose_reference

    lon, lat = lonlat_grid(ds.x.values, ds.y.values, ds.attrs["crs"])
    first_pass = ds["model_los"] if "model_los" in ds else ds["baseline_los"]
    choice = choose_reference(
        ds.mean_coherence.values,
        lon,
        lat,
        valid=ds.valid.values.astype(bool),
        search_box=region.reference_search,
        exclude_centres=[region.centre],
        exclude_radius_km=exclude_radius_km,
        velocity=first_pass.values / 100.0,  # m/yr, as choose_reference expects
        min_coherence=0.7,  # L-band 12-day coherence; relaxed further if needed
    )
    out = ds.copy()
    for name in ds.data_vars:
        if name.endswith(("_los", "_vertical")):
            out[name] = (ds[name].dims, apply_reference(ds[name].values, choice.row, choice.col))
    text = choice.explain()
    out.attrs.update(reference=text, reference_lonlat=f"{choice.lon:.5f},{choice.lat:.5f}")
    return out, text


def save_velocity(ds: xr.Dataset, region: Region, tag: str, root: Path | None = None) -> Path:
    out_dir = (root or REPO_ROOT / "results") / region.key
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"nisar_{tag}_velocity.nc"
    ds.to_netcdf(path, engine="scipy")
    return path
