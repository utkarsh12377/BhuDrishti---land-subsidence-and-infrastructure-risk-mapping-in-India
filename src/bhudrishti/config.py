"""Study-region configuration loaded from ``configs/regions.yaml``."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(os.environ.get("BHUDRISHTI_ROOT", Path(__file__).resolve().parents[2]))
DEFAULT_REGIONS_FILE = REPO_ROOT / "configs" / "regions.yaml"

BBox = tuple[float, float, float, float]  # west, south, east, north (degrees)


def _bbox(values: Any, what: str) -> BBox:
    if values is None or len(values) != 4:
        raise ValueError(f"{what} must be [west, south, east, north]")
    west, south, east, north = (float(v) for v in values)
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError(f"{what} is not a valid [west, south, east, north] box: {values}")
    return west, south, east, north


@dataclass(frozen=True)
class Benchmark:
    """A published result we compare against."""

    citation: str
    doi: str
    rate_cm_per_year: float
    rate_is_lower_bound: bool
    component: str  # "los", "vertical" or "unknown"
    period: tuple[date, date]


@dataclass(frozen=True)
class Sentinel1Window:
    start: date
    end: date
    flight_direction: str | None = None


@dataclass(frozen=True)
class Region:
    key: str
    name: str
    state: str
    role: str
    centre: tuple[float, float]  # lon, lat
    aoi: BBox
    reference_search: BBox
    s1: Sentinel1Window
    benchmark: Benchmark | None = None
    s1_recent: Sentinel1Window | None = None
    nisar: Sentinel1Window | None = None  # same start/end shape; direction unused
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def aoi_wkt(self) -> str:
        w, s, e, n = self.aoi
        return f"POLYGON(({w} {s},{e} {s},{e} {n},{w} {n},{w} {s}))"


def _parse_date(value: Any) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def _region_from_dict(key: str, raw: dict[str, Any]) -> Region:
    aoi = _bbox(raw.get("aoi"), f"{key}.aoi")
    ref = _bbox(raw.get("reference_search"), f"{key}.reference_search")
    if not (ref[0] <= aoi[0] and ref[1] <= aoi[1] and ref[2] >= aoi[2] and ref[3] >= aoi[3]):
        raise ValueError(f"{key}.reference_search must contain {key}.aoi")

    s1_raw = raw.get("s1") or {}
    s1 = Sentinel1Window(
        start=_parse_date(s1_raw["start"]),
        end=_parse_date(s1_raw["end"]),
        flight_direction=s1_raw.get("flight_direction"),
    )
    if s1.end <= s1.start:
        raise ValueError(f"{key}.s1.end must be after start")

    bench = None
    if raw.get("benchmark"):
        b = raw["benchmark"]
        bench = Benchmark(
            citation=b["citation"],
            doi=b["doi"],
            rate_cm_per_year=float(b["rate_cm_per_year"]),
            rate_is_lower_bound=bool(b.get("rate_is_lower_bound", False)),
            component=str(b.get("component", "unknown")),
            period=(_parse_date(b["period"][0]), _parse_date(b["period"][1])),
        )

    def window(name: str) -> Sentinel1Window | None:
        w = raw.get(name)
        if not w:
            return None
        win = Sentinel1Window(_parse_date(w["start"]), _parse_date(w["end"]))
        if win.end <= win.start:
            raise ValueError(f"{key}.{name}.end must be after start")
        return win

    known = {"name", "state", "role", "centre", "aoi", "reference_search", "s1", "benchmark"}
    known |= {"s1_recent", "nisar"}
    return Region(
        key=key,
        name=raw["name"],
        state=raw["state"],
        role=raw["role"],
        centre=(float(raw["centre"][0]), float(raw["centre"][1])),
        aoi=aoi,
        reference_search=ref,
        s1=s1,
        benchmark=bench,
        s1_recent=window("s1_recent"),
        nisar=window("nisar"),
        extra={k: v for k, v in raw.items() if k not in known},
    )


def load_regions(path: str | Path | None = None) -> dict[str, Region]:
    """Load every region in the YAML file, validating boxes and dates."""
    path = Path(path) if path else DEFAULT_REGIONS_FILE
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return {key: _region_from_dict(key, value) for key, value in raw.items()}


def get_region(key: str, path: str | Path | None = None) -> Region:
    regions = load_regions(path)
    if key not in regions:
        raise KeyError(f"Unknown region '{key}'. Known: {', '.join(sorted(regions))}")
    return regions[key]
