"""Search the ASF archive for Sentinel-1 data over a study region.

Searching is free and needs no login. Two kinds of search:

* **SLC scenes** (one ~4 GB file per date) - useful to see which tracks cover the region.
* **SLC bursts** (one ~20 km slice of a sub-swath) - what we actually order from HyP3 with the
  ``INSAR_ISCE_MULTI_BURST`` job, because it costs far fewer credits than full scenes for a
  small region like Kapashera.

Everything is converted to small frozen records so the rest of the code, and the tests, never
depend on asf_search objects.
"""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from itertools import pairwise

from bhudrishti.config import Region

SearchFn = Callable[..., Iterable]


def _asf():
    try:
        import asf_search
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError("Install the data extra: pip install -e '.[data]'") from exc
    return asf_search


@dataclass(frozen=True)
class SceneRecord:
    granule: str
    acq_date: date
    start_time: str
    platform: str
    direction: str
    path: int
    frame: int
    bytes: int | None


@dataclass(frozen=True)
class BurstRecord:
    granule: str
    burst_id: str  # e.g. "027_056011_IW2": relative orbit, burst number, sub-swath
    acq_date: date
    start_time: str
    platform: str
    direction: str
    path: int
    polarization: str
    bytes: int | None

    @property
    def subswath(self) -> str:
        return self.burst_id.rsplit("_", 1)[1]

    @property
    def burst_number(self) -> int:
        return int(self.burst_id.split("_")[1])


def _props(item) -> dict:
    return item.properties if hasattr(item, "properties") else dict(item)


def scene_from_properties(item) -> SceneRecord:
    p = _props(item)
    start = str(p["startTime"])
    return SceneRecord(
        granule=p["sceneName"],
        acq_date=date.fromisoformat(start[:10]),
        start_time=start,
        platform=p["platform"],
        direction=str(p["flightDirection"]).upper(),
        path=int(p["pathNumber"]),
        frame=int(p["frameNumber"]),
        bytes=int(p["bytes"]) if p.get("bytes") else None,
    )


def burst_from_properties(item) -> BurstRecord:
    p = _props(item)
    start = str(p["startTime"])
    burst = p.get("burst") or {}
    burst_id = burst.get("fullBurstID")
    if not burst_id:
        raise ValueError(f"{p.get('sceneName')} has no burst.fullBurstID; is it a burst product?")
    return BurstRecord(
        granule=p["sceneName"],
        burst_id=burst_id,
        acq_date=date.fromisoformat(start[:10]),
        start_time=start,
        platform=p["platform"],
        direction=str(p["flightDirection"]).upper(),
        path=int(p["pathNumber"]),
        polarization=str(p.get("polarization", "")).upper(),
        bytes=int(p["bytes"]) if p.get("bytes") else None,
    )


def search_slc(
    region: Region,
    start: date | None = None,
    end: date | None = None,
    flight_direction: str | None = None,
    search: SearchFn | None = None,
) -> list[SceneRecord]:
    """IW SLC scenes intersecting the region AOI."""
    search = search or _asf().search
    # Values equal asf_search's PLATFORM.SENTINEL1, PRODUCT_TYPE.SLC and BEAMMODE.IW constants.
    kwargs = dict(
        intersectsWith=region.aoi_wkt,
        start=(start or region.s1.start).isoformat(),
        end=(end or region.s1.end).isoformat(),
        platform="SENTINEL-1",
        processingLevel="SLC",
        beamMode="IW",
    )
    if flight_direction or region.s1.flight_direction:
        kwargs["flightDirection"] = (flight_direction or region.s1.flight_direction).upper()
    return sorted((scene_from_properties(r) for r in search(**kwargs)), key=lambda r: r.start_time)


def search_bursts(
    region: Region,
    start: date | None = None,
    end: date | None = None,
    flight_direction: str | None = None,
    polarization: str = "VV",
    search: SearchFn | None = None,
) -> list[BurstRecord]:
    """SLC bursts intersecting the region AOI, single polarisation (VV by default)."""
    search = search or _asf().search
    kwargs = dict(
        dataset="SLC-BURST",  # asf_search DATASET.SLC_BURST
        intersectsWith=region.aoi_wkt,
        start=(start or region.s1.start).isoformat(),
        end=(end or region.s1.end).isoformat(),
        polarization=polarization,
    )
    if flight_direction or region.s1.flight_direction:
        kwargs["flightDirection"] = (flight_direction or region.s1.flight_direction).upper()
    records = [burst_from_properties(r) for r in search(**kwargs)]
    records = [r for r in records if r.polarization == polarization.upper()]
    return sorted(records, key=lambda r: (r.start_time, r.burst_id))


@dataclass(frozen=True)
class TrackSummary:
    direction: str
    path: int
    n_dates: int
    first: date
    last: date
    median_gap_days: float
    max_gap_days: int
    platforms: tuple[str, ...]
    total_bytes: int

    def describe(self) -> str:
        return (
            f"{self.direction:<10} track {self.path:>3}: {self.n_dates:>4} dates "
            f"{self.first} .. {self.last}, median gap {self.median_gap_days:.0f} d, "
            f"max gap {self.max_gap_days} d, {'+'.join(self.platforms)}"
        )


def summarise_tracks(records: Sequence[SceneRecord | BurstRecord]) -> list[TrackSummary]:
    """Group by (direction, relative orbit). Frames are ignored: burst IDs are stable across them."""
    groups: dict[tuple[str, int], list] = defaultdict(list)
    for r in records:
        groups[(r.direction, r.path)].append(r)

    out = []
    for (direction, path), recs in groups.items():
        dates = sorted({r.acq_date for r in recs})
        gaps = [(b - a).days for a, b in pairwise(dates)]
        out.append(
            TrackSummary(
                direction=direction,
                path=path,
                n_dates=len(dates),
                first=dates[0],
                last=dates[-1],
                median_gap_days=float(statistics.median(gaps)) if gaps else 0.0,
                max_gap_days=max(gaps) if gaps else 0,
                platforms=tuple(sorted({r.platform for r in recs})),
                total_bytes=sum(r.bytes or 0 for r in recs),
            )
        )
    return sorted(out, key=lambda s: -s.n_dates)


_BURST_ID = re.compile(r"^(\d{3})_(\d{6})_(IW[123])$")


def check_contiguous(burst_ids: Iterable[str]) -> None:
    """HyP3 multi-burst jobs need bursts that are contiguous along one path, with no gaps.

    Within a sub-swath the burst numbers must be consecutive. Neighbouring sub-swaths may be offset
    along the path by at most one burst (HyP3 burst InSAR product guide, checked 2026-12-18).
    """
    by_swath: dict[str, list[int]] = defaultdict(list)
    paths = set()
    for bid in burst_ids:
        m = _BURST_ID.match(bid)
        if not m:
            raise ValueError(f"Not a full burst ID: {bid!r}")
        paths.add(m.group(1))
        by_swath[m.group(3)].append(int(m.group(2)))
    if len(paths) != 1:
        raise ValueError(f"Bursts come from several relative orbits: {sorted(paths)}")
    if not 1 <= sum(len(v) for v in by_swath.values()) <= 15:
        raise ValueError("A multi-burst job takes between 1 and 15 bursts")
    for swath, nums in by_swath.items():
        nums.sort()
        if nums != list(range(nums[0], nums[0] + len(nums))):
            raise ValueError(f"Gap between bursts in {swath}: {nums}")
    swaths = sorted(by_swath)
    for a, b in pairwise(swaths):
        if int(b[-1]) - int(a[-1]) != 1:
            raise ValueError(f"Sub-swaths {a} and {b} are not neighbours")
        lo_a, hi_a = min(by_swath[a]), max(by_swath[a])
        lo_b, hi_b = min(by_swath[b]), max(by_swath[b])
        if abs(lo_a - lo_b) > 1 or abs(hi_a - hi_b) > 1:
            raise ValueError(f"{a} and {b} are offset by more than one burst")


@dataclass
class BurstStack:
    """One track's bursts over the AOI, with the granule names for every usable date."""

    direction: str
    path: int
    burst_ids: tuple[str, ...]
    granules: dict[date, tuple[str, ...]] = field(default_factory=dict)
    dropped_dates: list[date] = field(default_factory=list)

    @property
    def dates(self) -> list[date]:
        return sorted(self.granules)


def build_burst_stack(
    records: Sequence[BurstRecord],
    direction: str,
    path: int,
    burst_ids: Sequence[str] | None = None,
    min_fraction: float = 0.8,
) -> BurstStack:
    """Pick the bursts to process on one track and keep only dates where all of them exist.

    If ``burst_ids`` is not given, keep every burst that appears on at least ``min_fraction`` of the
    dates. Dates missing any chosen burst are dropped (and reported), so every interferogram covers
    the same ground.
    """
    recs = [r for r in records if r.direction == direction.upper() and r.path == path]
    if not recs:
        raise ValueError(f"No bursts on {direction} track {path}")

    by_date: dict[date, dict[str, str]] = defaultdict(dict)
    for r in sorted(recs, key=lambda r: r.granule):
        by_date[r.acq_date].setdefault(r.burst_id, r.granule)

    if burst_ids is None:
        counts: dict[str, int] = defaultdict(int)
        for bursts in by_date.values():
            for bid in bursts:
                counts[bid] += 1
        n = len(by_date)
        burst_ids = sorted(b for b, c in counts.items() if c >= min_fraction * n)
        if not burst_ids:
            raise ValueError("No burst appears often enough; lower min_fraction")
    burst_ids = tuple(sorted(burst_ids))
    check_contiguous(burst_ids)

    stack = BurstStack(direction=direction.upper(), path=path, burst_ids=burst_ids)
    for d, bursts in sorted(by_date.items()):
        if all(b in bursts for b in burst_ids):
            stack.granules[d] = tuple(bursts[b] for b in burst_ids)
        else:
            stack.dropped_dates.append(d)
    return stack
