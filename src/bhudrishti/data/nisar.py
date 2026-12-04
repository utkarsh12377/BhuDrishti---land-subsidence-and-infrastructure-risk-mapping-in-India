"""Search and read NISAR L-band GUNW (geocoded unwrapped interferogram) products.

Facts used here (see ``docs/data_sources.md`` for sources, checked 2026-12-18):

* search: ``asf.search(dataset='NISAR', processingLevel='GUNW', dataMaturity=...)``; downloading
  needs Earthdata Login (``.netrc``);
* format: HDF5; unwrapped phase on an 80 m UTM grid; 12-day nearest-neighbour pairs; frequency A;
  HH or VV;
* HDF5 paths: taken from MintPy's ``prep_nisar.py``, which reads real GUNW files. The official spec
  (JPL D-102272) could not be read as text, so every path is checked and a missing one raises a
  clear error instead of being guessed;
* the ionospheric phase screen is included but **not applied** by default. ``read_gunw`` can
  subtract it (``apply_ionosphere=True``).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import h5py
import numpy as np
import xarray as xr

from bhudrishti.config import Region
from bhudrishti.insar.phase import phase_to_los, wavelength_from_frequency

IDENT = "/science/LSAR/identification"
GRIDS = "/science/LSAR/GUNW/grids/{freq}"
UNW = GRIDS + "/unwrappedInterferogram"
RADARGRID = "/science/LSAR/GUNW/metadata/radarGrid"


def paths(freq: str = "frequencyA", pol: str = "HH") -> dict[str, str]:
    root = UNW.format(freq=freq)
    return {
        "unwrapped_phase": f"{root}/{pol}/unwrappedPhase",
        "coherence": f"{root}/{pol}/coherenceMagnitude",
        "connected_components": f"{root}/{pol}/connectedComponents",
        "ionosphere": f"{root}/{pol}/ionospherePhaseScreen",
        "x": f"{root}/{pol}/xCoordinates",
        "y": f"{root}/{pol}/yCoordinates",
        "epsg": f"{root}/{pol}/projection",
        "mask": f"{root}/mask",
        "center_frequency": f"{GRIDS.format(freq=freq)}/centerFrequency",
        "reference_start": f"{IDENT}/referenceZeroDopplerStartTime",
        "secondary_start": f"{IDENT}/secondaryZeroDopplerStartTime",
        "orbit_direction": f"{IDENT}/orbitPassDirection",
        "incidence_cube": f"{RADARGRID}/incidenceAngle",
        "cube_height": f"{RADARGRID}/heightAboveEllipsoid",
        "cube_x": f"{RADARGRID}/xCoordinates",
        "cube_y": f"{RADARGRID}/yCoordinates",
    }


class GunwFormatError(KeyError):
    pass


@dataclass(frozen=True)
class GunwRecord:
    granule: str
    reference: date | None
    secondary: date | None
    direction: str
    track: int | None
    frame: int | None
    maturity: str
    bytes: int | None
    url: str


def _date(value) -> date | None:
    return date.fromisoformat(str(value)[:10]) if value else None


# GUNW names carry four timestamps: reference start/stop, secondary start/stop, e.g.
# ..._20261201T133951_20261201T134025_20261213T133951_20261213T134026_...
_NAME_TIMES = re.compile(r"_(\d{8})T\d{6}_(\d{8})T\d{6}_(\d{8})T\d{6}_(\d{8})T\d{6}_")


def dates_from_name(name: str) -> tuple[date, date] | None:
    m = _NAME_TIMES.search(name)
    if not m:
        return None
    ref, _, sec, _ = (datetime.strptime(g, "%Y%m%d").date() for g in m.groups())
    return ref, sec


def total_bytes(value) -> int | None:
    """``bytes`` is a number for most products but a per-file dict for NISAR."""
    if value is None:
        return None
    if isinstance(value, dict):
        return sum(
            int(v.get("bytes", 0)) if isinstance(v, dict) else int(v or 0) for v in value.values()
        )
    return int(value)


def record_from_properties(item) -> GunwRecord:
    p = item.properties if hasattr(item, "properties") else dict(item)
    name = p.get("sceneName") or p.get("fileID", "")
    from_name = dates_from_name(name)
    ref, sec = from_name if from_name else (_date(p.get("startTime")), None)
    return GunwRecord(
        granule=name,
        reference=ref,
        secondary=sec,
        direction=str(p.get("flightDirection", "")).upper(),
        track=int(p["pathNumber"]) if p.get("pathNumber") is not None else None,
        frame=int(p["frameNumber"]) if p.get("frameNumber") is not None else None,
        maturity=str(p.get("dataMaturity") or p.get("collectionName") or "unknown"),
        bytes=total_bytes(p.get("bytes")),
        url=p.get("url", ""),
    )


def search_gunw(
    region: Region,
    start: date | None = None,
    end: date | None = None,
    maturity: str | Iterable[str] | None = ("VALIDATED", "PROVISIONAL"),
    search: Callable | None = None,
) -> list[GunwRecord]:
    """GUNW products over the region AOI (search needs no login)."""
    if search is None:
        import asf_search

        search = asf_search.search
    window = region.nisar
    kwargs = dict(
        dataset="NISAR",
        processingLevel="GUNW",
        intersectsWith=region.aoi_wkt,
        start=(start or (window.start if window else date(2026, 6, 17))).isoformat(),
        end=(end or (window.end if window else date.today())).isoformat(),
    )
    if maturity:
        kwargs["dataMaturity"] = [maturity] if isinstance(maturity, str) else list(maturity)
    return sorted(
        (record_from_properties(r) for r in search(**kwargs)),
        key=lambda r: (r.reference or date.min, r.granule),
    )


def _require(f: h5py.File, key: str, path: str):
    if path not in f:
        raise GunwFormatError(
            f"GUNW file {Path(f.filename).name} has no '{path}' ({key}). The product layout may "
            "have changed; check the current NISAR GUNW specification."
        )
    return f[path]


def _scalar_str(ds) -> str:
    v = ds[()]
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.ndarray):
        v = v.ravel()[0]
        return v.decode() if isinstance(v, bytes) else str(v)
    return str(v)


def _window(x: np.ndarray, y: np.ndarray, subset_xy) -> tuple[slice, slice]:
    if subset_xy is None:
        return slice(None), slice(None)
    xmin, ymin, xmax, ymax = subset_xy
    cols = np.flatnonzero((x >= xmin) & (x <= xmax))
    rows = np.flatnonzero((y >= ymin) & (y <= ymax))
    if cols.size == 0 or rows.size == 0:
        raise ValueError("Requested subset does not overlap this GUNW frame")
    return slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)


def read_gunw(
    path,
    pol: str = "HH",
    freq: str = "frequencyA",
    apply_ionosphere: bool = False,
    phase_sign: int = 1,
    incidence_height_m: float = 220.0,
    subset_xy: tuple[float, float, float, float] | None = None,
    subset_lonlat: tuple[float, float, float, float] | None = None,
) -> xr.Dataset:
    """One GUNW file -> Dataset with LOS displacement (m, + towards satellite), coherence,
    connected components and incidence angle on the 80 m grid.

    ``path`` may be a local file or a file-like object (e.g. ``HTTPRangeFile``). With
    ``subset_xy`` (xmin, ymin, xmax, ymax in the product's UTM metres) only that window is read, so
    a remote read fetches just the HDF5 chunks covering the study area. ``subset_lonlat`` (west,
    south, east, north in degrees) does the same after converting to the product's UTM zone.
    """
    p = paths(freq, pol)
    with h5py.File(path, "r") as f:
        epsg = int(np.ravel(_require(f, "epsg", p["epsg"])[()])[0])
        if subset_lonlat is not None:
            from pyproj import Transformer

            to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
            subset_xy = to_utm.transform_bounds(*subset_lonlat)
        x_all = _require(f, "x", p["x"])[()]
        y_all = _require(f, "y", p["y"])[()]
        rs, cs = _window(x_all, y_all, subset_xy)
        x, y = x_all[cs], y_all[rs]
        phase = _require(f, "unwrapped_phase", p["unwrapped_phase"])
        fill = phase.attrs.get("_FillValue")
        phase = phase[rs, cs].astype("float64")
        if fill is not None:
            phase[phase == fill] = np.nan
        coh = _require(f, "coherence", p["coherence"])[rs, cs].astype("float32")
        cc = _require(f, "connected_components", p["connected_components"])[rs, cs]
        freq_hz = float(np.ravel(_require(f, "center_frequency", p["center_frequency"])[()])[0])
        ref = _scalar_str(_require(f, "reference_start", p["reference_start"]))
        sec = _scalar_str(_require(f, "secondary_start", p["secondary_start"]))
        direction = _scalar_str(_require(f, "orbit_direction", p["orbit_direction"])).upper()
        if apply_ionosphere:
            phase = phase - _require(f, "ionosphere", p["ionosphere"])[rs, cs]
        inc = _incidence_on_grid(f, p, x, y, incidence_height_m)

    wavelength = wavelength_from_frequency(freq_hz)
    if phase.shape != coh.shape:
        # Coherence is also published at 20 m in some layers; we only use the 80 m grid.
        raise GunwFormatError(f"Phase {phase.shape} and coherence {coh.shape} grids differ")
    return xr.Dataset(
        {
            "los_displacement": (
                ("y", "x"),
                phase_to_los(phase, wavelength, phase_sign).astype("float32"),
            ),
            "coherence": (("y", "x"), coh),
            "connected_components": (("y", "x"), cc),
            "incidence_deg": (("y", "x"), inc.astype("float32")),
        },
        coords={"x": x, "y": y},
        attrs={
            "crs": f"EPSG:{epsg}",
            "wavelength_m": wavelength,
            "reference_date": ref[:10],
            "secondary_date": sec[:10],
            "orbit_direction": direction,
            "ionosphere_applied": int(apply_ionosphere),
            "source": Path(getattr(path, "name", str(path))).name,
        },
    )


def _incidence_on_grid(f: h5py.File, p: dict, x: np.ndarray, y: np.ndarray, height: float):
    """Interpolate the coarse 3-D incidence cube (height, y, x) to the product grid at ``height``."""
    from scipy.interpolate import RegularGridInterpolator

    cube = _require(f, "incidence_cube", p["incidence_cube"])[()]
    ch = _require(f, "cube_height", p["cube_height"])[()]
    cy = _require(f, "cube_y", p["cube_y"])[()]
    cx = _require(f, "cube_x", p["cube_x"])[()]
    # RegularGridInterpolator needs ascending axes.
    if cy[0] > cy[-1]:
        cy, cube = cy[::-1], cube[:, ::-1]
    interp = RegularGridInterpolator((ch, cy, cx), cube, bounds_error=False, fill_value=None)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    pts = np.stack([np.full(xx.size, height), yy.ravel(), xx.ravel()], axis=1)
    return interp(pts).reshape(yy.shape)
