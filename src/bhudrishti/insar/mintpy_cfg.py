"""Write MintPy ``smallbaselineApp.py`` configuration files.

Key names follow MintPy's ``defaults/smallbaselineApp.cfg`` and the HyP3 file patterns follow ASF's
HyP3 + MintPy tutorial (both checked 2026-12-18, see ``docs/data_sources.md``). Anything we do not
set stays at MintPy's ``auto`` default.

Run MintPy with::

    smallbaselineApp.py <work_dir>/<name>.cfg --work-dir <work_dir>
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TROPO_METHODS = ("height_correlation", "pyaps", "gacos", "opera", "no")


@dataclass
class MintPyOptions:
    reference_lalo: tuple[float, float] | None = None  # (lat, lon) from choose_reference
    subset_lalo: tuple[float, float, float, float] | None = None  # (S, N, W, E)
    tropo_method: str = "height_correlation"
    gacos_dir: str | None = None
    weather_dir: str | None = None
    reference_min_coherence: float = 0.85
    network_coherence_based: bool = True
    network_min_coherence: float = 0.4
    min_temporal_coherence: float = 0.7
    deramp: str = "no"  # "linear" removes orbital ramps but also any broad deformation signal
    topographic_residual: bool = True
    include_conncomp: bool = False
    include_water_mask: bool = True

    def validate(self) -> None:
        if self.tropo_method not in TROPO_METHODS:
            raise ValueError(f"tropo_method must be one of {TROPO_METHODS}")
        if self.tropo_method == "gacos" and not self.gacos_dir:
            raise ValueError("gacos needs gacos_dir with downloaded *.ztd files")
        if self.deramp not in ("no", "linear", "quadratic"):
            raise ValueError("deramp must be no, linear or quadratic")
        for name in ("reference_min_coherence", "network_min_coherence", "min_temporal_coherence"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")


def _yes(flag: bool) -> str:
    return "yes" if flag else "no"


def hyp3_config_text(data_dir: str | Path, opts: MintPyOptions | None = None) -> str:
    """Config for a stack of clipped HyP3 products in ``data_dir/<product>/``."""
    opts = opts or MintPyOptions()
    opts.validate()
    d = Path(data_dir).as_posix()
    lines = [
        "## BhuDrishti MintPy configuration (generated; edit the Python options, not this file)",
        "mintpy.load.processor        = hyp3",
        f"mintpy.load.unwFile          = {d}/*/*_unw_phase_clipped.tif",
        f"mintpy.load.corFile          = {d}/*/*_corr_clipped.tif",
        f"mintpy.load.demFile          = {d}/*/*_dem_clipped.tif",
        f"mintpy.load.incAngleFile     = {d}/*/*_lv_theta_clipped.tif",
        f"mintpy.load.azAngleFile      = {d}/*/*_lv_phi_clipped.tif",
    ]
    if opts.include_water_mask:
        lines.append(f"mintpy.load.waterMaskFile    = {d}/*/*_water_mask_clipped.tif")
    if opts.include_conncomp:
        lines.append(f"mintpy.load.connCompFile     = {d}/*/*_conncomp_clipped.tif")
    lines += _common_lines(opts)
    return "\n".join(lines) + "\n"


def _common_lines(opts: MintPyOptions) -> list[str]:
    lines = []
    if opts.subset_lalo:
        s, n, w, e = opts.subset_lalo
        lines.append(f"mintpy.subset.lalo           = {s}:{n},{w}:{e}")
    lines += [
        f"mintpy.network.coherenceBased = {_yes(opts.network_coherence_based)}",
        f"mintpy.network.minCoherence  = {opts.network_min_coherence}",
    ]
    if opts.reference_lalo:
        lat, lon = opts.reference_lalo
        lines.append(f"mintpy.reference.lalo        = {lat:.6f},{lon:.6f}")
    lines += [
        f"mintpy.reference.minCoherence = {opts.reference_min_coherence}",
        f"mintpy.networkInversion.minTempCoh = {opts.min_temporal_coherence}",
        f"mintpy.troposphericDelay.method = {opts.tropo_method}",
    ]
    if opts.tropo_method == "gacos":
        lines.append(f"mintpy.troposphericDelay.gacosDir = {opts.gacos_dir}")
    if opts.tropo_method == "pyaps":
        lines.append("mintpy.troposphericDelay.weatherModel = ERA5")
        if opts.weather_dir:
            lines.append(f"mintpy.troposphericDelay.weatherDir = {opts.weather_dir}")
    lines += [
        f"mintpy.deramp                = {opts.deramp}",
        f"mintpy.topographicResidual   = {_yes(opts.topographic_residual)}",
        "mintpy.save.kmz              = no",
        "mintpy.plot                  = no",
    ]
    return lines


def write_config(path: str | Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def parse_config(text: str) -> dict[str, str]:
    """Read ``key = value`` lines back (comments and blank lines ignored)."""
    out = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            k, v = (s.strip() for s in line.split("=", 1))
            out[k] = v
    return out
