"""Write tiny HDF5 files laid out with the NISAR GUNW paths.

SYNTHETIC test fixtures only: they exercise the reader and pipeline, they are not real products.
"""

from __future__ import annotations

from datetime import date

import h5py
import numpy as np

from bhudrishti.data.nisar import paths
from bhudrishti.insar.phase import wavelength_from_frequency

FREQ_HZ = 1.257e9
WAVELENGTH = wavelength_from_frequency(FREQ_HZ)


def fake_gunw(
    path,
    ref: date = date(2026, 10, 21),
    sec: date = date(2026, 11, 2),
    los_m: np.ndarray | float | None = None,
    shape: tuple[int, int] = (6, 8),
    x0: float = 700000.0,
    y0: float = 3160000.0,
    coherence: float = 0.8,
    with_iono: bool = True,
    drop: str | None = None,
    fill_corner: bool = False,
):
    """``los_m`` is the LOS displacement (m, + towards the satellite) of the pair; it is stored as
    unwrapped phase with the GUNW sign (phase = -4*pi*d/lambda)."""
    p = paths()
    ny, nx = shape
    x = x0 + 80 * np.arange(nx) + 40
    y = y0 - 80 * np.arange(ny) - 40
    if los_m is None:
        phase = np.full((ny, nx), 2 * np.pi, "float32")
    else:
        phase = (-4 * np.pi / WAVELENGTH * np.broadcast_to(los_m, (ny, nx))).astype("float32")
    if fill_corner:
        phase = phase.copy()
        phase[0, 0] = -9999.0
    with h5py.File(path, "w") as f:

        def put(key, value):
            if key != drop:
                f[p[key]] = value

        put("unwrapped_phase", phase)
        if p["unwrapped_phase"] in f:
            f[p["unwrapped_phase"]].attrs["_FillValue"] = np.float32(-9999.0)
        put("coherence", np.full((ny, nx), coherence, "float32"))
        put("connected_components", np.ones((ny, nx), "uint16"))
        if with_iono:
            put("ionosphere", np.full((ny, nx), np.pi, "float32"))
        put("x", x)
        put("y", y)
        put("epsg", np.int32(32643))
        put("center_frequency", np.float64(FREQ_HZ))
        put("reference_start", np.bytes_(f"{ref.isoformat()}T00:10:00.000000"))
        put("secondary_start", np.bytes_(f"{sec.isoformat()}T00:10:00.000000"))
        put("orbit_direction", np.bytes_("Ascending"))
        heights = np.array([0.0, 500.0, 1000.0])
        cy = np.linspace(y[0] + 200, y[-1] - 200, 3)
        cx = np.linspace(x[0] - 200, x[-1] + 200, 4)
        put("incidence_cube", np.full((3, 3, 4), 37.0))
        put("cube_height", heights)
        put("cube_y", cy)
        put("cube_x", cx)
    return path
