from datetime import date

import h5py
import numpy as np
import pytest

from bhudrishti.config import get_region
from bhudrishti.data.nisar import (
    GunwFormatError,
    dates_from_name,
    paths,
    read_gunw,
    search_gunw,
    total_bytes,
)
from bhudrishti.insar.phase import wavelength_from_frequency

# A tiny HDF5 file laid out with the GUNW paths (synthetic test fixture, not a real product).


def _fake_gunw(path, with_iono=True, drop=None):
    p = paths()
    ny, nx = 6, 8
    x = 700000 + 80 * np.arange(nx) + 40
    y = 3160000 - 80 * np.arange(ny) - 40
    with h5py.File(path, "w") as f:

        def put(key, value):
            if key != drop:
                f[p[key]] = value

        phase = np.full((ny, nx), 2 * np.pi, "float32")
        phase[0, 0] = -9999.0
        put("unwrapped_phase", phase)
        if p["unwrapped_phase"] in f:
            f[p["unwrapped_phase"]].attrs["_FillValue"] = np.float32(-9999.0)
        put("coherence", np.full((ny, nx), 0.8, "float32"))
        put("connected_components", np.ones((ny, nx), "uint16"))
        if with_iono:
            put("ionosphere", np.full((ny, nx), np.pi, "float32"))
        put("x", x)
        put("y", y)
        put("epsg", np.int32(32643))
        put("center_frequency", np.float64(1.257e9))
        put("reference_start", np.bytes_("2026-10-21T00:10:00.000000"))
        put("secondary_start", np.bytes_("2026-11-02T00:10:00.000000"))
        put("orbit_direction", np.bytes_("Ascending"))
        heights = np.array([0.0, 500.0, 1000.0])
        cy = np.linspace(y[0] + 200, y[-1] - 200, 3)
        cx = np.linspace(x[0] - 200, x[-1] + 200, 4)
        put("incidence_cube", np.full((3, 3, 4), 37.0))
        put("cube_height", heights)
        put("cube_y", cy)
        put("cube_x", cx)


def test_read_gunw_converts_phase_and_keeps_metadata(tmp_path):
    f = tmp_path / "NISAR_L2_GUNW_fake.h5"
    _fake_gunw(f)
    ds = read_gunw(f)
    lam = wavelength_from_frequency(1.257e9)
    assert ds.attrs["crs"] == "EPSG:32643" and ds.attrs["wavelength_m"] == pytest.approx(lam)
    assert ds.attrs["reference_date"] == "2026-10-21" and ds.attrs["orbit_direction"] == "ASCENDING"
    # 2*pi of phase = half a wavelength away from the satellite
    assert float(ds.los_displacement[1, 1]) == pytest.approx(-lam / 2, rel=1e-5)
    assert np.isnan(ds.los_displacement[0, 0])
    np.testing.assert_allclose(ds.incidence_deg, 37.0)
    iono = read_gunw(f, apply_ionosphere=True)
    assert float(iono.los_displacement[1, 1]) == pytest.approx(-lam / 4, rel=1e-5)


def test_missing_layer_is_a_clear_error(tmp_path):
    f = tmp_path / "bad.h5"
    _fake_gunw(f, drop="coherence")
    with pytest.raises(GunwFormatError, match="coherenceMagnitude"):
        read_gunw(f)


def test_search_gunw_arguments():
    seen = {}

    def fake(**kw):
        seen.update(kw)
        return [
            {
                "sceneName": "NISAR_L2_PR_GUNW_037_034_D_074_038_2000_SH_20261021T001000_20261021T001035_20261102T001000_20261102T001035_P05036_N_F_J_001",
                "startTime": "2026-10-21T00:10:00Z",
                "stopTime": "2026-11-02T00:10:00Z",
                "flightDirection": "ASCENDING",
                "pathNumber": 12,
                "frameNumber": 40,
                "bytes": {"a.h5": {"bytes": 100, "format": "HDF5"}, "a.png": {"bytes": 23}},
                "url": "u",
            }
        ]

    recs = search_gunw(get_region("kapashera"), search=fake)
    assert seen["dataset"] == "NISAR" and seen["processingLevel"] == "GUNW"
    assert seen["dataMaturity"] == ["VALIDATED", "PROVISIONAL"]
    assert seen["start"] == "2026-06-17"
    assert recs[0].reference == date(2026, 10, 21) and recs[0].track == 12
    assert recs[0].secondary == date(2026, 11, 2) and recs[0].bytes == 123


def test_name_parsing_and_sizes():
    name = "NISAR_L2_PR_GUNW_037_034_D_074_038_2000_SH_20261201T133951_20261201T134025_20261213T133951_20261213T134026_P05036_N_F_J_001"
    assert dates_from_name(name) == (date(2026, 12, 1), date(2026, 12, 13))
    assert dates_from_name("no_times") is None
    assert total_bytes(5) == 5 and total_bytes(None) is None
    assert total_bytes({"x": {"bytes": 2}, "y": {"bytes": 3}}) == 5


def test_subset_reads_only_a_window(tmp_path):
    f = tmp_path / "g.h5"
    _fake_gunw(f)
    # x centres 700040..700600, y centres 3159960..3159560
    ds = read_gunw(f, subset_xy=(700100, 3159700, 700300, 3159900))
    assert ds.sizes == {"y": 3, "x": 3}
    with pytest.raises(ValueError, match="does not overlap"):
        read_gunw(f, subset_xy=(0, 0, 10, 10))


def test_read_from_file_object(tmp_path):
    f = tmp_path / "g.h5"
    _fake_gunw(f)
    with open(f, "rb") as fh:
        ds = read_gunw(fh)
    assert ds.attrs["source"] == "g.h5"
