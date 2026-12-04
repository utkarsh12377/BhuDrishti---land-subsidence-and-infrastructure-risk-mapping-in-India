from datetime import date

import numpy as np
import pytest
from gunw_fixture import fake_gunw

from bhudrishti.config import get_region
from bhudrishti.data.nisar import (
    GunwFormatError,
    dates_from_name,
    read_gunw,
    search_gunw,
    total_bytes,
)
from bhudrishti.insar.phase import wavelength_from_frequency


def test_read_gunw_converts_phase_and_keeps_metadata(tmp_path):
    f = tmp_path / "NISAR_L2_GUNW_fake.h5"
    fake_gunw(f, fill_corner=True)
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
    fake_gunw(f, drop="coherence")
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
    fake_gunw(f, fill_corner=True)
    # x centres 700040..700600, y centres 3159960..3159560
    ds = read_gunw(f, subset_xy=(700100, 3159700, 700300, 3159900))
    assert ds.sizes == {"y": 3, "x": 3}
    with pytest.raises(ValueError, match="does not overlap"):
        read_gunw(f, subset_xy=(0, 0, 10, 10))


def test_read_from_file_object(tmp_path):
    f = tmp_path / "g.h5"
    fake_gunw(f, fill_corner=True)
    with open(f, "rb") as fh:
        ds = read_gunw(fh)
    assert ds.attrs["source"] == "g.h5"
