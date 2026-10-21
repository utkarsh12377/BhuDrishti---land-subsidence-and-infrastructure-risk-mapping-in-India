import h5py
import numpy as np
import pytest

from bhudrishti.insar.mintpy_io import (
    crs_from_attrs,
    grid_coords,
    read_single,
    read_timeseries,
    read_velocity,
)

# Small HDF5 files laid out like MintPy outputs (synthetic test fixtures).
ATTRS = {
    "WIDTH": 4,
    "LENGTH": 3,
    "X_FIRST": 700000.0,
    "Y_FIRST": 3160000.0,
    "X_STEP": 80.0,
    "Y_STEP": -80.0,
    "UTM_ZONE": "43N",
    "REF_LAT": 28.58,
    "REF_LON": 77.01,
}


def _write(path, datasets, attrs=ATTRS):
    with h5py.File(path, "w") as f:
        for k, v in attrs.items():
            f.attrs[k] = v
        for k, v in datasets.items():
            f[k] = v


def test_crs_variants():
    assert crs_from_attrs({"UTM_ZONE": "43N"}) == "EPSG:32643"
    assert crs_from_attrs({"UTM_ZONE": "43S"}) == "EPSG:32743"
    assert crs_from_attrs({"EPSG": "32644"}) == "EPSG:32644"
    assert crs_from_attrs({"X_UNIT": "degrees"}) == "EPSG:4326"
    with pytest.raises(ValueError):
        crs_from_attrs({})


def test_grid_coords_are_pixel_centres():
    x, y = grid_coords(ATTRS)
    assert x[0] == 700040 and y[0] == 3159960 and len(x) == 4 and len(y) == 3


def test_read_velocity_with_lonlat(tmp_path):
    vel = np.full((3, 4), -0.08, "float32")
    _write(tmp_path / "velocity.h5", {"velocity": vel, "velocityStd": np.full((3, 4), 0.004)})
    ds = read_velocity(tmp_path / "velocity.h5")
    assert ds.velocity.attrs["units"] == "m/year"
    assert ds.attrs["REF_LAT"] == pytest.approx(28.58)
    # 700 km easting in UTM 43N near 28.5 N is about 77.1 E
    assert 76.9 < float(ds.lon[0, 0]) < 77.3 and 28.4 < float(ds.lat[0, 0]) < 28.6


def test_read_timeseries(tmp_path):
    ts = np.zeros((2, 3, 4), "float32")
    ts[1] = -0.01
    _write(tmp_path / "ts.h5", {"timeseries": ts, "date": np.array([b"20160112", b"20160124"])})
    da = read_timeseries(tmp_path / "ts.h5")
    assert str(da.time.values[1])[:10] == "2016-01-24"
    assert float(da.isel(time=1).mean()) == pytest.approx(-0.01)


def test_read_single_named_dataset(tmp_path):
    _write(
        tmp_path / "geo.h5", {"incidenceAngle": np.full((3, 4), 39.0), "height": np.zeros((3, 4))}
    )
    assert float(read_single(tmp_path / "geo.h5", "incidenceAngle").mean()) == 39.0
