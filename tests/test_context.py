"""Context loaders, tested on SYNTHETIC files laid out like the real products."""

from datetime import date

import h5py
import numpy as np
import pandas as pd
import pytest

from bhudrishti.context.cmr import Granule, search_granules
from bhudrishti.context.grace import trend_cm_per_year, tws_series
from bhudrishti.context.rainfall import monthly_rainfall, read_aoi_total
from bhudrishti.context.wells import load_wells, well_trends

BBOX = (76.98, 28.44, 77.18, 28.62)


def _imerg(path, monthly: bool, value: float):
    lat = np.arange(27.05, 30.0, 0.1)
    lon = np.arange(76.05, 79.0, 0.1)
    with h5py.File(path, "w") as f:
        g = f.require_group("Grid") if monthly else f
        g["lat"], g["lon"] = lat, lon
        # IMERG stores (time, lon, lat)
        data = np.full((1, lon.size, lat.size), value, "float32")
        data[0, 0, 0] = -9999.9
        g["precipitation"] = data
        g["precipitation"].attrs["units"] = np.bytes_("mm/hr" if monthly else "mm/day")
        g["precipitation"].attrs["_FillValue"] = np.float32(-9999.9)
    return path


def test_imerg_units_and_layout(tmp_path):
    m = _imerg(tmp_path / "m.HDF5", monthly=True, value=0.1)
    assert read_aoi_total(m, BBOX, 30) == pytest.approx(0.1 * 24 * 30, rel=1e-5)
    d = _imerg(tmp_path / "d.nc4", monthly=False, value=4.0)
    assert read_aoi_total(d, BBOX, 1) == pytest.approx(4.0, rel=1e-6)


def test_monthly_rainfall_switches_from_final_to_late(tmp_path):
    m = _imerg(tmp_path / "m.HDF5", monthly=True, value=0.1)
    d = _imerg(tmp_path / "d.nc4", monthly=False, value=2.0)

    def fake_search(short_name, version, start, end, bbox):
        if short_name == "GPM_3IMERGM":
            return [Granule("m", date(2025, 9, 1), date(2025, 9, 30), "m", 18.0)]
        return [Granule(f"d{i}", date(2025, 10, i), date(2025, 10, i), "d", 24.0) for i in (1, 2)]

    rows = monthly_rainfall(
        BBOX,
        date(2025, 9, 1),
        date(2025, 10, 31),
        opener=lambda u: m if u == "m" else d,
        search=fake_search,
    )
    assert [r["month"] for r in rows] == [date(2025, 9, 1), date(2025, 10, 1)]
    assert rows[0]["rainfall_mm"] == pytest.approx(72.0, rel=1e-5)
    assert rows[1]["rainfall_mm"] == pytest.approx(4.0) and rows[1]["complete"] is False
    assert "Late" in rows[1]["source"]


def test_grace_series_and_trend(tmp_path):
    path = tmp_path / "grace.nc"
    lat = np.arange(-89.75, 90, 0.5)
    lon = np.arange(0.25, 360, 0.5)
    days = np.array([15.5 + 30.4 * i for i in range(48)])
    with h5py.File(path, "w") as f:
        f["lat"], f["lon"], f["time"] = lat, lon, days
        f["time"].attrs["units"] = np.bytes_("days since 2002-01-01T00:00:00Z")
        lwe = np.zeros((days.size, lat.size, lon.size), "float32")
        lwe += (-2.0 * days / 365.25)[:, None, None]  # -2 cm/yr everywhere
        f["lwe_thickness"] = lwe
        f["lwe_thickness"].attrs["units"] = np.bytes_("cm")
    series = tws_series(path, BBOX)
    assert series[0][0] == date(2002, 1, 16) and len(series) == 48
    assert trend_cm_per_year(series, date(2002, 1, 1), date(2006, 1, 1)) == pytest.approx(
        -2, rel=0.01
    )


def test_well_trends(tmp_path):
    rows = []
    for year in range(2015, 2024):
        rows.append(
            dict(
                station_code="W1",
                latitude=28.5,
                longitude=77.1,
                date=f"15-05-{year}",
                depth_to_water_m=20 + 1.5 * (year - 2015),
            )
        )
        rows.append(
            dict(
                station_code="W1",
                latitude=28.5,
                longitude=77.1,
                date=f"15-11-{year}",
                depth_to_water_m=10.0,
            )
        )  # post-monsoon ignored
    rows.append(
        dict(
            station_code="W2",
            latitude=28.5,
            longitude=77.1,
            date="15-05-2020",
            depth_to_water_m=5.0,
        )
    )
    path = tmp_path / "wells.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    trends = well_trends(load_wells(path), bbox=BBOX)
    assert list(trends.well) == ["W1"]  # W2 has too few years
    assert trends.water_table_trend_m_per_yr.iloc[0] == pytest.approx(-1.5)
    with pytest.raises(KeyError, match="column mapping"):
        load_wells(
            path,
            columns={
                "well": "nope",
                "lat": "latitude",
                "lon": "longitude",
                "date": "date",
                "depth": "depth_to_water_m",
            },
        )


def test_cmr_paging():
    class Resp:
        def __init__(self, entries, after):
            self._e, self.headers = entries, ({"CMR-Search-After": after} if after else {})

        def raise_for_status(self):
            pass

        def json(self):
            return {"feed": {"entry": self._e}}

    def entry(i):
        return {
            "title": f"g{i}",
            "time_start": "2026-01-01T00:00:00Z",
            "granule_size": "1.5",
            "links": [
                {"rel": "http://esipfed.org/ns/fedsearch/1.1/data#", "href": f"https://x/{i}"},
                {"rel": "metadata#", "href": "https://meta"},
            ],
        }

    class Session:
        calls = []

        def get(self, url, params, headers, timeout):
            self.calls.append(headers)
            return Resp([entry(0), entry(1)], "tok") if not headers else Resp([entry(2)], None)

    got = search_granules(
        "X", "1", date(2026, 1, 1), date(2026, 2, 1), BBOX, Session(), page_size=2
    )
    assert [g.url for g in got] == ["https://x/0", "https://x/1", "https://x/2"]
    assert got[0].size_mb == 1.5
