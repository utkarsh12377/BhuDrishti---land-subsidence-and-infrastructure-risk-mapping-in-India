from datetime import date, timedelta
from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest
from gunw_fixture import fake_gunw
from pyproj import Transformer

from bhudrishti.data.nisar import GunwRecord
from bhudrishti.insar.reference import haversine_km
from bhudrishti.pipeline.nisar import (
    chain_segments,
    estimate_velocity,
    fetch_subsets,
    latest_window,
    load_stack,
    reference_velocity,
    save_velocity,
    search_by_maturity,
)

D0 = date(2026, 6, 17)


def rec(i, j=None, maturity="VALIDATED", track=156, direction="ASCENDING"):
    ref = D0 + timedelta(days=12 * i)
    sec = D0 + timedelta(days=12 * (j if j is not None else i + 1))
    return GunwRecord(
        f"g{track}_{i}_{maturity}", ref, sec, direction, track, 16, maturity, 1, f"u{i}"
    )


def test_chain_splits_at_gaps_and_prefers_validated():
    records = [rec(i, maturity="PROVISIONAL") for i in range(0, 3)]  # 4 dates
    records += [rec(i, maturity="PROVISIONAL") for i in range(4, 10)]  # gap, then 7 dates
    records += [rec(8), rec(9)]  # same pairs, more mature
    records += [rec(i, track=34, direction="DESCENDING") for i in range(0, 2)]
    segs = chain_segments(records)
    assert [len(s.dates) for s in segs] == [7, 4, 3]
    best = segs[0]
    assert best.dates[0] == D0 + timedelta(days=48) and best.span_days == 72
    assert best.maturities == ["PROVISIONAL", "VALIDATED"]
    assert sum(r.maturity == "VALIDATED" for r in best.records) == 2
    assert "7 dates" in best.describe() and best.tag == "A156_F016"
    short = latest_window(best, max_dates=4)
    assert len(short.dates) == 4 and short.dates[-1] == best.dates[-1]
    # A window must also fit the 16 twelve-day slots (180 days) even with fewer dates.
    long_gap = chain_segments([rec(0, 10), rec(10, 16)])[0]
    assert latest_window(long_gap).dates == [D0 + timedelta(days=120), D0 + timedelta(days=192)]


def test_overlapping_pairs_do_not_break_the_chain():
    # 0->1->2, then a 24-day pair 2->4 alongside 2->3 and 3->4 (all real patterns seen on D106).
    records = [rec(0), rec(1), rec(2, 4), rec(2), rec(3), rec(4)]
    best = chain_segments(records)[0]
    assert len(best.dates) == 6 and best.dates[-1] == D0 + timedelta(days=60)
    assert all(a.secondary == b.reference for a, b in pairwise(best.records))


def test_search_by_maturity_tags_records():
    def fake(**kw):
        level = kw["dataMaturity"][0]
        return [
            {
                "sceneName": f"X_20261021T001000_20261021T001035_20261102T001000_20261102T001035_{level}",
                "flightDirection": "ASCENDING",
                "url": "u",
            }
        ]

    from bhudrishti.config import get_region

    recs = search_by_maturity(get_region("kapashera"), search=fake)
    assert [r.maturity for r in recs] == ["VALIDATED", "PROVISIONAL"]


def _bowl(shape, rate_m_per_yr):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    r2 = (yy - shape[0] / 2) ** 2 + (xx - shape[1] / 2) ** 2
    return rate_m_per_yr * np.exp(-r2 / (2 * 3.0**2))


def test_end_to_end_on_synthetic_chain(tmp_path):
    """SYNTHETIC GUNW chain over Kapashera's UTM zone: a -10 cm/yr LOS bowl must come back."""
    region = SimpleNamespace(
        key="test",
        aoi=(77.00, 28.45, 77.20, 28.62),
        reference_search=(76.9, 28.4, 77.3, 28.7),
        centre=(77.08, 28.55),
    )
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True)
    x0, y0 = to_utm.transform(77.08, 28.55)
    shape = (32, 32)
    rate = _bowl(shape, -0.10)  # m/yr, LOS
    src = tmp_path / "src"
    src.mkdir()
    records = []
    for i in range(9):
        ref, sec = D0 + timedelta(days=12 * i), D0 + timedelta(days=12 * (i + 1))
        name = f"NISAR_fake_{i}.h5"
        # One product sits one pixel further east, to test the common-grid step.
        shift = 80.0 if i == 4 else 0.0
        fake_gunw(
            src / name,
            ref,
            sec,
            los_m=rate * 12 / 365.25,
            shape=shape,
            x0=x0 + shift,
            y0=y0,
            with_iono=False,
        )
        records.append(GunwRecord(name, ref, sec, "ASCENDING", 156, 16, "VALIDATED", 1, name))
    segment = chain_segments(records)[0]
    assert len(segment.dates) == 10

    paths = fetch_subsets(
        region,
        segment,
        lambda r: open(src / r.url, "rb"),
        tmp_path / "subsets",
        log=lambda *_: None,
    )
    assert all(p.exists() for p in paths)
    stack = load_stack(paths)
    assert stack.los.shape == (9, 32, 31)  # one column lost to the shifted product
    assert stack.maturities == ["VALIDATED"] and len(stack.dates) == 10

    ds = estimate_velocity(stack, dem=np.zeros(stack.los.shape[1:]), log=lambda *_: None)
    centre = float(ds.baseline_los[16, 16])
    edge = float(ds.baseline_los[1, 1])
    assert centre == pytest.approx(-10.0, abs=0.5)  # cm/yr
    assert abs(edge) < 0.5
    vertical = float(ds.baseline_vertical[16, 16])
    assert vertical == pytest.approx(centre / np.cos(np.deg2rad(37.0)), rel=1e-3)
    assert ds.attrs["n_dates"] == 10 and ds.attrs["model"] == "none"

    # Reference point: coherent, away from the bowl centre, and the map becomes zero there.
    ref, text = reference_velocity(ds, region, exclude_radius_km=1.0)  # scene is 2.5 km wide
    lon, lat = (float(v) for v in ref.attrs["reference_lonlat"].split(","))
    assert "Reference pixel" in text
    assert haversine_km(lon, lat, *region.centre) >= 1.0
    r, c = np.unravel_index(np.nanargmin(np.abs(ref.baseline_los.values)), ref.baseline_los.shape)
    assert abs(float(ref.baseline_los[r, c])) < 0.05
    assert float(ref.baseline_los[16, 16]) == pytest.approx(-10.0, abs=0.7)
    out = save_velocity(ref, region, "A156_F016", root=tmp_path / "results")
    assert out.exists()


def test_model_branch_shapes(tmp_path):
    torch = pytest.importorskip("torch")
    from bhudrishti.ml.features import n_channels
    from bhudrishti.ml.unet import UNet

    torch.manual_seed(0)
    region = SimpleNamespace(key="t", aoi=(77.00, 28.45, 77.20, 28.62))
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True)
    x0, y0 = to_utm.transform(77.08, 28.55)
    records = []
    for i in range(4):
        ref, sec = D0 + timedelta(days=12 * i), D0 + timedelta(days=12 * (i + 1))
        name = f"g{i}.h5"
        fake_gunw(tmp_path / name, ref, sec, los_m=0.001, shape=(20, 20), x0=x0, y0=y0)
        records.append(GunwRecord(name, ref, sec, "ASCENDING", 1, 1, "PROVISIONAL", 1, name))
    seg = chain_segments(records)[0]
    paths = fetch_subsets(
        region, seg, lambda r: open(tmp_path / r.url, "rb"), tmp_path / "s", log=lambda *_: None
    )
    model = UNet(n_channels(16), base=8, depth=2, dropout=0.1)
    ds = estimate_velocity(
        load_stack(paths), np.zeros((20, 20)), model=model, mc_samples=2, log=lambda *_: None
    )
    for key in ("model_los", "model_los_std", "model_vertical", "baseline_los"):
        assert ds[key].shape == (20, 20)
    assert "SIMULATED" in ds.attrs["model"] and ds.attrs["maturities"] == "PROVISIONAL"
