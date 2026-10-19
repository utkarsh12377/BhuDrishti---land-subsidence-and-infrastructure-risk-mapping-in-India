from datetime import date

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from bhudrishti.insar.hyp3_io import (
    clip_products,
    common_overlap,
    find_products,
    load_layer_stack,
    parse_dates,
)

# Synthetic GeoTIFFs written in the HyP3 folder/file naming layout (test fixtures, not real data).
CRS = "EPSG:32643"  # UTM 43N covers Delhi


def _write(path, data, x0, y0, res=80.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype="float32",
        crs=CRS,
        transform=from_origin(x0, y0, res, res),
        nodata=0.0,
    ) as dst:
        dst.write(data.astype("float32"), 1)


def _product(root, name, x0, y0, shape=(10, 12), value=1.0):
    folder = root / name
    for layer in ("unw_phase", "corr", "dem"):
        _write(folder / f"{name}_{layer}.tif", np.full(shape, value), x0, y0)
    return folder


def test_parse_dates_for_both_product_types():
    assert parse_dates(
        "S1_027_056011s1n00-056011s2n02-000000s3n00_IW_20160112_20160124_VV_INT80_AB12"
    ) == (
        date(2016, 1, 12),
        date(2016, 1, 24),
    )
    assert parse_dates("S1AA_20150504T120217_20150528T120218_VVP024_INT80_G_ueF_1234") == (
        date(2015, 5, 4),
        date(2015, 5, 28),
    )
    with pytest.raises(ValueError):
        parse_dates("no_dates_here")


def test_find_clip_and_stack(tmp_path):
    a = "S1_027_x_IW_20160112_20160124_VV_INT80_AAAA"
    b = "S1_027_x_IW_20160124_20160205_VV_INT80_BBBB"
    _product(tmp_path, a, 500000, 3160000, value=1.0)
    _product(tmp_path, b, 500160, 3159920, value=2.0)  # shifted by 2 px east, 1 px south

    products = find_products(tmp_path)
    assert [p.reference for p in products] == [date(2016, 1, 12), date(2016, 1, 24)]
    assert set(products[0].layers) == {"unw_phase", "corr", "dem"}
    assert products[0].temporal_baseline_days == 12

    left, bottom, right, top = common_overlap(p.layers["unw_phase"] for p in products)
    assert (left, top) == (500160, 3159920)

    clipped = clip_products(products)
    assert clipped[0].layers["unw_phase"].name.endswith("_unw_phase_clipped.tif")
    stack = load_layer_stack(clipped, "unw_phase")
    assert stack.shape == (2, 9, 10)
    assert stack.attrs["crs"] == CRS
    np.testing.assert_allclose(stack.isel(pair=1).values, 2.0)
    assert stack.x.values[0] == pytest.approx(500160 + 40)


def test_mismatched_crs_rejected(tmp_path):
    a = "S1_027_x_IW_20160112_20160124_VV_INT80_AAAA"
    _product(tmp_path, a, 500000, 3160000)
    other = tmp_path / "S1_027_x_IW_20160124_20160205_VV_INT80_BBBB"
    other.mkdir()
    with rasterio.open(
        other / "S1_027_x_IW_20160124_20160205_VV_INT80_BBBB_unw_phase.tif",
        "w",
        driver="GTiff",
        height=5,
        width=5,
        count=1,
        dtype="float32",
        crs="EPSG:32644",
        transform=from_origin(500000, 3160000, 80, 80),
    ) as dst:
        dst.write(np.zeros((1, 5, 5), "float32"))
    with pytest.raises(ValueError, match="CRS"):
        common_overlap(p.layers["unw_phase"] for p in find_products(tmp_path))


def test_nodata_becomes_nan(tmp_path):
    name = "S1_027_x_IW_20160112_20160124_VV_INT80_AAAA"
    data = np.ones((4, 4))
    data[0, 0] = 0.0
    _write(tmp_path / name / f"{name}_unw_phase.tif", data, 500000, 3160000)
    stack = load_layer_stack(find_products(tmp_path), "unw_phase")
    assert np.isnan(stack.values[0, 0, 0]) and stack.values[0, 1, 1] == 1
