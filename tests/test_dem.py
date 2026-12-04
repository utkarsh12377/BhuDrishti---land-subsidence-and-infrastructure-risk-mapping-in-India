import numpy as np
import pytest
from pyproj import Transformer

from bhudrishti.data.dem import tile_name, tile_url, tiles_for_bbox


def test_tile_names():
    assert tile_name(28, 77) == "Copernicus_DSM_COG_10_N28_00_E077_00_DEM"
    assert tile_name(-1, -2) == "Copernicus_DSM_COG_10_S01_00_W002_00_DEM"
    assert tiles_for_bbox((76.98, 28.44, 77.18, 28.62)) == [
        tile_name(28, 76),
        tile_name(28, 77),
    ]
    assert tiles_for_bbox((77.1, 28.1, 77.2, 28.2)) == [tile_name(28, 77)]
    assert tile_url("T").startswith("/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/T/T.tif")


def test_dem_on_grid_from_local_tiles(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    from bhudrishti.data.dem import dem_on_grid

    # Synthetic tiles: height = 100 * (lon - 76) + 1000 * (lat - 28), so values are checkable.
    def write_tile(lat, lon):
        n = 360
        lons = lon + (np.arange(n) + 0.5) / n
        lats = lat + 1 - (np.arange(n) + 0.5) / n
        h = (100 * (lons[None] - 76) + 1000 * (lats[:, None] - 28)).astype("float32")
        path = tmp_path / f"{tile_name(lat, lon)}.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=n,
            width=n,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=from_origin(lon, lat + 1, 1 / n, 1 / n),
        ) as d:
            d.write(h, 1)

    write_tile(28, 76)
    write_tile(28, 77)
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True)
    cx, cy = to_utm.transform(77.0, 28.5)  # on the tile seam
    x = cx + 80 * (np.arange(10) - 5)
    y = cy - 80 * (np.arange(8) - 4)
    dem = dem_on_grid(x, y, "EPSG:32643", source=lambda name: str(tmp_path / f"{name}.tif"))
    assert dem.shape == (8, 10) and np.isfinite(dem).all()
    lon, lat = Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True).transform(x[5], y[4])
    assert dem[4, 5] == pytest.approx(100 * (lon - 76) + 1000 * (lat - 28), abs=2.0)
    assert dem[0, 5] > dem[-1, 5]  # north is higher in this synthetic tile
