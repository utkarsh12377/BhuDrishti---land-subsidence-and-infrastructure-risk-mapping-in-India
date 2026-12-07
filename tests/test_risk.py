"""Risk modules on SYNTHETIC lines and velocity grids (no real places)."""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString

from bhudrishti.risk.exposure import VelocityGrid, _axial, hex_metrics, hexagon, stretch_metrics
from bhudrishti.risk.osm import build_query, parse_overpass
from bhudrishti.risk.score import INSUFFICIENT, RiskConfig, score_hexagons, score_stretches
from bhudrishti.risk.stretches import make_stretches, merge_lines

CRS = "EPSG:32643"


def grid_with_bowl(rate_cm=-8.0, size=200, px=80.0, nan_cols=None):
    x = 700000 + px * np.arange(size) + px / 2
    y = 3150000 - px * np.arange(size) - px / 2
    xx, yy = np.meshgrid(x, y)
    cx, cy = x[size // 2], y[size // 2]
    rate = rate_cm * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 1500.0**2))
    if nan_cols is not None:
        rate[:, nan_cols] = np.nan
    return VelocityGrid(rate=rate, std=np.full(rate.shape, 0.5), x=x, y=y, crs=CRS), (cx, cy)


def test_overpass_query_and_parse():
    q = build_query((76.98, 28.44, 77.18, 28.62))
    assert "(28.44,76.98,28.62,77.18)" in q and "out tags geom" in q
    payload = {
        "elements": [
            {
                "type": "way",
                "id": 1,
                "tags": {"railway": "rail", "name": "Main line"},
                "geometry": [{"lat": 28.5, "lon": 77.0}, {"lat": 28.51, "lon": 77.01}],
            },
            {
                "type": "way",
                "id": 2,
                "tags": {"highway": "residential"},
                "geometry": [{"lat": 28.5, "lon": 77.0}, {"lat": 28.51, "lon": 77.01}],
            },
            {
                "type": "way",
                "id": 3,
                "tags": {"railway": "abandoned"},
                "geometry": [{"lat": 28.5, "lon": 77.0}, {"lat": 28.51, "lon": 77.01}],
            },
            {
                "type": "way",
                "id": 4,
                "tags": {"highway": "primary", "bridge": "yes"},
                "geometry": [{"lat": 28.5, "lon": 77.0}, {"lat": 28.51, "lon": 77.01}],
            },
        ]
    }
    g = parse_overpass(payload)
    assert list(g.osm_id) == [1, 4]
    assert list(g.asset) == ["railway", "road"] and bool(g.bridge.iloc[1])


def test_stretches_join_ways_and_cut_evenly():
    lines = gpd.GeoDataFrame(
        dict(
            asset=["railway", "railway", "road"],
            subtype=["rail", "rail", "primary"],
            name=["A", "A", "B"],
            ref=["", "", "NH1"],
            bridge=[False, True, False],
            tunnel=[False, False, False],
        ),
        geometry=[
            LineString([(0, 0), (1200, 0)]),
            LineString([(1200, 0), (2600, 0)]),
            LineString([(0, 50), (60, 50)]),
        ],
        crs=CRS,
    )
    merged = merge_lines(lines)
    assert len(merged) == 2  # the two railway ways join; the road stays separate
    s = make_stretches(lines, length_m=500)
    rail = s[s.asset == "railway"]
    assert len(rail) == 5 and np.allclose(rail.length_m, 520.0)
    assert rail.stretch_id.iloc[0] == "R00001" and bool(rail.bridge.iloc[0])
    assert (s.asset == "road").sum() == 0  # 60 m road is shorter than min_length_m
    with pytest.raises(ValueError, match="metric"):
        make_stretches(lines.to_crs(4326))


def test_stretch_metrics_and_ranking():
    grid, (cx, cy) = grid_with_bowl()
    lines = gpd.GeoDataFrame(
        dict(
            asset=["railway", "road", "road"],
            subtype=["rail", "primary", "primary"],
            name=["through bowl", "far away", "masked"],
            ref=["", "", ""],
            bridge=[False] * 3,
            tunnel=[False] * 3,
        ),
        geometry=[
            LineString([(cx - 4000, cy), (cx + 4000, cy)]),
            LineString([(cx - 4000, cy - 6500), (cx + 4000, cy - 6500)]),
            LineString([(grid.x[5], cy + 3000), (grid.x[5], cy + 5000)]),
        ],
        crs=CRS,
    )
    grid.rate[:, :12] = np.nan  # the "masked" road runs through decorrelated pixels
    m = stretch_metrics(make_stretches(lines, length_m=1000), grid, buffer_m=100)
    centre = m[(m.name == "through bowl")].sort_values("p10_rate").iloc[0]
    assert centre.p10_rate < -7.0 and centre.coverage == 1.0
    assert centre.n_pixels > 10
    flank = m[(m.name == "through bowl")].sort_values("gradient", ascending=False).iloc[0]
    assert flank.gradient > 2.0  # mm/yr per 100 m on the bowl flank
    far = m[m.name == "far away"]
    assert (far.p10_rate.abs() < 0.1).all()

    ranked = score_stretches(m, RiskConfig())
    assert ranked.iloc[0]["name"] == "through bowl" and ranked.iloc[0]["rank"] == 1
    assert ranked.iloc[0].risk_class == "High" and ranked.iloc[0].confidence == "high"
    masked = ranked[ranked.name == "masked"]
    assert (masked.risk_class == INSUFFICIENT).all() and masked["rank"].isna().all()
    assert set(ranked[ranked.name == "far away"].risk_class) == {"Low"}


def test_hexagons_cover_points_and_score():
    # every point lies in the hexagon its axial coordinates name
    rng = np.random.default_rng(0)
    pts = rng.uniform(-5000, 5000, size=(500, 2))
    q, r = _axial(pts[:, 0], pts[:, 1], 300.0)
    from shapely.geometry import Point

    assert all(
        hexagon(a, b, 300.0).buffer(1e-6).contains(Point(p))
        for a, b, p in zip(q, r, pts, strict=True)
    )

    grid, (cx, cy) = grid_with_bowl()
    hexes = score_hexagons(hex_metrics(grid, size_m=300.0, min_pixels=8), RiskConfig())
    centre_pt = gpd.points_from_xy([cx], [cy])[0]
    centre = hexes[hexes.geometry.contains(centre_pt)].iloc[0]
    assert centre.risk_class == "High" and centre.p10_rate < -7
    # The rate score saturates at 5 cm/yr, so among saturated cells the one with more uneven
    # sinking inside it (the flank) ranks first; it must still be part of the same bowl.
    top = hexes.iloc[0]
    assert top.risk_class == "High" and top.geometry.centroid.distance(centre_pt) < 2500
    assert hexes.hex_id.is_unique and (hexes.n_pixels >= 8).all()


def test_risk_config_file_matches_defaults():
    cfg = RiskConfig.load()
    assert cfg == RiskConfig()
    assert "rate_full_cm=5.0" in cfg.describe()


def test_run_risk_writes_web_files(tmp_path):
    import json
    from types import SimpleNamespace

    from pyproj import Transformer

    from bhudrishti.pipeline.risk import run_risk

    grid, (cx, cy) = grid_with_bowl()
    to_ll = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    w, s = to_ll.transform(grid.x[0], grid.y[-1])
    e, n = to_ll.transform(grid.x[-1], grid.y[0])
    region = SimpleNamespace(key="synthetic", aoi=(w, s, e, n))
    lines = gpd.GeoDataFrame(
        dict(
            asset=["railway"],
            subtype=["rail"],
            name=["synthetic line"],
            ref=[""],
            bridge=[False],
            tunnel=[False],
        ),
        geometry=[LineString([(cx - 5000, cy - 200), (cx + 5000, cy + 200)])],
        crs=CRS,
    ).to_crs(4326)
    stretches, hexes, out = run_risk(
        region, grid, lines, {"label": "SIMULATED test grid"}, out_dir=tmp_path
    )
    for name in ("stretches.geojson", "hexagons.geojson", "top_stretches.csv", "meta.json"):
        assert (out / name).exists()
    gj = json.loads((out / "stretches.geojson").read_text())
    assert gj["features"][0]["geometry"]["type"] == "LineString"
    meta = json.loads((out / "meta.json").read_text())
    assert meta["source"]["label"] == "SIMULATED test grid"
    assert "OpenStreetMap" in meta["attribution"][0]
    assert meta["counts"]["stretches"] == len(stretches) == 20
