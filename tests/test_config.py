import pytest

from bhudrishti.config import get_region, load_regions


def test_both_study_regions_load():
    regions = load_regions()
    assert {"kapashera", "kurukshetra"} <= set(regions)


def test_kapashera_benchmark_is_recorded_as_lower_bound():
    r = get_region("kapashera")
    assert r.benchmark is not None
    assert r.benchmark.rate_cm_per_year == pytest.approx(-11.0)
    assert r.benchmark.rate_is_lower_bound
    assert r.benchmark.doi == "10.1038/s41598-021-04193-9"


def test_centre_lies_inside_aoi():
    for r in load_regions().values():
        w, s, e, n = r.aoi
        lon, lat = r.centre
        assert w < lon < e and s < lat < n, r.key


def test_aoi_wkt_is_closed_polygon():
    wkt = get_region("kapashera").aoi_wkt
    assert wkt.startswith("POLYGON((")
    coords = wkt[len("POLYGON((") : -2].split(",")
    assert coords[0] == coords[-1]


def test_reference_box_must_contain_aoi(tmp_path):
    bad = tmp_path / "r.yaml"
    bad.write_text(
        """
x:
  name: X
  state: S
  role: test
  centre: [77.0, 28.5]
  aoi: [76.9, 28.4, 77.1, 28.6]
  reference_search: [77.0, 28.4, 77.1, 28.6]
  s1: {start: "2020-01-01", end: "2021-01-01"}
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must contain"):
        load_regions(bad)


def test_unknown_region_raises():
    with pytest.raises(KeyError):
        get_region("atlantis")


def test_nisar_and_recent_s1_windows_overlap():
    for r in load_regions().values():
        assert r.nisar is not None and r.s1_recent is not None
        assert r.s1_recent.start < r.nisar.start < r.s1_recent.end
