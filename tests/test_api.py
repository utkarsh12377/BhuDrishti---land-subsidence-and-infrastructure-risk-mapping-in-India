import json

import pytest
from fastapi.testclient import TestClient

from bhudrishti.api.app import create_app


def feature(rank, cls):
    return {
        "type": "Feature",
        "properties": {"stretch_id": f"R{rank}", "rank": rank, "risk_class": cls},
        "geometry": {"type": "LineString", "coordinates": [[0, 0], [1, 1]]},
    }


@pytest.fixture
def client(tmp_path):
    data = tmp_path / "data"
    (data / "done").mkdir(parents=True)
    (data / "regions.json").write_text(
        json.dumps(
            {
                "regions": [
                    {"key": "done", "status": "results"},
                    {
                        "key": "waiting",
                        "status": "pending",
                        "status_note": "Sentinel-1 jobs not yet run",
                    },
                ]
            }
        )
    )
    fc = {
        "type": "FeatureCollection",
        "features": [feature(2, "Medium"), feature(1, "High"), feature(None, "Insufficient data")],
    }
    (data / "done" / "stretches.geojson").write_text(json.dumps(fc))
    (tmp_path / "index.html").write_text("<html>BhuDrishti</html>")
    return TestClient(create_app(tmp_path))


def test_health_and_regions(client):
    assert client.get("/api/health").json()["status"] == "ok"
    keys = [r["key"] for r in client.get("/api/regions").json()["regions"]]
    assert keys == ["done", "waiting"]
    assert client.get("/api/regions/nope").status_code == 404


def test_stretch_filters(client):
    all_ = client.get("/api/regions/done/stretches").json()
    assert len(all_["features"]) == 3
    top = client.get("/api/regions/done/stretches", params={"limit": 1}).json()
    assert [f["properties"]["stretch_id"] for f in top["features"]] == ["R1"]
    high = client.get("/api/regions/done/stretches", params={"class": "High"}).json()
    assert len(high["features"]) == 1
    assert client.get("/api/regions/done/stretches", params={"class": "Bad"}).status_code == 422


def test_pending_region_says_so(client):
    r = client.get("/api/regions/waiting/stretches")
    assert r.status_code == 404
    assert r.json()["status"] == "pending" and "not yet run" in r.json()["message"]


def test_static_site_and_missing_export(client, tmp_path):
    assert "BhuDrishti" in client.get("/").text
    empty = TestClient(create_app(tmp_path / "nothing"))
    assert empty.get("/api/regions").status_code == 503
