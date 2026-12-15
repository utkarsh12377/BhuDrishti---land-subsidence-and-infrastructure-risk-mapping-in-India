import json

from bhudrishti.config import get_region
from bhudrishti.web_export import PENDING_NOTE, export_risk, region_entry, simulated_risk_demo


def test_simulated_demo_is_labelled_and_local():
    d = simulated_risk_demo()
    assert d["label"].startswith("SIMULATED") and "Not a real place" in d["label"]
    xs = [c[0] for s in d["stretches"] for c in s["coords"]]
    assert 0 <= min(xs) and max(xs) <= d["size_km"]  # km offsets, not longitudes
    assert {s["risk_class"] for s in d["stretches"]} <= {
        "High",
        "Medium",
        "Low",
        "Insufficient data",
    }
    ranks = sorted(s["rank"] for s in d["stretches"] if s["rank"] is not None)
    assert ranks[0] == 1


def test_region_without_results_is_pending(monkeypatch, tmp_path):
    import bhudrishti.web_export as we

    monkeypatch.setattr(we, "RESULTS", tmp_path / "results")
    e = region_entry(get_region("kapashera"))
    assert e["status"] == "pending" and e["status_note"] == PENDING_NOTE
    assert e["benchmark"]["rate_cm_per_year"] == -11.0
    assert e["benchmark"]["period"][0].startswith("2014")
    json.dumps(e)


def test_stale_risk_layers_are_removed(monkeypatch, tmp_path):
    import bhudrishti.web_export as we

    monkeypatch.setattr(we, "RESULTS", tmp_path / "results")
    out = tmp_path / "web" / "kapashera"
    out.mkdir(parents=True)
    (out / "stretches.geojson").write_text("{}")
    assert export_risk(get_region("kapashera"), out) is False
    assert not (out / "stretches.geojson").exists()
