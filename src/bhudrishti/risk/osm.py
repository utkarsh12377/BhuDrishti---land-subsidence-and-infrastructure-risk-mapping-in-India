"""Railway and major-road lines from OpenStreetMap through the Overpass API.

Data (c) OpenStreetMap contributors, available under the Open Database Licence (ODbL 1.0):
https://www.openstreetmap.org/copyright . Anything derived from it and shown or shared (the
website's stretch layer) must carry that attribution and stay under ODbL.

Overpass is a shared free service: one query per region, cached under ``data/osm/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
from shapely.geometry import LineString

OVERPASS_URLS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)
USER_AGENT = "BhuDrishti/0.1 (open-source subsidence research tool)"
ATTRIBUTION = "(c) OpenStreetMap contributors, ODbL"

RAIL_VALUES = ("rail", "subway", "light_rail", "monorail", "narrow_gauge")
ROAD_VALUES = ("motorway", "trunk", "primary", "secondary")


def build_query(bbox: tuple[float, float, float, float], timeout: int = 180) -> str:
    w, s, e, n = bbox
    area = f"({s},{w},{n},{e})"
    rail = "|".join(RAIL_VALUES)
    road = "|".join(ROAD_VALUES)
    return (
        f"[out:json][timeout:{timeout}];\n"
        "(\n"
        f'  way["railway"~"^({rail})$"]{area};\n'
        f'  way["highway"~"^({road})$"]{area};\n'
        ");\n"
        "out tags geom;"
    )


def classify(tags: dict) -> tuple[str, str] | None:
    """(asset, subtype) e.g. ("railway", "subway") or ("road", "primary")."""
    if tags.get("railway") in RAIL_VALUES:
        return "railway", tags["railway"]
    if tags.get("highway") in ROAD_VALUES:
        return "road", tags["highway"]
    return None


def parse_overpass(payload: dict) -> gpd.GeoDataFrame:
    rows = []
    for el in payload.get("elements", []):
        if el.get("type") != "way" or "geometry" not in el:
            continue
        tags = el.get("tags", {})
        kind = classify(tags)
        if kind is None or len(el["geometry"]) < 2:
            continue
        line = LineString([(p["lon"], p["lat"]) for p in el["geometry"]])
        rows.append(
            dict(
                osm_id=int(el["id"]),
                asset=kind[0],
                subtype=kind[1],
                name=tags.get("name:en") or tags.get("name") or "",
                ref=tags.get("ref", ""),
                bridge=tags.get("bridge", "no") not in ("no", ""),
                tunnel=tags.get("tunnel", "no") not in ("no", ""),
                geometry=line,
            )
        )
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")


def fetch_lines(
    bbox: tuple[float, float, float, float],
    cache: Path | None = None,
    session=None,
) -> gpd.GeoDataFrame:
    """Lines inside ``bbox``; reads ``cache`` if it exists, else queries Overpass and saves it."""
    if cache is not None and cache.exists():
        payload = json.loads(cache.read_text(encoding="utf-8"))
    else:
        payload = _query(build_query(bbox), session)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(payload), encoding="utf-8")
    return parse_overpass(payload)


def _query(query: str, session=None, urls=OVERPASS_URLS, attempts: int = 2, wait_s: float = 20.0):
    """POST to Overpass, trying each public instance in turn; busy servers answer 429/502/504."""
    import time

    if session is None:
        import requests

        session = requests.Session()
    errors = []
    for attempt in range(attempts):
        for url in urls:
            try:
                resp = session.post(
                    url, data={"data": query}, headers={"User-Agent": USER_AGENT}, timeout=240
                )
            except OSError as exc:  # connection problems
                errors.append(f"{url}: {exc}")
                continue
            if resp.status_code == 200:
                try:
                    payload = resp.json()
                except ValueError:  # an HTML error page served with status 200
                    errors.append(f"{url}: not JSON")
                    continue
                if "elements" in payload:
                    return payload
                errors.append(f"{url}: no elements ({payload.get('remark', '')[:80]})")
                continue
            errors.append(f"{url}: HTTP {resp.status_code}")
        if attempt + 1 < attempts:
            time.sleep(wait_s)
    raise RuntimeError("All Overpass servers failed: " + "; ".join(errors))
