"""Read-only HTTP API over the published results, plus the static website.

Run locally::

    uvicorn bhudrishti.api.app:app --reload        # http://127.0.0.1:8000

Endpoints return what is on disk under ``web/data`` (written by ``bhudrishti web-export``).
Nothing is computed on request, so the API cannot show a result that was not produced and
checked by the pipeline. A region without real results answers ``"status": "pending"``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from bhudrishti import __version__
from bhudrishti.config import REPO_ROOT

DEFAULT_WEB_DIR = Path(os.environ.get("BHUDRISHTI_WEB", REPO_ROOT / "web"))
RISK_CLASSES = ("High", "Medium", "Low", "Insufficient data")


def _read_json(path: Path):
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def create_app(web_dir: Path | None = None) -> FastAPI:
    web_dir = Path(web_dir or DEFAULT_WEB_DIR)
    data_dir = web_dir / "data"
    api = FastAPI(
        title="BhuDrishti API",
        version=__version__,
        description="Land subsidence and infrastructure screening for Indian study areas. "
        "Read-only; risk is reported for stretches and neighbourhoods, never single buildings.",
    )

    def region_index() -> dict:
        index = _read_json(data_dir / "regions.json")
        if index is None:
            raise HTTPException(503, "No exported data; run `bhudrishti web-export`.")
        return {r["key"]: r for r in index["regions"]}

    def get_region(key: str) -> dict:
        regions = region_index()
        if key not in regions:
            raise HTTPException(404, f"Unknown region {key!r}")
        return regions[key]

    def layer(key: str, name: str):
        info = get_region(key)
        data = _read_json(data_dir / key / f"{name}.geojson")
        if data is None:
            return JSONResponse(
                {
                    "status": "pending",
                    "region": key,
                    "layer": name,
                    "message": info.get("status_note", ""),
                },
                status_code=404,
            )
        return data

    @api.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @api.get("/api/regions")
    def regions() -> dict:
        return {"regions": list(region_index().values())}

    @api.get("/api/regions/{key}")
    def region(key: str) -> dict:
        return get_region(key)

    @api.get("/api/regions/{key}/lines")
    def lines(key: str):
        """Railway and road lines from OpenStreetMap ((c) OpenStreetMap contributors, ODbL)."""
        return layer(key, "osm_lines")

    @api.get("/api/regions/{key}/stretches")
    def stretches(
        key: str,
        risk_class: str | None = Query(None, alias="class", description="High, Medium, Low, ..."),
        limit: int = Query(0, ge=0, le=5000, description="top N by rank (0 = all)"),
    ):
        if risk_class is not None and risk_class not in RISK_CLASSES:
            raise HTTPException(422, f"class must be one of {RISK_CLASSES}")
        data = layer(key, "stretches")
        if isinstance(data, JSONResponse):
            return data
        feats = data["features"]
        if risk_class:
            feats = [f for f in feats if f["properties"].get("risk_class") == risk_class]
        if limit:
            ranked = [f for f in feats if f["properties"].get("rank") is not None]
            feats = sorted(ranked, key=lambda f: f["properties"]["rank"])[:limit]
        return {**data, "features": feats}

    @api.get("/api/regions/{key}/hexagons")
    def hexagons(key: str):
        return layer(key, "hexagons")

    @api.get("/api/simulated")
    def simulated() -> dict:
        data = _read_json(data_dir / "simulated" / "demo.json")
        if data is None:
            raise HTTPException(404, "No simulated demo exported")
        return data

    if web_dir.is_dir():
        api.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    return api


app = create_app()
