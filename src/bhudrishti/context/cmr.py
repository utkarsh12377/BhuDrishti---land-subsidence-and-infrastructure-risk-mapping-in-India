"""Minimal NASA CMR granule search (no login needed to search; downloading needs Earthdata Login).

API: https://cmr.earthdata.nasa.gov/search/site/docs/search/api.html
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

CMR_GRANULES = "https://cmr.earthdata.nasa.gov/search/granules.json"


@dataclass(frozen=True)
class Granule:
    title: str
    start: date
    end: date
    url: str
    size_mb: float | None


def _date(text: str) -> date:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).date()


def search_granules(
    short_name: str,
    version: str,
    start: date,
    end: date,
    bbox: tuple[float, float, float, float] | None = None,
    session=None,
    page_size: int = 2000,
) -> list[Granule]:
    if session is None:
        import requests

        session = requests.Session()
    params = {
        "short_name": short_name,
        "version": version,
        "temporal": f"{start.isoformat()}T00:00:00Z,{end.isoformat()}T23:59:59Z",
        "page_size": page_size,
        "sort_key": "start_date",
    }
    if bbox is not None:
        params["bounding_box"] = ",".join(str(v) for v in bbox)
    out: list[Granule] = []
    headers: dict[str, str] = {}
    while True:
        resp = session.get(CMR_GRANULES, params=params, headers=headers, timeout=60)
        resp.raise_for_status()
        entries = resp.json()["feed"]["entry"]
        for e in entries:
            links = [
                link["href"]
                for link in e.get("links", [])
                if link.get("rel", "").endswith("/data#")
                and link.get("href", "").startswith("http")
            ]
            if not links:
                continue
            size = e.get("granule_size")
            out.append(
                Granule(
                    title=e["title"],
                    start=_date(e["time_start"]),
                    end=_date(e.get("time_end", e["time_start"])),
                    url=links[0],
                    size_mb=float(size) if size not in (None, "") else None,
                )
            )
        after = resp.headers.get("CMR-Search-After")
        if not after or len(entries) < page_size:
            return out
        headers = {"CMR-Search-After": after}
