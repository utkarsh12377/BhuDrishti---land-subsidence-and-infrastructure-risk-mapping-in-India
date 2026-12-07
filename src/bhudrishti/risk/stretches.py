"""Cut lines into fixed-length stretches.

OSM splits one railway into many short "ways" (at every bridge, junction or tag change). We first
join ways that share asset, type, name and ref, then cut the joined lines into pieces of about
``length_m`` (equal pieces per line, so there are no slivers at the end).

Double tracks and dual carriageways are separate lines in OSM and stay separate here; they sample
nearly the same pixels, which the docs point out when reading the ranking.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
from shapely import line_merge, unary_union
from shapely.geometry import LineString, MultiLineString
from shapely.ops import substring

GROUP_KEYS = ["asset", "subtype", "name", "ref"]


def _parts(geom) -> list[LineString]:
    if isinstance(geom, LineString):
        return [geom]
    if isinstance(geom, MultiLineString):
        return list(geom.geoms)
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, LineString)]


def merge_lines(lines: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Join touching ways with the same asset/subtype/name/ref (metric CRS expected)."""
    rows = []
    for key, group in lines.groupby(GROUP_KEYS, dropna=False):
        merged = line_merge(unary_union(list(group.geometry)))
        flags = {
            "bridge": bool(group.get("bridge", False).any()) if "bridge" in group else False,
            "tunnel": bool(group.get("tunnel", False).any()) if "tunnel" in group else False,
        }
        for part in _parts(merged):
            rows.append(dict(zip(GROUP_KEYS, key, strict=True), **flags, geometry=part))
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=lines.crs)


def make_stretches(
    lines: gpd.GeoDataFrame, length_m: float = 500.0, min_length_m: float = 100.0
) -> gpd.GeoDataFrame:
    if lines.crs is None or not lines.crs.is_projected:
        raise ValueError("Project the lines to a metric CRS (UTM) first")
    merged = merge_lines(lines)
    rows = []
    counter: dict[str, int] = {}
    for _, line in merged.iterrows():
        total = line.geometry.length
        if total < min_length_m:
            continue
        n = max(1, int(round(total / length_m)))
        edges = np.linspace(0.0, total, n + 1)
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            prefix = "R" if line.asset == "railway" else "D"
            counter[prefix] = counter.get(prefix, 0) + 1
            rows.append(
                dict(
                    stretch_id=f"{prefix}{counter[prefix]:05d}",
                    asset=line.asset,
                    subtype=line.subtype,
                    name=line["name"],
                    ref=line["ref"],
                    bridge=line.bridge,
                    tunnel=line.tunnel,
                    start_m=round(float(a), 1),
                    length_m=round(float(b - a), 1),
                    geometry=substring(line.geometry, a, b),
                )
            )
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=lines.crs)
