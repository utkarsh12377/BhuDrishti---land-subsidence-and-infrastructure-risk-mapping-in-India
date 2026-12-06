"""Groundwater level trends from observation wells (CGWB / India-WRIS exports).

CGWB measures its monitoring wells about four times a year (January, pre-monsoon May,
August, post-monsoon November). Downloads from India-WRIS come as CSV or Excel whose column names
have changed between versions, so the loader takes a column mapping instead of guessing.

Depth to water is measured downward from the ground: a **rising** depth means a **falling** water
table. The trend is reported as metres of water-table change per year (negative = falling).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_COLUMNS = {
    "well": "station_code",
    "lat": "latitude",
    "lon": "longitude",
    "date": "date",
    "depth": "depth_to_water_m",
}


def load_wells(path: str | Path, columns: Mapping[str, str] = DEFAULT_COLUMNS) -> pd.DataFrame:
    table = (
        pd.read_excel(path) if str(path).lower().endswith((".xls", ".xlsx")) else pd.read_csv(path)
    )
    missing = [v for v in columns.values() if v not in table.columns]
    if missing:
        raise KeyError(f"Columns {missing} not in {Path(path).name}; pass a column mapping")
    df = table.rename(columns={v: k for k, v in columns.items()})[list(columns)]
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    df["depth"] = pd.to_numeric(df["depth"], errors="coerce")
    return df.dropna(subset=["date", "depth", "lat", "lon"])


def well_trends(
    df: pd.DataFrame,
    months: tuple[int, ...] = (4, 5, 6),
    min_years: int = 4,
    bbox: tuple[float, float, float, float] | None = None,
) -> pd.DataFrame:
    """Per-well water-table trend (m/yr) from the pre-monsoon readings (default April-June), so
    the seasonal swing does not bias the slope."""
    d = df[df["date"].dt.month.isin(months)]
    if bbox is not None:
        w, s, e, n = bbox
        d = d[(d.lon >= w) & (d.lon <= e) & (d.lat >= s) & (d.lat <= n)]
    rows = []
    for well, g in d.groupby("well"):
        yearly = g.groupby(g["date"].dt.year)["depth"].mean()
        if len(yearly) < min_years:
            continue
        slope = np.polyfit(yearly.index.to_numpy(float), yearly.to_numpy(float), 1)[0]
        rows.append(
            dict(
                well=well,
                lat=float(g.lat.iloc[0]),
                lon=float(g.lon.iloc[0]),
                years=f"{yearly.index.min()}-{yearly.index.max()}",
                n_years=len(yearly),
                water_table_trend_m_per_yr=-float(slope),
                latest_depth_m=float(yearly.iloc[-1]),
            )
        )
    return pd.DataFrame(rows)
