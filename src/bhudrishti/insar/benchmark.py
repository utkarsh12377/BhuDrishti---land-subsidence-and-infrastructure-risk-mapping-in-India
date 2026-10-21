"""Compare our Kapashera result with the published benchmark (Garg et al. 2022).

The paper's abstract says "rates exceeding 11 cm/year in Kapashera" for Sentinel-1 data from
2014-2020, but not whether the number is LOS or vertical. So we report both, and we treat 11
cm/year as a *lower bound on the peak rate*, not as a value to match exactly. Differences in
period, track, reference point and processing are listed in the report, not hidden.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from bhudrishti.config import Region
from bhudrishti.insar.checks import area_stats
from bhudrishti.insar.geometry import los_to_vertical


@dataclass(frozen=True)
class BenchmarkComparison:
    region: str
    citation: str
    benchmark_cm_yr: float
    benchmark_component: str
    our_period: tuple[date, date]
    benchmark_period: tuple[date, date]
    peak_los_cm_yr: float
    peak_vertical_cm_yr: float
    median_vertical_cm_yr: float
    n_pixels: int
    radius_km: float

    @property
    def period_overlap_years(self) -> float:
        start = max(self.our_period[0], self.benchmark_period[0])
        end = min(self.our_period[1], self.benchmark_period[1])
        return max((end - start).days, 0) / 365.25

    def consistent(self, tolerance_cm_yr: float = 1.5) -> bool:
        """Our peak is at least as fast as the benchmark lower bound (within the tolerance).

        Uses LOS or vertical to match the benchmark if it is known; if the paper's component is
        unknown, either one meeting the bound counts, and the report says so.
        """
        bound = self.benchmark_cm_yr + tolerance_cm_yr  # benchmark is negative, e.g. -11
        if self.benchmark_component == "los":
            return self.peak_los_cm_yr <= bound
        if self.benchmark_component == "vertical":
            return self.peak_vertical_cm_yr <= bound
        return min(self.peak_los_cm_yr, self.peak_vertical_cm_yr) <= bound

    def report(self) -> str:
        verdict = "CONSISTENT" if self.consistent() else "NOT CONSISTENT"
        return "\n".join(
            [
                f"Benchmark check for {self.region}: {verdict}",
                f"  Published: {self.benchmark_cm_yr:+.1f} cm/yr or faster ({self.citation}); "
                f"component: {self.benchmark_component}",
                f"  Ours, peak within {self.radius_km} km of the bowl: "
                f"LOS {self.peak_los_cm_yr:+.1f} cm/yr, vertical {self.peak_vertical_cm_yr:+.1f} cm/yr "
                f"(median vertical {self.median_vertical_cm_yr:+.1f}, {self.n_pixels} pixels)",
                f"  Periods: ours {self.our_period[0]}..{self.our_period[1]}, "
                f"published {self.benchmark_period[0]}..{self.benchmark_period[1]} "
                f"(overlap {self.period_overlap_years:.1f} years)",
                "  Caveats: different reference point and processing chain; rates are relative to "
                "our reference area; 'peak' uses a 3x3 median filter.",
            ]
        )


def compare_with_benchmark(
    region: Region,
    velocity_los_m_yr: np.ndarray,
    incidence_rad: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    our_period: tuple[date, date],
    radius_km: float = 2.0,
) -> BenchmarkComparison:
    if region.benchmark is None:
        raise ValueError(f"{region.key} has no published benchmark")
    b = region.benchmark
    v_los = np.asarray(velocity_los_m_yr, dtype=float) * 100
    v_up = los_to_vertical(v_los, incidence_rad)
    los_stats = area_stats(v_los, lon, lat, region.centre, radius_km)
    up_stats = area_stats(v_up, lon, lat, region.centre, radius_km)
    return BenchmarkComparison(
        region=region.name,
        citation=b.citation,
        benchmark_cm_yr=b.rate_cm_per_year,
        benchmark_component=b.component,
        our_period=our_period,
        benchmark_period=b.period,
        peak_los_cm_yr=los_stats.peak,
        peak_vertical_cm_yr=up_stats.peak,
        median_vertical_cm_yr=up_stats.median,
        n_pixels=up_stats.n_pixels,
        radius_km=radius_km,
    )
