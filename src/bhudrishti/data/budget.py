"""Estimate HyP3 credits and download volume *before* ordering anything.

Credit costs come from the HyP3 credits page, https://hyp3-docs.asf.alaska.edu/using/credits/,
checked on 2026-12-18. ASF can change them, so when you are logged in, call
``live_costs()`` (wraps ``HyP3.costs()``) and compare before a big order.

Download size is **not** published by ASF. ``estimate_product_mb`` is a back-of-envelope estimate
from pixel counts; after the first product arrives, measure its real size and pass it as
``measured_product_mb`` to ``plan_budget`` for an accurate total.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

DOCS_CHECKED = "2026-12-18"
CREDITS_URL = "https://hyp3-docs.asf.alaska.edu/using/credits/"
MONTHLY_CREDITS = 8000  # "8,000 credits per month" for HyP3 Basic users
PRODUCT_EXPIRY_DAYS = 14  # On Demand download links are valid for 14 days

# Full-frame GAMMA InSAR: flat cost per job.
INSAR_GAMMA_CREDITS = {"20x4": 10, "10x2": 15}

# Burst InSAR: cost depends on the number of burst pairs in one job.
# Each entry is (max burst pairs in this bracket, credits).
_BURST_BRACKETS = {
    "20x4": [(4, 1), (12, 5), (15, 10)],
    "10x2": [(3, 1), (9, 5), (15, 10)],
    "5x1": [
        (1, 1), (2, 5), (3, 10), (4, 15), (5, 20), (6, 25), (7, 30), (8, 35),
        (9, 40), (10, 45), (11, 90), (12, 95), (13, 100), (14, 105), (15, 110),
    ],
}  # fmt: skip

PIXEL_SPACING_M = {"20x4": 80, "10x2": 40, "5x1": 20}


def credits_per_job(job_type: str, looks: str = "20x4", n_bursts: int = 1) -> int:
    """Credits for one interferogram job."""
    job_type = job_type.upper()
    if job_type == "INSAR_GAMMA":
        if looks not in INSAR_GAMMA_CREDITS:
            raise ValueError(f"INSAR_GAMMA looks must be one of {sorted(INSAR_GAMMA_CREDITS)}")
        return INSAR_GAMMA_CREDITS[looks]
    if job_type in {"INSAR_ISCE_BURST", "INSAR_ISCE_MULTI_BURST"}:
        if looks not in _BURST_BRACKETS:
            raise ValueError(f"Burst looks must be one of {sorted(_BURST_BRACKETS)}")
        if job_type == "INSAR_ISCE_BURST" and n_bursts != 1:
            raise ValueError("INSAR_ISCE_BURST is a single-burst job")
        if not 1 <= n_bursts <= 15:
            raise ValueError("Burst jobs take 1 to 15 bursts")
        for max_bursts, cost in _BURST_BRACKETS[looks]:
            if n_bursts <= max_bursts:
                return cost
    raise ValueError(f"Unknown job type {job_type!r}")


# Approximate footprint of one IW burst: ~20 km along track by ~85 km across (one sub-swath).
BURST_AREA_KM2 = 20 * 85
# Geocoded rasters are padded to a north-up bounding box; the rotated swath fills ~70% of it.
GEOCODE_FILL = 0.7
# Float32 layers we keep: unw_phase, corr, conncomp, lv_theta, lv_phi, dem, amp (+ water mask).
LAYERS = 7.25
# GeoTIFF/zip compression of noisy float rasters is poor; assume 70% of raw size.
COMPRESSION = 0.7


def estimate_product_mb(job_type: str, looks: str = "20x4", n_bursts: int = 1) -> float:
    """Rough zipped size of one product in MB. Replace with a measured value as soon as possible."""
    spacing = PIXEL_SPACING_M[looks]
    if job_type.upper() == "INSAR_GAMMA":
        area_km2 = 250 * 170  # one IW frame
    else:
        area_km2 = n_bursts * BURST_AREA_KM2
    pixels = area_km2 * 1e6 / spacing**2 / GEOCODE_FILL
    return pixels * 4 * LAYERS * COMPRESSION / 1e6


@dataclass(frozen=True)
class Budget:
    job_type: str
    looks: str
    n_bursts: int
    n_jobs: int
    credits_per_job: int
    total_credits: int
    months_of_allowance: int
    product_mb: float
    product_mb_is_measured: bool
    total_gb: float

    def report(self) -> str:
        size_note = (
            "measured" if self.product_mb_is_measured else "ESTIMATE - measure first product"
        )
        return "\n".join(
            [
                f"Job type           : {self.job_type} ({self.looks} looks, "
                f"{PIXEL_SPACING_M[self.looks]} m pixels, {self.n_bursts} burst(s))",
                f"Interferograms     : {self.n_jobs}",
                f"Credits            : {self.credits_per_job} per job -> {self.total_credits} total",
                f"Monthly allowance  : {MONTHLY_CREDITS} credits -> {self.months_of_allowance} "
                f"month(s) of submissions",
                f"Download per job   : {self.product_mb:.0f} MB ({size_note})",
                f"Download total     : {self.total_gb:.1f} GB",
                f"Links expire after : {PRODUCT_EXPIRY_DAYS} days, so download each batch promptly",
                f"Costs from {CREDITS_URL} (checked {DOCS_CHECKED})",
            ]
        )


def plan_budget(
    n_jobs: int,
    job_type: str = "INSAR_ISCE_MULTI_BURST",
    looks: str = "20x4",
    n_bursts: int = 1,
    measured_product_mb: float | None = None,
) -> Budget:
    per_job = credits_per_job(job_type, looks, n_bursts)
    total = per_job * n_jobs
    mb = measured_product_mb or estimate_product_mb(job_type, looks, n_bursts)
    return Budget(
        job_type=job_type.upper(),
        looks=looks,
        n_bursts=n_bursts,
        n_jobs=n_jobs,
        credits_per_job=per_job,
        total_credits=total,
        months_of_allowance=max(1, math.ceil(total / MONTHLY_CREDITS)),
        product_mb=mb,
        product_mb_is_measured=measured_product_mb is not None,
        total_gb=n_jobs * mb / 1000,
    )


def live_costs() -> dict:  # pragma: no cover - needs Earthdata login and network
    """Current cost table from the HyP3 API (requires .netrc credentials)."""
    from hyp3_sdk import HyP3

    return HyP3().costs()
