from datetime import date

import numpy as np
import pytest

from bhudrishti.config import get_region
from bhudrishti.insar.benchmark import compare_with_benchmark
from bhudrishti.insar.checks import (
    SignConventionError,
    check_subsidence_sign,
    stable_area_offset,
)

# Synthetic bowl centred on Kapashera, used only to test the comparison logic.
REGION = get_region("kapashera")
LON, LAT = np.meshgrid(np.linspace(76.98, 77.18, 120), np.linspace(28.62, 28.44, 110))
INC = np.deg2rad(39.0)


def _bowl(peak_vertical_m_yr):
    d2 = ((LON - REGION.centre[0]) * 97.7) ** 2 + ((LAT - REGION.centre[1]) * 111.2) ** 2
    up = peak_vertical_m_yr * np.exp(-d2 / (2 * 1.2**2))
    return up * np.cos(INC)  # LOS for purely vertical motion


def test_fast_bowl_is_consistent_with_benchmark():
    cmp = compare_with_benchmark(
        REGION, _bowl(-0.14), INC, LON, LAT, (date(2015, 11, 1), date(2020, 12, 31))
    )
    assert cmp.peak_vertical_cm_yr == pytest.approx(-14, abs=0.6)
    assert cmp.peak_los_cm_yr == pytest.approx(-14 * np.cos(INC), abs=0.6)
    assert cmp.consistent()
    assert ": CONSISTENT" in cmp.report()
    assert cmp.period_overlap_years == pytest.approx(5.17, abs=0.05)


def test_slow_bowl_is_reported_as_not_consistent():
    cmp = compare_with_benchmark(
        REGION, _bowl(-0.05), INC, LON, LAT, (date(2015, 11, 1), date(2020, 12, 31))
    )
    assert not cmp.consistent()
    assert "NOT CONSISTENT" in cmp.report()


def test_region_without_benchmark():
    with pytest.raises(ValueError):
        compare_with_benchmark(
            get_region("kurukshetra"), _bowl(-0.1), INC, LON, LAT, (date(2020, 1, 1),) * 2
        )


def test_sign_check_catches_flipped_products():
    stats = check_subsidence_sign(_bowl(-0.1), LON, LAT, REGION.centre)
    assert stats.median < 0
    with pytest.raises(SignConventionError, match="sign convention"):
        check_subsidence_sign(-_bowl(-0.1), LON, LAT, REGION.centre)


def test_stable_area_offset_near_zero_far_from_bowl():
    assert abs(stable_area_offset(_bowl(-0.1), LON, LAT, [REGION.centre])) < 1e-6
