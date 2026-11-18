import numpy as np
import pytest

from bhudrishti.sim.deformation import Bowl, displacement_series, random_bowls, velocity_map


def test_bowl_shape_peak_and_orientation():
    b = Bowl(row=20, col=30, sigma_major_px=8, sigma_minor_px=3, angle_rad=0.0, rate_m_yr=-0.1)
    s = b.shape((40, 60))
    assert s[20, 30] == pytest.approx(1.0)
    assert s[20, 38] > s[28, 30]  # wider along columns (angle 0 = major axis along x)


def test_linear_bowl_displacement_matches_rate():
    b = Bowl(10, 10, 4, 4, 0, rate_m_yr=-0.11)
    t = np.array([0.0, 0.5, 1.0, 2.0])
    np.testing.assert_allclose(b.displacement(t), -0.11 * t)
    series = displacement_series([b], (21, 21), t)
    assert series[0].max() == 0 and series[-1, 10, 10] == pytest.approx(-0.22)


def test_seasonal_term_starts_at_zero_and_averages_out():
    b = Bowl(5, 5, 3, 3, 0, rate_m_yr=-0.05, seasonal_amp_m=0.02, seasonal_phase_rad=1.0)
    assert b.displacement(np.array([0.0]))[0] == pytest.approx(0.0)
    t = np.linspace(0, 4, 4 * 30 + 1)
    slope = np.polyfit(t, b.displacement(t), 1)[0]
    assert slope == pytest.approx(-0.05, abs=0.003)


def test_velocity_map_sums_bowls():
    bowls = [Bowl(5, 5, 2, 2, 0, -0.1), Bowl(5, 5, 2, 2, 0, -0.02)]
    assert velocity_map(bowls, (11, 11))[5, 5] == pytest.approx(-0.12)


def test_random_bowls_ranges():
    rng = np.random.default_rng(0)
    rates = []
    for _ in range(200):
        for b in random_bowls(rng, (64, 64)):
            assert -0.15 <= b.rate_m_yr <= -0.005
            assert b.sigma_minor_px <= b.sigma_major_px
            rates.append(b.rate_m_yr)
    assert len(rates) > 100
    assert np.median(np.abs(rates)) < 0.05  # log-uniform: plenty of slow bowls
