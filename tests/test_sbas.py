from datetime import date, timedelta

import numpy as np
import pytest

from bhudrishti.data.network import select_sbas_pairs
from bhudrishti.insar.sbas import (
    decimal_years,
    design_matrix,
    fit_velocity,
    invert_network,
)

DATES = [date(2018, 1, 1) + timedelta(days=12 * i) for i in range(40)]


def _truth(rows=4, cols=5, rate=-0.11):
    t = decimal_years(DATES)
    rates = np.linspace(rate, 0, rows * cols).reshape(rows, cols)
    return t[:, None, None] * rates[None], rates


def _ifgs(ts, pairs):
    idx = {d: i for i, d in enumerate(DATES)}
    return np.stack([ts[idx[b]] - ts[idx[a]] for a, b in pairs])


def test_design_matrix_rows():
    A = design_matrix(DATES[:3], [(DATES[0], DATES[1]), (DATES[1], DATES[2])])
    np.testing.assert_array_equal(A, [[1, 0], [-1, 1]])
    with pytest.raises(ValueError):
        design_matrix(DATES[:3], [(DATES[2], DATES[1])])


def test_exact_inversion_recovers_series_and_rate():
    ts, rates = _truth()
    net = select_sbas_pairs(DATES, n_neighbours=3)
    res = invert_network(_ifgs(ts, net.pairs), DATES, net.pairs, wavelength_m=0.0555)
    np.testing.assert_allclose(res.timeseries, ts, atol=1e-10)
    np.testing.assert_allclose(res.temporal_coherence, 1.0, atol=1e-9)
    fit = fit_velocity(res.timeseries, DATES, seasonal=False)
    np.testing.assert_allclose(fit.velocity, rates, atol=1e-10)


def test_noise_is_averaged_and_lowers_temporal_coherence():
    ts, rates = _truth()
    net = select_sbas_pairs(DATES, n_neighbours=3)
    rng = np.random.default_rng(0)
    noisy = _ifgs(ts, net.pairs) + rng.normal(0, 0.004, (net.n_pairs, *ts.shape[1:]))
    res = invert_network(noisy, DATES, net.pairs, wavelength_m=0.0555)
    fit = fit_velocity(res.timeseries, DATES, seasonal=False)
    assert np.abs(fit.velocity - rates).max() < 0.005  # < 0.5 cm/yr
    assert (res.temporal_coherence < 0.99).all()
    assert (fit.velocity_std > 0).all()


def test_missing_interferograms_handled_and_disconnected_pixels_nan():
    ts, _ = _truth(rows=2, cols=2)
    pairs = [(DATES[i], DATES[i + 1]) for i in range(len(DATES) - 1)]
    ifgs = _ifgs(ts, pairs)
    ifgs[5, 0, 0] = np.nan  # breaks the only chain for this pixel
    res = invert_network(ifgs, DATES, pairs)
    assert np.isnan(res.timeseries[1:, 0, 0]).all()
    np.testing.assert_allclose(res.timeseries[:, 1, 1], ts[:, 1, 1], atol=1e-12)

    net = select_sbas_pairs(DATES, n_neighbours=3)
    ifgs = _ifgs(ts, net.pairs)
    ifgs[5, 0, 0] = np.nan  # redundant network survives one missing pair
    res = invert_network(ifgs, DATES, net.pairs)
    np.testing.assert_allclose(res.timeseries[:, 0, 0], ts[:, 0, 0], atol=1e-12)


def test_seasonal_term_separates_from_trend():
    t = decimal_years(DATES)
    ts = (-0.08 * t + 0.015 * np.sin(2 * np.pi * t + 0.4))[:, None, None] * np.ones((1, 2, 2))
    fit = fit_velocity(ts, DATES, seasonal=True)
    np.testing.assert_allclose(fit.velocity, -0.08, atol=1e-10)
    np.testing.assert_allclose(fit.seasonal_amplitude, 0.015, atol=1e-10)


def test_fit_needs_enough_dates():
    with pytest.raises(ValueError):
        fit_velocity(np.zeros((3, 1, 1)), DATES[:3], seasonal=True)


def test_length_mismatch():
    with pytest.raises(ValueError):
        invert_network(np.zeros((2, 1, 1)), DATES[:3], [(DATES[0], DATES[1])])
