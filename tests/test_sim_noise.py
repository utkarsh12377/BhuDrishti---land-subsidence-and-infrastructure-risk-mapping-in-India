from datetime import date

import numpy as np
import pytest

from bhudrishti.sim.noise import (
    C_BAND_COHERENCE,
    L_BAND_COHERENCE,
    NoiseConfig,
    date_screens,
    pair_noise,
    phase_std_from_coherence,
)

URBAN = np.array([[True, False]])


def test_coherence_decays_with_time_and_monsoon():
    short = C_BAND_COHERENCE.pair_coherence(URBAN, date(2019, 1, 1), date(2019, 1, 13))
    long = C_BAND_COHERENCE.pair_coherence(URBAN, date(2019, 1, 1), date(2019, 5, 1))
    monsoon = C_BAND_COHERENCE.pair_coherence(URBAN, date(2019, 7, 1), date(2019, 7, 13))
    assert short[0, 0] > short[0, 1]  # urban beats farmland
    assert (long < short).all()
    assert monsoon[0, 1] < short[0, 1] and monsoon[0, 0] == pytest.approx(short[0, 0])


def test_l_band_keeps_farmland_coherent_longer():
    d1, d2 = date(2026, 6, 1), date(2026, 8, 1)
    assert (
        L_BAND_COHERENCE.pair_coherence(URBAN, d1, d2)[0, 1]
        > 3 * C_BAND_COHERENCE.pair_coherence(URBAN, d1, d2)[0, 1]
    )


def test_cramer_rao_phase_std():
    assert phase_std_from_coherence(np.array(0.999), 20) < 0.01
    assert phase_std_from_coherence(np.array(0.2), 20) == pytest.approx(
        np.sqrt(0.96 / 1.6), rel=1e-6
    )
    assert np.isfinite(phase_std_from_coherence(np.array(0.0), 20))


def test_date_screens_shapes_and_components():
    rng = np.random.default_rng(0)
    dem = np.random.default_rng(1).normal(250, 20, (32, 40))
    cfg = NoiseConfig(ionosphere_rms_m=0.02)
    s = date_screens(6, dem, 80.0, np.deg2rad(39), rng, cfg)
    assert s.total.shape == (6, 32, 40)
    np.testing.assert_allclose(s.total, s.turbulent + s.stratified + s.ionosphere + s.other)
    assert 0.003 <= s.turbulent[0].std() <= 0.02
    assert s.ionosphere.std() > 0.01


def test_pair_noise_scales_with_coherence_and_wavelength():
    rng = np.random.default_rng(3)
    cfg = NoiseConfig(unwrap_error_probability=0.0)
    hi = pair_noise(np.full((64, 64), 0.9), 0.0555, rng, cfg, 80.0)
    lo = pair_noise(np.full((64, 64), 0.2), 0.0555, rng, cfg, 80.0)
    lband = pair_noise(np.full((64, 64), 0.2), 0.24, rng, cfg, 80.0)
    assert hi.std() < lo.std() < lband.std()


def test_unwrapping_errors_are_whole_cycles():
    rng = np.random.default_rng(5)
    cfg = NoiseConfig(unwrap_error_probability=1.0, looks=10**9)  # no decorrelation noise
    noise = pair_noise(np.full((64, 64), 0.1), 0.0555, rng, cfg, 80.0)
    jumps = np.unique(np.round(noise / (0.0555 / 2)))
    assert set(jumps) <= {-1.0, 0.0, 1.0} and len(jumps) == 2
