from dataclasses import replace

import numpy as np
import pytest

from bhudrishti.ml.baseline import baseline_velocity
from bhudrishti.ml.dataset import simulated_sample
from bhudrishti.ml.evaluate import compute_metrics, pool_metrics
from bhudrishti.sim.noise import NoiseConfig
from bhudrishti.sim.scene import SENTINEL1, SceneConfig

QUIET = NoiseConfig(
    turbulence_rms_m=(0.0, 0.0),
    stratified_m_per_km=0.0,
    ionosphere_rms_m=0.0,
    orbital_ramp_m=0.0,
    dem_error_rms_m=0.0,
    looks=10**12,
    unwrap_error_probability=0.0,
)


def test_baseline_recovers_rate_without_noise_or_seasonality():
    cfg = SceneConfig(
        sensor=replace(SENTINEL1, noise=QUIET),
        grid=(32, 32),
        n_dates=16,
        n_bowls=(1, 1),
        drop_date_probability=0.0,
        seasonal_fraction=0.0,
        accel_probability=0.0,
    )
    s = simulated_sample(cfg, seed=0)
    v, std = baseline_velocity(s.x, height_correction=False)
    np.testing.assert_allclose(v, s.y, atol=1e-3)
    assert (std < 1e-3).all()
    assert s.y.min() < -0.4  # the scene really contains a bowl


def test_baseline_needs_three_dates():
    x = np.zeros((2 * 16 + 2, 8, 8), np.float32)
    x[16:18] = 1.0
    with pytest.raises(ValueError):
        baseline_velocity(x)


def test_metrics_perfect_and_biased():
    truth = np.array([[-5.0, 0.0], [0.0, -2.0]])
    valid = np.ones_like(truth, bool)
    m = compute_metrics(truth, truth, valid, sigma=np.full_like(truth, 0.1))
    assert m.rmse == 0 and m.f1 == 1 and m.coverage_95 == 1
    b = compute_metrics(truth + 1.0, truth, valid, sigma=np.full_like(truth, 0.1))
    assert b.bias == pytest.approx(1.0) and b.coverage_95 == 0
    assert b.recall == pytest.approx(0.5)  # -2 + 1 = -1 is no longer below -1


def test_metrics_ignore_invalid_and_pool():
    truth = np.array([0.0, -3.0, np.nan])
    pred = np.array([0.0, -3.0, 100.0])
    m = compute_metrics(pred, truth, np.array([True, True, True]))
    assert m.n_pixels == 2 and m.rmse == 0 and np.isnan(m.coverage_95)
    pooled = pool_metrics([(pred, truth, np.ones(3, bool), None)] * 2)
    assert pooled.n_pixels == 4
    assert set(m.as_dict()) >= {"rmse", "f1", "coverage_95"}
