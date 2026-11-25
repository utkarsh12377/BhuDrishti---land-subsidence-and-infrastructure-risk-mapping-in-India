import numpy as np
import pytest

from bhudrishti.insar.sbas import fit_velocity, invert_network
from bhudrishti.sim.guard import SimulatedDataError, is_simulated, require_real
from bhudrishti.sim.noise import NoiseConfig
from bhudrishti.sim.scene import SENTINEL1, SceneConfig, nisar_config, simulate_stack


def test_stack_shapes_and_simulated_flag():
    s = simulate_stack(SceneConfig(grid=(32, 32), n_dates=10), seed=1)
    assert s.simulated and is_simulated(s)
    assert s.ifgs.shape == s.coherence.shape == (len(s.pairs), 32, 32)
    assert s.true_los_deformation.shape == (len(s.dates), 32, 32)
    ds = s.to_dataset()
    assert ds.attrs["simulated"] == 1 and "SIMULATED" in ds.attrs["WARNING"]
    assert is_simulated(ds)
    with pytest.raises(SimulatedDataError):
        require_real(ds)


def test_same_seed_same_stack():
    a = simulate_stack(SceneConfig(grid=(16, 16), n_dates=6), seed=42)
    b = simulate_stack(SceneConfig(grid=(16, 16), n_dates=6), seed=42)
    np.testing.assert_array_equal(a.ifgs, b.ifgs)


def test_noise_free_stack_inverts_to_truth():
    quiet = NoiseConfig(
        turbulence_rms_m=(0.0, 0.0),
        stratified_m_per_km=0.0,
        ionosphere_rms_m=0.0,
        orbital_ramp_m=0.0,
        dem_error_rms_m=0.0,
        looks=10**12,
        unwrap_error_probability=0.0,
    )
    from dataclasses import replace

    cfg = SceneConfig(
        sensor=replace(SENTINEL1, noise=quiet),
        grid=(24, 24),
        n_dates=12,
        n_bowls=(2, 2),
        drop_date_probability=0.0,
    )
    s = simulate_stack(cfg, seed=3)
    res = invert_network(s.ifgs, s.dates, s.pairs)
    np.testing.assert_allclose(res.timeseries, s.true_los_deformation, atol=1e-6)
    # turbulence_rms 0 -> power_law_field with rms 0 -> zero screens
    assert np.abs(s.nuisance).max() < 1e-9


def test_closure_of_date_screens():
    s = simulate_stack(SceneConfig(grid=(16, 16), n_dates=8, drop_date_probability=0.0), seed=7)
    idx = {d: i for i, d in enumerate(s.dates)}
    # nuisance in an interferogram is the difference of its two date screens
    a, b = s.pairs[0]
    nuisance_pair = s.nuisance[idx[b]] - s.nuisance[idx[a]]
    deformation_pair = s.true_los_deformation[idx[b]] - s.true_los_deformation[idx[a]]
    residual = s.ifgs[0] - nuisance_pair - deformation_pair
    assert np.abs(residual).max() < 0.05  # only decorrelation noise / unwrapping jumps left


def test_nisar_preset_is_l_band_and_short():
    s = simulate_stack(nisar_config(grid=(16, 16)), seed=0)
    assert s.sensor == "nisar" and s.wavelength_m == pytest.approx(0.24)
    assert s.dates[0].year == 2026 and len(s.dates) <= 15


def test_velocity_label_consistent_with_series():
    s = simulate_stack(SceneConfig(grid=(32, 32), n_dates=30, n_bowls=(1, 1)), seed=11)
    fit = fit_velocity(s.true_los_deformation, s.dates, seasonal=True)
    centre = np.unravel_index(np.argmin(s.true_los_velocity), s.true_los_velocity.shape)
    b = s.bowls[0]
    if b.accel_m_yr2 == 0:
        assert fit.velocity[centre] == pytest.approx(s.true_los_velocity[centre], rel=0.05)


def test_variable_record_length():
    lengths = {
        len(
            simulate_stack(
                SceneConfig(grid=(8, 8), n_dates_range=(5, 9), drop_date_probability=0.0), seed=k
            ).dates
        )
        for k in range(30)
    }
    assert lengths <= set(range(5, 10)) and len(lengths) > 2
