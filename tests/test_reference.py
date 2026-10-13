import numpy as np
import pytest

from bhudrishti.insar.reference import apply_reference, choose_reference, haversine_km

LON = np.linspace(76.98, 77.18, 60)
LAT = np.linspace(28.62, 28.44, 50)  # north-up raster: latitude decreases down the rows
CENTRE = (77.0823, 28.5273)


def _coh():
    rng = np.random.default_rng(3)
    coh = rng.uniform(0.3, 0.7, (50, 60))
    coh[5:15, 5:15] = 0.95  # a highly coherent town far from the bowl, north-west
    coh[22:32, 28:38] = 0.97  # even more coherent, but right on top of the bowl
    return coh


def test_haversine_one_degree_latitude():
    assert haversine_km(77, 28, 77, 29) == pytest.approx(111.2, abs=0.2)


def test_reference_avoids_deformation_centre():
    choice = choose_reference(_coh(), LON, LAT, exclude_centres=[CENTRE], exclude_radius_km=4)
    assert 5 <= choice.row < 15 and 5 <= choice.col < 15
    assert choice.nearest_deformation_km >= 4
    assert "Reference pixel" in choice.explain()


def test_without_exclusion_it_would_pick_the_bowl():
    choice = choose_reference(_coh(), LON, LAT)
    assert 22 <= choice.row < 32  # shows why the exclusion rule matters


def test_threshold_is_relaxed_and_reported():
    coh = np.full((20, 20), 0.72)
    choice = choose_reference(coh, np.linspace(0, 1, 20), np.linspace(1, 0, 20))
    assert choice.min_coherence_used == pytest.approx(0.7)


def test_velocity_smoothness_breaks_ties():
    coh = np.full((30, 30), 0.9)
    vel = np.random.default_rng(0).normal(0, 0.02, (30, 30))
    vel[20:28, 20:28] = 0.0  # smooth, stable patch
    choice = choose_reference(coh, np.linspace(0, 1, 30), np.linspace(1, 0, 30), velocity=vel)
    assert 20 <= choice.row < 28 and 20 <= choice.col < 28
    assert choice.local_velocity_std == pytest.approx(0.0, abs=1e-6)


def test_no_candidate_raises():
    with pytest.raises(RuntimeError):
        choose_reference(np.full((10, 10), 0.2), np.arange(10.0), np.arange(10.0))


def test_apply_reference_zeroes_reference_window():
    stack = np.random.default_rng(1).normal(size=(4, 20, 20)) + 5
    out = apply_reference(stack, 10, 10, window=3)
    np.testing.assert_allclose(out[:, 9:12, 9:12].mean(axis=(1, 2)), 0, atol=1e-12)
    with pytest.raises(ValueError):
        apply_reference(np.full((5, 5), np.nan), 2, 2)
