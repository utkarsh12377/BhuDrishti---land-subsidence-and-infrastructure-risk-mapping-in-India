import numpy as np
import pytest

from bhudrishti.insar.atmosphere import deramp, remove_height_correlation


def _dem(rows=40, cols=50):
    yy, xx = np.mgrid[0:rows, 0:cols]
    return 200 + 300 * np.exp(-((xx - 30) ** 2 + (yy - 10) ** 2) / 150.0)


def test_height_correlation_removed_but_offset_kept():
    dem = _dem()
    signal = np.zeros_like(dem)
    stratified = 0.02 * (dem - dem.mean()) / 1000  # 2 cm per km of height
    maps = np.stack([signal + stratified + 0.005, signal - stratified])
    out, coefs = remove_height_correlation(maps, dem)
    np.testing.assert_allclose(out[0], 0.005, atol=1e-12)
    np.testing.assert_allclose(out[1], 0.0, atol=1e-12)
    assert coefs[0, 1] == pytest.approx(0.02)


def test_masking_protects_a_low_lying_bowl():
    dem = _dem()
    bowl = np.zeros_like(dem)
    bowl[25:35, 5:15] = -0.05  # sits on low ground
    stratified = 0.03 * (dem - dem.mean()) / 1000
    mask = bowl == 0
    out, _ = remove_height_correlation(bowl + stratified, dem, mask=mask)
    np.testing.assert_allclose(out[mask], 0.0, atol=1e-10)
    assert out[30, 10] == pytest.approx(-0.05, abs=1e-10)


def test_deramp_plane_and_quadratic():
    yy, xx = np.mgrid[0:30, 0:40].astype(float)
    ramp = 0.001 * xx - 0.002 * yy + 0.3
    np.testing.assert_allclose(deramp(ramp)[0], 0.0, atol=1e-12)
    quad = ramp + 1e-5 * xx**2
    assert np.abs(deramp(quad, order=1)[0]).max() > 1e-4
    np.testing.assert_allclose(deramp(quad, order=2)[0], 0.0, atol=1e-10)
    with pytest.raises(ValueError):
        deramp(ramp, order=3)


def test_too_few_pixels_left_unchanged():
    m = np.ones((5, 5))
    out, coefs = deramp(m, mask=np.zeros((5, 5), bool))
    np.testing.assert_array_equal(out, m)
    assert np.isnan(coefs).all()
