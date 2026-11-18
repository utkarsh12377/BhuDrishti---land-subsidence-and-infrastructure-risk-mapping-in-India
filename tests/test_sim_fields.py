import numpy as np
import pytest

from bhudrishti.sim.fields import power_law_field, smooth_mask


def _radial_power(field):
    p = np.abs(np.fft.fft2(field)) ** 2
    ky, kx = np.meshgrid(
        np.fft.fftfreq(field.shape[0]), np.fft.fftfreq(field.shape[1]), indexing="ij"
    )
    k = np.hypot(kx, ky)
    lo = p[(k > 0.02) & (k < 0.04)].mean()
    hi = p[(k > 0.2) & (k < 0.4)].mean()
    return lo, hi


def test_rms_and_zero_mean():
    f = power_law_field((128, 128), 8 / 3, 80.0, np.random.default_rng(0), rms=0.01)
    assert f.std() == pytest.approx(0.01)
    assert abs(f.mean()) < 1e-12


def test_spectral_slope_close_to_beta():
    rng = np.random.default_rng(1)
    slopes = []
    for _ in range(5):
        f = power_law_field((256, 256), 8 / 3, 1.0, rng)
        lo, hi = _radial_power(f)
        slopes.append(np.log(lo / hi) / np.log(10))  # power ratio over one decade of k
    assert np.mean(slopes) == pytest.approx(8 / 3, abs=0.4)


def test_reproducible_with_seed():
    a = power_law_field((32, 32), 2.5, 80.0, np.random.default_rng(7))
    b = power_law_field((32, 32), 2.5, 80.0, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)


def test_smooth_mask_fraction():
    m = smooth_mask((100, 100), 0.25, 80.0, np.random.default_rng(2))
    assert m.mean() == pytest.approx(0.25, abs=0.01)
    assert not smooth_mask((10, 10), 0.0, 80.0, np.random.default_rng(2)).any()
    with pytest.raises(ValueError):
        smooth_mask((10, 10), 1.5, 80.0, np.random.default_rng(2))
