import numpy as np
import pytest

from bhudrishti.insar.phase import (
    SENTINEL1_WAVELENGTH_M,
    fringe_size_m,
    los_to_phase,
    phase_to_los,
    wavelength_from_frequency,
    wrap,
)


def test_sentinel1_wavelength():
    assert SENTINEL1_WAVELENGTH_M == pytest.approx(0.05547, abs=1e-5)


def test_one_fringe_is_half_a_wavelength():
    lam = SENTINEL1_WAVELENGTH_M
    assert fringe_size_m(lam) == pytest.approx(0.0277, abs=1e-4)
    assert phase_to_los(2 * np.pi, lam) == pytest.approx(-lam / 2)


def test_round_trip_and_sign_flip():
    los = np.array([-0.11, 0.0, 0.03])
    lam = 0.24
    np.testing.assert_allclose(phase_to_los(los_to_phase(los, lam), lam), los)
    np.testing.assert_allclose(phase_to_los(1.0, lam, phase_sign=-1), -phase_to_los(1.0, lam))
    with pytest.raises(ValueError):
        phase_to_los(1.0, lam, phase_sign=2)


def test_nisar_wavelength_from_frequency():
    assert wavelength_from_frequency(1.257e9) == pytest.approx(0.2385, abs=1e-3)


def test_wrap_range():
    x = np.linspace(-20, 20, 101)
    w = wrap(x)
    assert w.min() >= -np.pi and w.max() < np.pi
    np.testing.assert_allclose(np.exp(1j * w), np.exp(1j * x), atol=1e-12)
