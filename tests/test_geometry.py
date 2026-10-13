import numpy as np
import pytest

from bhudrishti.insar.geometry import (
    decompose_asc_desc,
    enu_to_los,
    incidence_from_hyp3,
    los_to_vertical,
    los_unit_from_hyp3,
    los_unit_from_mintpy,
)

# Typical Sentinel-1 geometry over Delhi: incidence ~39 deg.
# Ascending (right-looking, flying north): satellite is WEST of the pixel.
# Descending (flying south): satellite is EAST of the pixel.
INC = np.deg2rad(39.0)


def _unit(heading_to_sat_deg_from_east):
    theta = np.pi / 2 - INC  # elevation of ground->satellite vector
    return los_unit_from_hyp3(theta, np.deg2rad(heading_to_sat_deg_from_east))


UNIT_ASC = _unit(180 - 12)  # pointing roughly west
UNIT_DESC = _unit(12)  # pointing roughly east


def test_unit_vectors_are_unit_length_and_point_up():
    for u in (UNIT_ASC, UNIT_DESC):
        assert np.linalg.norm(u) == pytest.approx(1.0)
        assert u[2] == pytest.approx(np.cos(INC))
    assert UNIT_ASC[0] < 0 < UNIT_DESC[0]


def test_hyp3_and_mintpy_conventions_agree():
    # MintPy azimuth: from north, counter-clockwise, of the ground->satellite vector.
    # Pointing west-ish (168 deg from east) = 78 deg counter-clockwise from north.
    mintpy = los_unit_from_mintpy(np.rad2deg(INC), 78.0)
    np.testing.assert_allclose(mintpy, UNIT_ASC, atol=1e-12)


def test_incidence_from_hyp3():
    assert incidence_from_hyp3(np.pi / 2 - INC) == pytest.approx(INC)


def test_sinking_ground_gives_negative_los_and_larger_vertical():
    up = -0.11  # 11 cm down
    d_los = enu_to_los(0.0, 0.0, up, UNIT_ASC)
    assert d_los < 0
    assert abs(d_los) < abs(up)
    assert los_to_vertical(d_los, INC) == pytest.approx(up)


def test_vertical_conversion_rejects_grazing_angles():
    with pytest.raises(ValueError):
        los_to_vertical(0.01, np.deg2rad(75))


def test_decomposition_recovers_east_and_up():
    rng = np.random.default_rng(1)
    east = rng.normal(0, 0.01, (5, 5))
    up = rng.normal(-0.05, 0.02, (5, 5))
    d_asc = enu_to_los(east, 0, up, UNIT_ASC)
    d_desc = enu_to_los(east, 0, up, UNIT_DESC)
    e_hat, u_hat = decompose_asc_desc(d_asc, d_desc, UNIT_ASC, UNIT_DESC)
    np.testing.assert_allclose(e_hat, east, atol=1e-12)
    np.testing.assert_allclose(u_hat, up, atol=1e-12)


def test_vertical_only_assumption_is_biased_by_east_motion():
    east, up = 0.02, -0.05
    d_asc = enu_to_los(east, 0, up, UNIT_ASC)
    naive = los_to_vertical(d_asc, INC)
    assert abs(naive - up) > 0.01  # 2 cm east motion leaks in
    _, u_hat = decompose_asc_desc(d_asc, enu_to_los(east, 0, up, UNIT_DESC), UNIT_ASC, UNIT_DESC)
    assert u_hat == pytest.approx(up)


def test_singular_geometry_is_nan():
    e, u = decompose_asc_desc(0.01, 0.01, UNIT_ASC, UNIT_ASC)
    assert np.isnan(e) and np.isnan(u)
