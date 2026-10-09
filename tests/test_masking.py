import numpy as np
import pytest

from bhudrishti.insar.masking import apply_mask, coherent_fraction, main_component, quality_mask


def test_coherent_fraction_treats_nan_as_bad():
    coh = np.array([[[0.9, np.nan]], [[0.8, 0.9]], [[0.1, 0.9]], [[0.9, 0.9]]])
    frac = coherent_fraction(coh, 0.5)
    np.testing.assert_allclose(frac, [[0.75, 0.75]])


def test_quality_mask_reasons_add_up():
    rng = np.random.default_rng(0)
    coh = rng.uniform(0.6, 1.0, size=(10, 4, 4))
    coh[:, 0, 0] = 0.1  # always incoherent
    water = np.ones((4, 4), dtype=np.uint8)
    water[3, 3] = 0
    tcoh = np.full((4, 4), 0.95)
    tcoh[1, 1] = 0.3
    keep, report = quality_mask(coh, water_mask=water, temporal_coherence=tcoh)
    assert not keep[0, 0] and not keep[3, 3] and not keep[1, 1]
    assert report.kept == 13
    assert report.reasons == {"water": 1, "low coherence": 1, "temporal coherence": 1}
    assert "13/16" in report.describe()


def test_main_component_picks_largest():
    cc = np.array([[0, 1, 1], [2, 2, 2], [2, 0, 1]])
    np.testing.assert_array_equal(main_component(cc), cc == 2)
    assert not main_component(np.zeros((2, 2), int)).any()


def test_conncomp_check():
    coh = np.full((4, 2, 2), 0.9)
    cc = np.ones((4, 2, 2), dtype=int)
    cc[:, 0, 1] = 2  # small separate component in every pair
    keep, report = quality_mask(coh, conncomp_stack=cc)
    assert not keep[0, 1] and report.reasons["unwrapping component"] == 1


def test_apply_mask_on_stack():
    stack = np.ones((3, 2, 2))
    mask = np.array([[True, False], [True, True]])
    out = apply_mask(stack, mask)
    assert np.isnan(out[:, 0, 1]).all() and np.isfinite(out[:, 1, 1]).all()
    assert stack[0, 0, 1] == 1  # input untouched


def test_shape_check():
    with pytest.raises(ValueError):
        quality_mask(np.ones((2, 2)))
