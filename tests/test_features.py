from datetime import date, timedelta

import numpy as np
import pytest

from bhudrishti.ml.features import n_channels, slot_index, stack_to_input, timeseries_to_input
from bhudrishti.sim.scene import SceneConfig, simulate_stack

D = [date(2026, 6, 17) + timedelta(days=12 * i) for i in range(6)]


def test_slot_index_snaps_to_12_days():
    dates = [D[0], D[0] + timedelta(days=13), D[0] + timedelta(days=35)]
    np.testing.assert_array_equal(slot_index(dates), [0, 1, 3])


def test_layout_and_units():
    ts = np.stack([np.full((4, 4), -0.01 * i) for i in range(6)])
    ts[:, 0, 0] += 0.0  # median referencing keeps a uniform series at zero
    ts[:, 1, 1] -= np.arange(6) * 0.02  # a sinking pixel
    inp = timeseries_to_input(ts, D, np.full((4, 4), 0.8), np.full((4, 4), 220.0), n_slots=8)
    assert inp.x.shape == (n_channels(8), 4, 4)
    assert inp.slots_used == 6
    assert inp.x[5, 1, 1] == pytest.approx(-10.0)  # -0.1 m relative -> -10 cm
    assert inp.x[5, 0, 0] == pytest.approx(0.0)
    np.testing.assert_array_equal(inp.x[8:16, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0])
    assert inp.valid.all()


def test_dates_beyond_slots_are_dropped_and_low_coherence_invalid():
    ts = np.zeros((6, 3, 3))
    coh = np.full((3, 3), 0.9)
    coh[0, 0] = 0.1
    inp = timeseries_to_input(ts, D, coh, np.zeros((3, 3)), n_slots=4)
    assert inp.slots_used == 4 and not inp.valid[0, 0]
    with pytest.raises(ValueError):
        timeseries_to_input(ts[:3], D, coh, np.zeros((3, 3)))


def test_from_simulated_stack():
    s = simulate_stack(SceneConfig(grid=(32, 32), n_dates=12), seed=0)
    inp = stack_to_input(s.ifgs, s.coherence, s.dates, s.pairs, s.dem)
    assert inp.x.shape == (34, 32, 32) and inp.x.dtype == np.float32
    assert np.isfinite(inp.x).all()
