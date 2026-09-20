from datetime import date, timedelta

import pytest

from bhudrishti.data.network import connected_components, select_sbas_pairs


def _dates(start, n, step=12):
    d0 = date.fromisoformat(start)
    return [d0 + timedelta(days=step * i) for i in range(n)]


def test_nearest_neighbour_pairs_without_annual():
    net = select_sbas_pairs(_dates("2018-01-01", 5), n_neighbours=2, annual=False)
    # 4 one-step pairs + 3 two-step pairs
    assert net.n_pairs == 7
    assert max(net.temporal_baselines()) == 24
    assert all(a < b for a, b in net.pairs)


def test_max_temporal_baseline_is_respected():
    net = select_sbas_pairs(
        _dates("2018-01-01", 10), n_neighbours=5, max_temporal_days=36, annual=False
    )
    assert max(net.temporal_baselines()) <= 36


def test_annual_pairs_added():
    dates = _dates("2017-01-01", 40)  # ~16 months at 12-day spacing
    net = select_sbas_pairs(dates, n_neighbours=1, annual=True)
    long = [b for b in net.temporal_baselines() if b > 300]
    assert long, "expected some ~1-year pairs"
    assert all(abs(b - 365) <= 24 for b in long)


def test_data_gap_is_bridged_and_reported():
    dates = _dates("2016-01-01", 5) + _dates("2016-09-01", 5)  # ~6-month hole
    net = select_sbas_pairs(dates, n_neighbours=2, max_temporal_days=48, annual=False)
    assert len(net.bridges) == 1
    a, b = net.bridges[0]
    assert a == dates[4] and b == dates[5]
    assert len(connected_components(net.dates, net.pairs)) == 1


def test_degree_counts_every_date():
    net = select_sbas_pairs(_dates("2019-01-01", 6), n_neighbours=3, annual=False)
    deg = net.degree()
    assert set(deg) == set(net.dates)
    assert sum(deg.values()) == 2 * net.n_pairs


def test_duplicate_dates_are_ignored():
    d = _dates("2019-01-01", 3)
    net = select_sbas_pairs(d + d, n_neighbours=1, annual=False)
    assert net.dates == d


def test_invalid_neighbours():
    with pytest.raises(ValueError):
        select_sbas_pairs(_dates("2019-01-01", 3), n_neighbours=0)
