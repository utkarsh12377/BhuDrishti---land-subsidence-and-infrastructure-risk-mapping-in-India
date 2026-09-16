from datetime import date

import pytest

from bhudrishti.config import get_region
from bhudrishti.data.s1_search import (
    build_burst_stack,
    check_contiguous,
    search_bursts,
    search_slc,
    summarise_tracks,
)

# Property dicts shaped like asf_search results (granule names follow the real patterns).


def _slc(day, path=27, direction="ASCENDING", frame=86, platform="Sentinel-1A"):
    return {
        "sceneName": f"S1A_IW_SLC__1SDV_{day.replace('-', '')}T125452_X",
        "startTime": f"{day}T12:54:52Z",
        "platform": platform,
        "flightDirection": direction,
        "pathNumber": path,
        "frameNumber": frame,
        "bytes": 4_441_067_803,
    }


def _burst(day, burst_id, pol="VV", direction="ASCENDING"):
    path = int(burst_id.split("_")[0])
    num, swath = burst_id.split("_")[1:]
    return {
        "sceneName": f"S1_{num}_{swath}_{day.replace('-', '')}T125452_{pol}_ABCD-BURST",
        "startTime": f"{day}T12:54:52Z",
        "platform": "Sentinel-1A",
        "flightDirection": direction,
        "pathNumber": path,
        "polarization": pol,
        "bytes": 200_000_000,
        "burst": {"fullBurstID": burst_id, "subswath": swath},
    }


class FakeSearch:
    def __init__(self, results):
        self.results = results
        self.kwargs = None

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return self.results


def test_search_slc_passes_aoi_and_dates():
    fake = FakeSearch([_slc("2016-01-12"), _slc("2016-01-24")])
    region = get_region("kapashera")
    recs = search_slc(region, search=fake)
    assert fake.kwargs["intersectsWith"] == region.aoi_wkt
    assert fake.kwargs["start"] == "2014-10-01"
    assert [r.acq_date for r in recs] == [date(2016, 1, 12), date(2016, 1, 24)]


def test_summarise_tracks_merges_frames_of_same_track():
    fake = FakeSearch(
        [
            _slc("2015-01-01", frame=87),
            _slc("2015-01-13", frame=86),
            _slc("2015-02-18", frame=86),
            _slc("2015-01-05", path=136, direction="DESCENDING", frame=496),
        ]
    )
    summaries = summarise_tracks(search_slc(get_region("kapashera"), search=fake))
    asc = summaries[0]
    assert (asc.direction, asc.path, asc.n_dates) == ("ASCENDING", 27, 3)
    assert asc.max_gap_days == 36
    assert asc.median_gap_days == 24
    assert "track  27" in asc.describe()


def test_search_bursts_filters_polarisation():
    fake = FakeSearch(
        [_burst("2015-03-12", "027_056011_IW2"), _burst("2015-03-12", "027_056011_IW2", pol="VH")]
    )
    recs = search_bursts(get_region("kapashera"), search=fake)
    assert len(recs) == 1 and recs[0].polarization == "VV"
    assert recs[0].subswath == "IW2" and recs[0].burst_number == 56011


def test_burst_stack_drops_incomplete_dates_and_orders_granules():
    days = ["2015-03-12", "2015-03-24", "2015-04-05", "2015-04-17", "2015-04-29"]
    results = []
    for d in days:
        results.append(_burst(d, "027_056012_IW2"))
        if d != "2015-04-05":
            results.append(_burst(d, "027_056011_IW2"))
    recs = search_bursts(get_region("kapashera"), search=FakeSearch(results))
    stack = build_burst_stack(recs, "ascending", 27)
    assert stack.burst_ids == ("027_056011_IW2", "027_056012_IW2")
    assert stack.dropped_dates == [date(2015, 4, 5)]
    assert len(stack.dates) == 4
    first = stack.granules[date(2015, 3, 12)]
    assert first[0].startswith("S1_056011") and first[1].startswith("S1_056012")


def test_check_contiguous_rejects_gaps_and_mixed_tracks():
    check_contiguous(["027_056011_IW2", "027_056012_IW2"])
    check_contiguous(["027_056011_IW1", "027_056012_IW2", "027_056011_IW2"])
    with pytest.raises(ValueError, match="Gap"):
        check_contiguous(["027_056011_IW2", "027_056013_IW2"])
    with pytest.raises(ValueError, match="several relative orbits"):
        check_contiguous(["027_056011_IW2", "136_290876_IW1"])
    with pytest.raises(ValueError, match="not neighbours"):
        check_contiguous(["027_056011_IW1", "027_056011_IW3"])
    with pytest.raises(ValueError, match="Not a full burst ID"):
        check_contiguous(["IW2"])


def test_missing_burst_metadata_is_an_error():
    bad = _slc("2015-01-01")
    with pytest.raises(ValueError, match="fullBurstID"):
        search_bursts(get_region("kapashera"), search=FakeSearch([bad | {"polarization": "VV"}]))
