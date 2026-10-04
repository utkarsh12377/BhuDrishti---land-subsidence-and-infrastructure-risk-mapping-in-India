import json
import zipfile
from datetime import date

import pytest

from bhudrishti.data.hyp3_jobs import (
    InsufficientCreditsError,
    batch_name,
    prepare_jobs,
    submit_jobs,
    unzip_product,
)
from bhudrishti.data.network import Network
from bhudrishti.data.s1_search import BurstStack

D1, D2, D3 = date(2016, 1, 1), date(2016, 1, 13), date(2016, 1, 25)


def _stack():
    s = BurstStack("ASCENDING", 27, ("027_056011_IW2", "027_056012_IW2"))
    for d in (D1, D2, D3):
        tag = d.strftime("%Y%m%d")
        s.granules[d] = (f"S1_056011_IW2_{tag}_VV", f"S1_056012_IW2_{tag}_VV")
    return s


def fake_prepare(reference, secondary, name, apply_water_mask, looks):
    return {
        "job_type": "INSAR_ISCE_MULTI_BURST",
        "name": name,
        "job_parameters": {
            "reference": reference,
            "secondary": secondary,
            "apply_water_mask": apply_water_mask,
            "looks": looks,
        },
    }


class FakeJob:
    def __init__(self, i):
        self.job_id = f"job-{i}"


class FakeHyP3:
    def __init__(self, credits):
        self.credits = credits
        self.calls = []

    def check_credits(self):
        return self.credits

    def submit_prepared_jobs(self, jobs):
        self.calls.append(len(jobs))
        start = sum(self.calls[:-1])
        return [FakeJob(start + i) for i in range(len(jobs))]


def test_batch_name_has_no_personal_info():
    assert batch_name("kapashera", _stack()) == "bhudrishti-kapashera-A027"


def test_prepare_jobs_pairs_granules_burst_by_burst():
    net = Network([D1, D2, D3], [(D1, D2), (D1, D3)])
    jobs = prepare_jobs("kapashera", _stack(), net, prepare=fake_prepare)
    assert len(jobs) == 2
    p = jobs[0]["job_parameters"]
    assert p["reference"] == ["S1_056011_IW2_20160101_VV", "S1_056012_IW2_20160101_VV"]
    assert p["secondary"][0].endswith("20160113_VV")
    assert p["looks"] == "20x4" and p["apply_water_mask"] is True


def test_prepare_rejects_dates_outside_stack():
    net = Network([D1, date(2017, 1, 1)], [(D1, date(2017, 1, 1))])
    with pytest.raises(ValueError, match="missing from the stack"):
        prepare_jobs("kapashera", _stack(), net, prepare=fake_prepare)


def test_submit_requires_explicit_confirmation():
    with pytest.raises(PermissionError, match="confirm=True"):
        submit_jobs([{}] * 3, n_bursts=2, looks="20x4", hyp3=FakeHyP3(100))


def test_submit_checks_credits():
    with pytest.raises(InsufficientCreditsError):
        submit_jobs([{}] * 10, n_bursts=2, looks="20x4", confirm=True, hyp3=FakeHyP3(5))


def test_submit_chunks_and_writes_manifest(tmp_path):
    hyp3 = FakeHyP3(1000)
    manifest = tmp_path / "m" / "manifest.json"
    res = submit_jobs(
        [{}] * 250, n_bursts=2, looks="20x4", confirm=True, hyp3=hyp3, manifest=manifest
    )
    assert hyp3.calls == [100, 100, 50]
    assert res.submitted == 250 and res.credits_needed == 250
    assert json.loads(manifest.read_text())["job_ids"][-1] == "job-249"


def test_unzip_rejects_path_traversal(tmp_path):
    bad = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../outside.txt", "x")
    with pytest.raises(ValueError, match="Unsafe path"):
        unzip_product(bad, tmp_path / "out")


def test_unzip_extracts_product(tmp_path):
    good = tmp_path / "S1_027_IW_20160101_20160113_VV_INT80_ABCD.zip"
    with zipfile.ZipFile(good, "w") as zf:
        zf.writestr("S1_027_IW_20160101_20160113_VV_INT80_ABCD/x_unw_phase.tif", "data")
    out = unzip_product(good, tmp_path / "out")
    assert (out / "x_unw_phase.tif").exists()
