from datetime import date, timedelta

import pytest

from bhudrishti.cli import build_parser, main
from bhudrishti.config import get_region
from bhudrishti.pipeline.s1 import load_plan, make_plan, save_plan, track_tag

# Fake burst search results (synthetic) for two contiguous IW2 bursts over 30 dates.


def _fake_search(**kwargs):
    out = []
    d0 = date(2016, 1, 1)
    for i in range(30):
        d = d0 + timedelta(days=12 * i)
        for num in ("056011", "056012"):
            out.append(
                {
                    "sceneName": f"S1_{num}_IW2_{d:%Y%m%d}T125452_VV_ABCD-BURST",
                    "startTime": f"{d.isoformat()}T12:54:52Z",
                    "platform": "Sentinel-1A",
                    "flightDirection": "ASCENDING",
                    "pathNumber": 27,
                    "polarization": "VV",
                    "bytes": 1,
                    "burst": {"fullBurstID": f"027_{num}_IW2"},
                }
            )
    return out


def test_track_tag():
    assert track_tag("ascending", 27) == "A027"
    assert track_tag("DESCENDING", 136) == "D136"


def test_plan_round_trip(tmp_path):
    region = get_region("kapashera")
    stack, net, budget = make_plan(region, "ascending", 27, search=_fake_search)
    assert len(stack.dates) == 30 and len(stack.burst_ids) == 2
    assert budget.credits_per_job == 1 and budget.total_credits == net.n_pairs
    file = save_plan(tmp_path / "plan.json", region, stack, net, budget)
    key, stack2, net2, budget2 = load_plan(file)
    assert key == "kapashera"
    assert stack2.granules == stack.granules
    assert net2.pairs == net.pairs
    assert budget2["total_credits"] == budget.total_credits


def test_cli_parser_requires_track():
    parser = build_parser()
    args = parser.parse_args(["plan", "kapashera", "-d", "ascending", "-p", "27"])
    assert args.neighbours == 3 and args.looks == "20x4"
    with pytest.raises(SystemExit):
        parser.parse_args(["plan", "kapashera"])


def test_check_auth_reports_missing_netrc(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NETRC", str(tmp_path / "nope"))
    assert main(["check-auth"]) == 1
    assert "No .netrc" in capsys.readouterr().out


def test_submit_pilot_options():
    args = build_parser().parse_args(["submit", "plan.json", "--limit", "10"])
    assert args.skip == 0 and args.limit == 10 and not args.yes
