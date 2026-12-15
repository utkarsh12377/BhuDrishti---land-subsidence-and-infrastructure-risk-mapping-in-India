import pytest

from bhudrishti.cli import build_parser


@pytest.mark.parametrize(
    "argv",
    [
        ["check-auth"],
        ["search", "kapashera", "--bursts"],
        ["nisar-search", "kurukshetra", "--segment", "1"],
        ["nisar-run", "kapashera", "--checkpoint", "x.pt", "--mc-samples", "4"],
        ["osm", "kapashera"],
        ["risk", "kapashera", "--mintpy", "-d", "ascending", "-p", "27"],
        ["risk", "kapashera", "--nisar", "v.nc", "--method", "baseline"],
        ["web-export"],
        ["context", "kapashera", "--start", "2020-01-01", "--yes"],
        ["wells", "kurukshetra", "wells.csv"],
    ],
)
def test_every_command_parses(argv):
    args = build_parser().parse_args(argv)
    assert callable(args.func)


def test_risk_without_source_is_refused(capsys):
    from bhudrishti.cli import _cmd_risk

    args = build_parser().parse_args(["risk", "kapashera"])
    assert _cmd_risk(args) == 1
    assert "--mintpy" in capsys.readouterr().out
