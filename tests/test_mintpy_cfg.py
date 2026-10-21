import pytest

from bhudrishti.insar.mintpy_cfg import MintPyOptions, hyp3_config_text, parse_config, write_config


def test_hyp3_config_uses_clipped_layers_and_reference():
    opts = MintPyOptions(reference_lalo=(28.58, 77.01), subset_lalo=(28.44, 28.62, 76.98, 77.18))
    cfg = parse_config(hyp3_config_text("/data/hyp3/kapashera", opts))
    assert cfg["mintpy.load.processor"] == "hyp3"
    assert cfg["mintpy.load.unwFile"] == "/data/hyp3/kapashera/*/*_unw_phase_clipped.tif"
    assert cfg["mintpy.load.incAngleFile"].endswith("_lv_theta_clipped.tif")
    assert cfg["mintpy.load.azAngleFile"].endswith("_lv_phi_clipped.tif")
    assert cfg["mintpy.reference.lalo"] == "28.580000,77.010000"
    assert cfg["mintpy.subset.lalo"] == "28.44:28.62,76.98:77.18"
    assert cfg["mintpy.troposphericDelay.method"] == "height_correlation"
    assert "mintpy.load.connCompFile" not in cfg


def test_tropo_options():
    cfg = parse_config(hyp3_config_text("d", MintPyOptions(tropo_method="pyaps", weather_dir="w")))
    assert cfg["mintpy.troposphericDelay.weatherModel"] == "ERA5"
    assert cfg["mintpy.troposphericDelay.weatherDir"] == "w"
    cfg = parse_config(hyp3_config_text("d", MintPyOptions(tropo_method="gacos", gacos_dir="g")))
    assert cfg["mintpy.troposphericDelay.gacosDir"] == "g"


@pytest.mark.parametrize(
    "bad",
    [
        MintPyOptions(tropo_method="magic"),
        MintPyOptions(tropo_method="gacos"),
        MintPyOptions(deramp="cubic"),
        MintPyOptions(min_temporal_coherence=1.5),
    ],
)
def test_invalid_options(bad):
    with pytest.raises(ValueError):
        hyp3_config_text("d", bad)


def test_write_and_parse_round_trip(tmp_path):
    path = write_config(tmp_path / "work" / "kap.cfg", hyp3_config_text("d"))
    assert parse_config(path.read_text())["mintpy.deramp"] == "no"
