import json

import numpy as np
import torch

from bhudrishti.ml.infer import predict_patch, predict_scene
from bhudrishti.ml.train import TrainConfig, load_checkpoint, main, train
from bhudrishti.ml.unet import UNet


def _tiny(tmp_path, **kw):
    return TrainConfig(
        out=str(tmp_path / "run"),
        grid=32,
        n_slots=8,
        n_train=8,
        n_val=4,
        batch_size=4,
        epochs=2,
        base=8,
        depth=2,
        **kw,
    )


def test_training_runs_and_saves_checkpoint(tmp_path):
    result = train(_tiny(tmp_path), log=lambda s: None)
    assert len(result["history"]) == 2
    run = tmp_path / "run"
    assert (run / "best.pt").exists() and (run / "last.pt").exists()
    hist = json.loads((run / "history.json").read_text())
    assert np.isfinite(hist[-1]["rmse"])
    model, ckpt = load_checkpoint(run / "best.pt")
    assert ckpt["trained_on"] == "SIMULATED data only"
    assert isinstance(model, UNet)


def test_fine_tune_from_checkpoint_on_nisar(tmp_path):
    train(_tiny(tmp_path), log=lambda s: None)
    cfg = _tiny(tmp_path, sensor="nisar", init=str(tmp_path / "run" / "best.pt"))
    cfg.out = str(tmp_path / "ft")
    result = train(cfg, log=lambda s: None)
    assert len(result["history"]) == 2


def test_cli_entry(tmp_path):
    main(
        [
            "--out",
            str(tmp_path / "cli"),
            "--grid",
            "32",
            "--n-slots",
            "8",
            "--n-train",
            "4",
            "--n-val",
            "2",
            "--batch-size",
            "2",
            "--epochs",
            "1",
            "--base",
            "8",
            "--depth",
            "2",
        ]
    )
    assert (tmp_path / "cli" / "last.pt").exists()


def test_predict_patch_and_scene_uncertainty():
    torch.manual_seed(0)
    model = UNet(in_channels=6, base=8, depth=2, dropout=0.3)
    x = np.random.default_rng(0).normal(size=(6, 32, 32)).astype(np.float32)
    det = predict_patch(model, x, mc_samples=1)
    assert (det.epistemic_std == 0).all() and det.mean.shape == (32, 32)
    mc = predict_patch(model, x, mc_samples=5)
    assert (mc.epistemic_std > 0).any()
    assert (mc.total_std >= mc.aleatoric_std).all()
    big = np.random.default_rng(1).normal(size=(6, 50, 70)).astype(np.float32)
    scene = predict_scene(model, big, patch=32, overlap=8, mc_samples=1)
    assert scene.mean.shape == (50, 70) and np.isfinite(scene.mean).all()


def test_cached_training(tmp_path):
    cfg = _tiny(tmp_path, cache=1)
    result = train(cfg, log=lambda s: None)
    assert len(result["history"]) == 2
