"""Training loop for the velocity U-Net.

Typical use::

    # 1. pre-train on simulated Sentinel-1 stacks
    python -m bhudrishti.ml.train --sensor sentinel1 --out runs/s1
    # 2. adapt to NISAR: fine-tune on simulated L-band stacks starting from the S1 weights
    python -m bhudrishti.ml.train --sensor nisar --init runs/s1/best.pt --out runs/nisar --lr 3e-4

The first ``warmup_epochs`` use plain MSE so the mean is sensible before the variance head is
trained with the Gaussian NLL (training the variance too early can make it explode).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader

from bhudrishti.ml.dataset import (
    SampleDataset,
    SimulatedDataset,
    precompute_samples,
    seeds_for,
)
from bhudrishti.ml.features import n_channels
from bhudrishti.ml.losses import masked_gaussian_nll, masked_mse
from bhudrishti.ml.unet import UNet
from bhudrishti.sim.scene import NISAR, SENTINEL1, SceneConfig, nisar_config


@dataclass
class TrainConfig:
    sensor: str = "sentinel1"  # sentinel1 | nisar | mixed
    out: str = "runs/s1"
    grid: int = 64
    n_slots: int = 16
    n_train: int = 2000
    n_val: int = 200
    seed_offset: int = 0
    batch_size: int = 16
    epochs: int = 10
    warmup_epochs: int = 1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    base: int = 32
    depth: int = 3
    dropout: float = 0.1
    init: str | None = None
    num_workers: int = 0
    device: str = "auto"
    cache: int = 0  # 1 = precompute all scenes once (faster epochs, more memory)
    processes: int = 1  # worker processes for precomputing
    min_dates: int = 5  # shortest record seen in training (5 dates = ~2 months)
    fresh: int = (
        0  # 1 = new training scenes every epoch (generated on the fly; nothing to memorise)
    )


def scene_config(sensor: str, grid: int, n_slots: int, min_dates: int = 5) -> SceneConfig:
    """Record length varies per scene between ``min_dates`` and the slot count."""
    if sensor == "sentinel1":
        return SceneConfig(
            sensor=SENTINEL1, grid=(grid, grid), n_dates=n_slots, n_dates_range=(min_dates, n_slots)
        )
    if sensor == "nisar":
        top = min(n_slots, 15)
        return nisar_config(
            grid=(grid, grid), n_dates=top, n_dates_range=(min(min_dates, top), top)
        )
    raise ValueError(f"Unknown sensor {sensor!r}")


def build_datasets(cfg: TrainConfig, epoch: int = 0):
    """Training and validation sets. With ``cfg.fresh`` the training seeds move on by
    ``n_train`` every epoch (validation seeds never change)."""
    sensors = ["sentinel1", "nisar"] if cfg.sensor == "mixed" else [cfg.sensor]
    train, val = [], []
    for k, sensor in enumerate(sensors):
        sc = scene_config(sensor, cfg.grid, cfg.n_slots, cfg.min_dates)
        off = cfg.seed_offset + k * 500_000
        if cfg.fresh:
            train_off = off + epoch * cfg.n_train
            train.append(
                SimulatedDataset(seeds_for("train", cfg.n_train, train_off), sc, cfg.n_slots, True)
            )
            val.append(SimulatedDataset(seeds_for("val", cfg.n_val, off), sc, cfg.n_slots))
            continue
        if cfg.cache:
            tr = precompute_samples(
                sc, seeds_for("train", cfg.n_train, off), cfg.n_slots, cfg.processes
            )
            va = precompute_samples(
                sc, seeds_for("val", cfg.n_val, off), cfg.n_slots, cfg.processes
            )
            train.append(SampleDataset(tr, augment=True, seed=off))
            val.append(SampleDataset(va))
            continue
        train.append(
            SimulatedDataset(seeds_for("train", cfg.n_train, off), sc, cfg.n_slots, augment=True)
        )
        val.append(SimulatedDataset(seeds_for("val", cfg.n_val, off), sc, cfg.n_slots))
    return ConcatDataset(train), ConcatDataset(val)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def build_model(cfg: TrainConfig) -> UNet:
    return UNet(n_channels(cfg.n_slots), base=cfg.base, depth=cfg.depth, dropout=cfg.dropout)


def load_checkpoint(path: str | Path, map_location="cpu") -> tuple[UNet, dict]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    cfg = TrainConfig(**ckpt["config"])
    model = build_model(cfg)
    model.load_state_dict(ckpt["model"])
    return model, ckpt


@torch.no_grad()
def validate(model: UNet, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    se, n, nll_sum = 0.0, 0.0, 0.0
    for batch in loader:
        x, y, v = (batch[k].to(device) for k in ("x", "y", "valid"))
        mean, log_var = model(x)
        m = v.float()
        se += float((((mean - y) ** 2) * m).sum())
        nll_sum += float(masked_gaussian_nll(mean, log_var, y, v)) * float(m.sum())
        n += float(m.sum())
    return {"rmse": (se / max(n, 1)) ** 0.5, "nll": nll_sum / max(n, 1)}


def train(cfg: TrainConfig, log=print) -> dict:
    torch.manual_seed(cfg.seed_offset)
    device = pick_device(cfg.device)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)

    if cfg.init:
        model, _ = load_checkpoint(cfg.init)
    else:
        model = build_model(cfg)
    model.to(device)

    train_ds, val_ds = build_datasets(cfg)
    train_dl = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        persistent_workers=cfg.num_workers > 0,
    )
    val_dl = DataLoader(val_ds, batch_size=cfg.batch_size, num_workers=cfg.num_workers)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(cfg.epochs * len(train_dl), 1)
    )

    history, best = [], float("inf")
    for epoch in range(cfg.epochs):
        if cfg.fresh and epoch > 0:
            train_ds, _ = build_datasets(cfg, epoch)
            train_dl = DataLoader(
                train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers
            )
        model.train()
        t0, running = time.time(), 0.0
        for batch in train_dl:
            x, y, v = (batch[k].to(device) for k in ("x", "y", "valid"))
            mean, log_var = model(x)
            if epoch < cfg.warmup_epochs and not cfg.init:
                loss = masked_mse(mean, y, v)
            else:
                loss = masked_gaussian_nll(mean, log_var, y, v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += float(loss.detach())
        val = validate(model, val_dl, device)
        row = {
            "epoch": epoch + 1,
            "train_loss": running / max(len(train_dl), 1),
            **val,
            "seconds": round(time.time() - t0, 1),
        }
        history.append(row)
        log(json.dumps(row))
        score = val["nll"] if epoch >= cfg.warmup_epochs or cfg.init else val["rmse"] + 1e6
        if score < best:
            best = score
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": asdict(cfg),
                    "epoch": epoch + 1,
                    "val": val,
                    "trained_on": "SIMULATED data only",
                },
                out / "best.pt",
            )
    torch.save(
        {
            "model": model.state_dict(),
            "config": asdict(cfg),
            "epoch": cfg.epochs,
            "val": history[-1] if history else {},
            "trained_on": "SIMULATED data only",
        },
        out / "last.pt",
    )
    (out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    return {"history": history, "best": best}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name, value in asdict(TrainConfig()).items():
        kind = type(value) if value is not None else str
        p.add_argument(f"--{name.replace('_', '-')}", type=kind, default=value)
    args = p.parse_args(argv)
    train(TrainConfig(**vars(args)))


if __name__ == "__main__":  # pragma: no cover
    main()

__all__ = ["NISAR", "SENTINEL1", "TrainConfig", "train", "load_checkpoint", "build_model"]
