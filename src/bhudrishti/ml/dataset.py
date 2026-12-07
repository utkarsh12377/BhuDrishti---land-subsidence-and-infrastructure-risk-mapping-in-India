"""Datasets and train/validation/test splits **by region, never by random pixel**.

Neighbouring pixels share atmosphere and deformation, so a random pixel split would let the
model see the test answer through its neighbours and would overstate accuracy. Here:

* each simulated scene is its own "region", and train/val/test use disjoint seed ranges;
* real patches carry the region key they came from, and ``split_by_region`` refuses to put one
  region in two splits.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from multiprocessing import get_context

import numpy as np
import torch
from torch.utils.data import Dataset

from bhudrishti.ml.features import DEFAULT_SLOTS, stack_to_input
from bhudrishti.sim.scene import SceneConfig, simulate_stack


@dataclass
class Sample:
    x: np.ndarray  # (C, H, W)
    y: np.ndarray  # (H, W) LOS velocity, cm/yr
    valid: np.ndarray  # (H, W) bool
    region: str
    meta: dict = field(default_factory=dict)


def simulated_sample(cfg: SceneConfig, seed: int, n_slots: int = DEFAULT_SLOTS) -> Sample:
    s = simulate_stack(cfg, seed=seed)
    inp = stack_to_input(s.ifgs, s.coherence, s.dates, s.pairs, s.dem, n_slots=n_slots)
    y = (s.true_los_velocity - np.median(s.true_los_velocity)) * 100.0  # cm/yr, median-referenced
    return Sample(
        x=inp.x,
        y=y.astype(np.float32),
        valid=inp.valid,
        region=f"sim-{s.sensor}-{seed}",
        meta={"simulated": True, "seed": seed, "sensor": s.sensor, "n_bowls": len(s.bowls)},
    )


SEED_BLOCKS = {"train": 0, "val": 1_000_000, "test": 2_000_000}


def seeds_for(split: str, n: int, offset: int = 0) -> range:
    """Disjoint seed ranges per split, so no simulated scene appears in two splits."""
    if split not in SEED_BLOCKS:
        raise ValueError(f"split must be one of {sorted(SEED_BLOCKS)}")
    if n > 1_000_000:
        raise ValueError("at most 1,000,000 scenes per split")
    if offset < 0 or offset + n > 1_000_000:
        raise ValueError("offset + n must stay inside the split's block of 1,000,000 seeds")
    start = SEED_BLOCKS[split] + offset
    return range(start, start + n)


def _augment(x: np.ndarray, y: np.ndarray, v: np.ndarray, rng: np.random.Generator):
    k = int(rng.integers(0, 4))
    x, y, v = (np.rot90(a, k, axes=(-2, -1)) for a in (x, y, v))
    if rng.random() < 0.5:
        x, y, v = (a[..., ::-1] for a in (x, y, v))
    return np.ascontiguousarray(x), np.ascontiguousarray(y), np.ascontiguousarray(v)


def _to_tensors(s: Sample, augment: bool, rng: np.random.Generator) -> dict:
    x, y, v = (s.x, s.y, s.valid)
    if augment:
        x, y, v = _augment(x, y, v, rng)
    return {
        "x": torch.from_numpy(np.ascontiguousarray(x)),
        "y": torch.from_numpy(np.ascontiguousarray(y)),
        "valid": torch.from_numpy(np.ascontiguousarray(v)),
    }


class SimulatedDataset(Dataset):
    """Generates scenes on the fly from fixed seeds (reproducible, no disk cache needed)."""

    def __init__(
        self,
        seeds: Sequence[int],
        cfg: SceneConfig,
        n_slots: int = DEFAULT_SLOTS,
        augment: bool = False,
    ) -> None:
        self.seeds = list(seeds)
        self.cfg = cfg
        self.n_slots = n_slots
        self.augment = augment

    def __len__(self) -> int:
        return len(self.seeds)

    def __getitem__(self, i: int) -> dict:
        seed = self.seeds[i]
        sample = simulated_sample(self.cfg, seed, self.n_slots)
        rng = np.random.default_rng(seed + 7)
        return _to_tensors(sample, self.augment, rng)


class SampleDataset(Dataset):
    """Wraps precomputed ``Sample`` objects (e.g. real-data windows)."""

    def __init__(self, samples: Sequence[Sample], augment: bool = False, seed: int = 0) -> None:
        self.samples = list(samples)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        return _to_tensors(self.samples[i], self.augment, self.rng)


class RegionLeakError(ValueError):
    pass


def split_by_region(
    samples: Sequence[Sample], test_regions: Sequence[str], val_regions: Sequence[str] = ()
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    test_set, val_set = set(test_regions), set(val_regions)
    if test_set & val_set:
        raise RegionLeakError(f"Regions in both val and test: {sorted(test_set & val_set)}")
    train = [s for s in samples if s.region not in test_set | val_set]
    val = [s for s in samples if s.region in val_set]
    test = [s for s in samples if s.region in test_set]
    check_no_leakage(train, val, test)
    return train, val, test


def check_no_leakage(*splits: Sequence[Sample]) -> None:
    seen: dict[str, int] = {}
    for i, split in enumerate(splits):
        for region in {s.region for s in split}:
            if region in seen and seen[region] != i:
                raise RegionLeakError(f"Region {region!r} appears in more than one split")
            seen[region] = i


def precompute_samples(
    cfg: SceneConfig, seeds: Sequence[int], n_slots: int = DEFAULT_SLOTS, processes: int = 1
) -> list[Sample]:
    """Generate many simulated samples once (optionally in parallel) to reuse across epochs.

    On Windows, call this from under ``if __name__ == "__main__":`` when ``processes > 1``.
    """
    work = partial(simulated_sample, cfg, n_slots=n_slots)
    if processes <= 1:
        return [work(s) for s in seeds]
    with get_context("spawn").Pool(processes) as pool:
        return pool.map(work, list(seeds), chunksize=8)
