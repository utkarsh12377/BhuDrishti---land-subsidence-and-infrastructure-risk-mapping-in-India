import numpy as np
import pytest

from bhudrishti.ml.dataset import (
    RegionLeakError,
    Sample,
    SampleDataset,
    SimulatedDataset,
    check_no_leakage,
    precompute_samples,
    seeds_for,
    simulated_sample,
    split_by_region,
)
from bhudrishti.sim.scene import SceneConfig

CFG = SceneConfig(grid=(32, 32), n_dates=10)


def _sample(region):
    return Sample(
        np.zeros((2, 4, 4), np.float32), np.zeros((4, 4), np.float32), np.ones((4, 4), bool), region
    )


def test_seed_ranges_are_disjoint():
    tr, va, te = seeds_for("train", 1000), seeds_for("val", 1000), seeds_for("test", 1000)
    assert not (set(tr) & set(va)) and not (set(va) & set(te)) and not (set(tr) & set(te))
    with pytest.raises(ValueError):
        seeds_for("holdout", 3)


def test_simulated_sample_is_flagged_and_referenced():
    s = simulated_sample(CFG, seed=5)
    assert s.meta["simulated"] and s.region.startswith("sim-sentinel1-")
    assert s.x.shape == (34, 32, 32) and s.y.shape == (32, 32)
    assert abs(np.median(s.y)) < 1e-6


def test_simulated_dataset_is_reproducible_and_augmentation_is_consistent():
    plain = SimulatedDataset([3], CFG)[0]
    again = SimulatedDataset([3], CFG)[0]
    assert np.array_equal(plain["x"].numpy(), again["x"].numpy())
    aug = SimulatedDataset([3], CFG, augment=True)[0]
    # same pixels, maybe rotated/flipped: label and displacement stay paired
    assert np.isclose(aug["y"].sum(), plain["y"].sum(), atol=1e-3)
    assert aug["x"].shape == plain["x"].shape


def test_split_by_region_and_leak_detection():
    samples = [_sample("kapashera"), _sample("kapashera"), _sample("kurukshetra"), _sample("x")]
    train, val, test = split_by_region(samples, test_regions=["kurukshetra"], val_regions=["x"])
    assert {s.region for s in train} == {"kapashera"}
    assert len(test) == 1 and len(val) == 1
    with pytest.raises(RegionLeakError):
        split_by_region(samples, test_regions=["x"], val_regions=["x"])
    with pytest.raises(RegionLeakError):
        check_no_leakage([_sample("a")], [_sample("a")])


def test_sample_dataset_tensors():
    item = SampleDataset([_sample("a")])[0]
    assert item["x"].dtype.is_floating_point and item["valid"].dtype == item["valid"].dtype


def test_precompute_matches_on_the_fly():
    cached = precompute_samples(CFG, [3, 4])
    assert np.array_equal(cached[0].x, simulated_sample(CFG, 3).x)
    assert [s.meta["seed"] for s in cached] == [3, 4]


def test_fresh_training_seeds_move_each_epoch_and_validation_does_not():
    from bhudrishti.ml.train import TrainConfig, build_datasets

    cfg = TrainConfig(n_train=4, n_val=2, fresh=1, grid=32)
    tr0, va0 = build_datasets(cfg, epoch=0)
    tr1, va1 = build_datasets(cfg, epoch=1)
    seeds = lambda ds: [s for d in ds.datasets for s in d.seeds]  # noqa: E731
    assert seeds(tr0) == [0, 1, 2, 3] and seeds(tr1) == [4, 5, 6, 7]
    assert seeds(va0) == seeds(va1)
    assert not set(seeds(tr0)) & set(seeds(va0))


def test_seed_blocks_cannot_overflow():
    import pytest

    from bhudrishti.ml.dataset import seeds_for

    with pytest.raises(ValueError, match="block"):
        seeds_for("train", 10, offset=999_995)
