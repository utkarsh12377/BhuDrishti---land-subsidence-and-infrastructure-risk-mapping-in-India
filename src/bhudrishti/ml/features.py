"""Turn an interferogram stack (simulated or real) into fixed-size model input.

Input layout (channels, H, W), with ``T`` = ``n_slots`` (default 16):

* ``T`` displacement channels, in cm, one per 12-day slot since the first date, from an SBAS
  inversion of the interferograms (no atmospheric correction: removing it is the model's job);
* ``T`` mask channels: 1 where that slot has an acquisition, 0 where it is empty;
* mean coherence (0-1);
* height anomaly, in units of 100 m (so stratified delay can be recognised).

Both Sentinel-1 and NISAR revisit every 12 days, so the slot grid fits both. Dates are snapped to
the nearest slot; if two dates share a slot the first is kept. Each displacement map is referenced
to its spatial median, which assumes most of the patch is stable ground.

The target is the long-term LOS velocity in cm/yr.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np

from bhudrishti.insar.sbas import invert_network

SLOT_DAYS = 12
DEFAULT_SLOTS = 16


def n_channels(n_slots: int = DEFAULT_SLOTS) -> int:
    return 2 * n_slots + 2


@dataclass
class ModelInput:
    x: np.ndarray  # (C, H, W) float32
    valid: np.ndarray  # (H, W) bool, pixels usable for loss/metrics
    slots_used: int


def slot_index(dates: Sequence[date], slot_days: int = SLOT_DAYS) -> np.ndarray:
    d0 = dates[0]
    return np.array([int(round((d - d0).days / slot_days)) for d in dates])


def timeseries_to_input(
    timeseries_m: np.ndarray,
    dates: Sequence[date],
    mean_coherence: np.ndarray,
    dem: np.ndarray,
    n_slots: int = DEFAULT_SLOTS,
    min_coherence: float = 0.3,
) -> ModelInput:
    """Displacement series (T, H, W) in metres -> model input."""
    ts = np.asarray(timeseries_m, dtype=float)
    if ts.shape[0] != len(dates):
        raise ValueError("timeseries and dates differ in length")
    grid = ts.shape[1:]
    slots = slot_index(dates)
    disp = np.zeros((n_slots, *grid), np.float32)
    mask = np.zeros((n_slots, *grid), np.float32)
    used = set()
    for i, s in enumerate(slots):
        if s >= n_slots or s in used:
            continue
        frame = ts[i] - np.nanmedian(ts[i])
        disp[s] = np.nan_to_num(frame * 100.0, nan=0.0)  # cm
        mask[s] = np.isfinite(frame).astype(np.float32)
        used.add(s)
    coh = np.nan_to_num(np.asarray(mean_coherence, dtype=np.float32), nan=0.0)
    h = (np.asarray(dem, dtype=np.float32) - np.nanmean(dem)) / 100.0
    x = np.concatenate([disp, mask, coh[None], np.nan_to_num(h)[None]]).astype(np.float32)
    valid = (coh >= min_coherence) & np.isfinite(ts).all(axis=0)
    return ModelInput(x=x, valid=valid, slots_used=len(used))


def stack_to_input(
    ifgs_m: np.ndarray,
    coherence: np.ndarray,
    dates: Sequence[date],
    pairs: Sequence[tuple[date, date]],
    dem: np.ndarray,
    n_slots: int = DEFAULT_SLOTS,
    min_coherence: float = 0.3,
) -> ModelInput:
    """Unwrapped interferograms (P, H, W) in metres -> SBAS inversion -> model input."""
    res = invert_network(ifgs_m, dates, pairs)
    return timeseries_to_input(
        res.timeseries, dates, np.nanmean(coherence, axis=0), dem, n_slots, min_coherence
    )
