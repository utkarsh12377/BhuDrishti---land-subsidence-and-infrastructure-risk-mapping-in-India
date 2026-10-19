"""Small-baseline (SBAS) time-series inversion and velocity fitting.

This is a compact, independent implementation of what MintPy's ``ifgram_inversion`` does in its
simplest (unweighted) form. We use it to:

* build the classical baseline on simulated stacks, where running MintPy is overkill, and
* cross-check MintPy's output on real data.

Model: interferogram ``k`` between dates ``a_k < b_k`` measures ``d[b_k] - d[a_k]``, with
``d[0] = 0`` (the first date is the reference date). Stacking all interferograms gives
``ifg = A @ d`` which is solved by least squares for every pixel.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np

from bhudrishti.insar.phase import DAYS_PER_YEAR


def design_matrix(dates: Sequence[date], pairs: Sequence[tuple[date, date]]) -> np.ndarray:
    """Rows = interferograms, columns = dates[1:] (first date fixed to zero)."""
    index = {d: i for i, d in enumerate(dates)}
    A = np.zeros((len(pairs), len(dates) - 1))
    for k, (a, b) in enumerate(pairs):
        ia, ib = index[a], index[b]
        if ib <= ia:
            raise ValueError(f"Pair {a}/{b} is not in time order")
        if ia > 0:
            A[k, ia - 1] = -1.0
        A[k, ib - 1] = 1.0
    return A


@dataclass
class InversionResult:
    timeseries: np.ndarray  # (n_dates, rows, cols), first date = 0
    temporal_coherence: np.ndarray  # (rows, cols), 0-1, NaN where not solvable
    residual_rms: np.ndarray  # (rows, cols), same units as the input


def invert_network(
    ifgs: np.ndarray,
    dates: Sequence[date],
    pairs: Sequence[tuple[date, date]],
    wavelength_m: float | None = None,
) -> InversionResult:
    """Invert a stack of unwrapped interferograms (n_ifg, rows, cols) into a displacement series.

    Input values can be phase or displacement; the output uses the same unit. If
    ``wavelength_m`` is given the input is taken to be LOS displacement in metres and temporal
    coherence is computed on the equivalent phase; otherwise the input is treated as phase.
    Pixels whose available interferograms do not connect all dates are returned as NaN.
    """
    ifgs = np.asarray(ifgs, dtype=float)
    n_ifg, rows, cols = ifgs.shape
    if n_ifg != len(pairs):
        raise ValueError("ifgs and pairs must have the same length")
    A = design_matrix(dates, pairs)
    n_unknown = A.shape[1]

    Y = ifgs.reshape(n_ifg, -1)
    nan_pattern = np.isnan(Y)
    ts = np.full((n_unknown, Y.shape[1]), np.nan)
    residual = np.full(Y.shape, np.nan)

    # Group pixels with the same set of missing interferograms and solve each group in one go.
    patterns, inverse = np.unique(nan_pattern.T, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    for p_idx, pattern in enumerate(patterns):
        cols_idx = np.where(inverse == p_idx)[0]
        use = ~pattern
        A_sub = A[use]
        if use.sum() < n_unknown or np.linalg.matrix_rank(A_sub) < n_unknown:
            continue
        sol, *_ = np.linalg.lstsq(A_sub, Y[use][:, cols_idx], rcond=None)
        ts[:, cols_idx] = sol
        residual[np.ix_(use, cols_idx)] = Y[use][:, cols_idx] - A_sub @ sol

    to_phase = 4 * np.pi / wavelength_m if wavelength_m else 1.0
    with warnings.catch_warnings():  # unsolved pixels are all-NaN; handled below
        warnings.simplefilter("ignore", RuntimeWarning)
        tcoh = np.abs(np.nanmean(np.exp(1j * residual * to_phase), axis=0))
        rms = np.sqrt(np.nanmean(residual**2, axis=0))
    solved = np.isfinite(ts).all(axis=0)
    tcoh[~solved] = np.nan
    rms[~solved] = np.nan

    full = np.vstack([np.zeros((1, ts.shape[1])), ts])
    return InversionResult(
        timeseries=full.reshape(len(dates), rows, cols),
        temporal_coherence=tcoh.reshape(rows, cols),
        residual_rms=rms.reshape(rows, cols),
    )


def decimal_years(dates: Sequence[date]) -> np.ndarray:
    d0 = dates[0]
    return np.array([(d - d0).days / DAYS_PER_YEAR for d in dates])


@dataclass
class VelocityFit:
    velocity: np.ndarray  # per year, same unit as the time series
    velocity_std: np.ndarray  # formal 1-sigma from the fit residuals
    seasonal_amplitude: np.ndarray | None


def fit_velocity(
    timeseries: np.ndarray, dates: Sequence[date], seasonal: bool = True
) -> VelocityFit:
    """Least-squares straight line (plus optional annual sine/cosine) through each pixel's series."""
    ts = np.asarray(timeseries, dtype=float)
    n, rows, cols = ts.shape
    t = decimal_years(dates)
    cols_G = [t, np.ones_like(t)]
    if seasonal:
        cols_G += [np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)]
    G = np.stack(cols_G, axis=1)
    if n <= G.shape[1]:
        raise ValueError("Not enough dates to fit the model")

    Y = ts.reshape(n, -1)
    ok = np.isfinite(Y).all(axis=0)
    params = np.full((G.shape[1], Y.shape[1]), np.nan)
    std = np.full(Y.shape[1], np.nan)
    if ok.any():
        sol, *_ = np.linalg.lstsq(G, Y[:, ok], rcond=None)
        params[:, ok] = sol
        resid = Y[:, ok] - G @ sol
        dof = n - G.shape[1]
        sigma2 = (resid**2).sum(axis=0) / dof
        cov_tt = np.linalg.inv(G.T @ G)[0, 0]
        std[ok] = np.sqrt(sigma2 * cov_tt)

    amp = np.hypot(params[2], params[3]).reshape(rows, cols) if seasonal else None
    return VelocityFit(
        velocity=params[0].reshape(rows, cols),
        velocity_std=std.reshape(rows, cols),
        seasonal_amplitude=amp,
    )
