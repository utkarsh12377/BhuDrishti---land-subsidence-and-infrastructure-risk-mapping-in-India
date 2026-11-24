"""Metrics for velocity maps, used identically for the model and the baseline.

All metrics are computed on valid (coherent) pixels only. Reported per method:

* ``rmse``, ``mae``, ``bias`` (cm/yr) over all valid pixels;
* ``rmse_deforming``: only where the true rate is faster than ``deform_threshold`` (the pixels
  that matter for risk) and ``rmse_stable`` elsewhere (false alarms);
* detection precision / recall / F1 for "sinking faster than the threshold";
* ``coverage_95``: fraction of pixels whose true value lies inside mean +/- 1.96 sigma. A
  well-calibrated method gives about 0.95; much lower means over-confident.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class Metrics:
    n_pixels: int
    rmse: float
    mae: float
    bias: float
    rmse_deforming: float
    rmse_stable: float
    precision: float
    recall: float
    f1: float
    coverage_95: float

    def as_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def _safe(num: float, den: float) -> float:
    return float(num / den) if den else float("nan")


def compute_metrics(
    pred: np.ndarray,
    truth: np.ndarray,
    valid: np.ndarray,
    sigma: np.ndarray | None = None,
    deform_threshold: float = -1.0,
) -> Metrics:
    pred, truth = np.asarray(pred, float), np.asarray(truth, float)
    v = np.asarray(valid, bool) & np.isfinite(pred) & np.isfinite(truth)
    err = (pred - truth)[v]
    t = truth[v]
    p = pred[v]
    deforming = t < deform_threshold
    detected = p < deform_threshold
    tp = int((deforming & detected).sum())
    precision = _safe(tp, detected.sum())
    recall = _safe(tp, deforming.sum())
    f1 = _safe(2 * precision * recall, precision + recall) if tp else 0.0
    if sigma is not None:
        s = np.asarray(sigma, float)[v]
        coverage = float(np.mean(np.abs(err) <= 1.96 * s)) if err.size else float("nan")
    else:
        coverage = float("nan")
    rms = lambda e: float(np.sqrt(np.mean(e**2))) if e.size else float("nan")  # noqa: E731
    return Metrics(
        n_pixels=int(v.sum()),
        rmse=rms(err),
        mae=float(np.mean(np.abs(err))) if err.size else float("nan"),
        bias=float(np.mean(err)) if err.size else float("nan"),
        rmse_deforming=rms(err[deforming]),
        rmse_stable=rms(err[~deforming]),
        precision=precision,
        recall=recall,
        f1=f1,
        coverage_95=coverage,
    )


def pool_metrics(
    per_scene: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]],
    deform_threshold: float = -1.0,
) -> Metrics:
    """Concatenate many scenes' valid pixels and compute one set of metrics."""
    preds, truths, valids, sigmas = [], [], [], []
    for pred, truth, valid, sigma in per_scene:
        preds.append(np.ravel(pred))
        truths.append(np.ravel(truth))
        valids.append(np.ravel(valid))
        sigmas.append(np.ravel(sigma) if sigma is not None else np.full(np.size(pred), np.nan))
    sigma_all = np.concatenate(sigmas)
    return compute_metrics(
        np.concatenate(preds),
        np.concatenate(truths),
        np.concatenate(valids),
        None if np.isnan(sigma_all).all() else sigma_all,
        deform_threshold,
    )
