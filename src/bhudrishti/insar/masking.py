"""Quality masks. A pixel we cannot trust is set to NaN, never interpreted.

Three checks, applied together:

1. **Spatial coherence** of each interferogram (0-1). Below ``min_coherence`` the phase is noise.
2. **Fraction of interferograms** in which the pixel is coherent. A pixel that is only good in a
   few pairs (e.g. dry season only) cannot give a reliable multi-year rate.
3. **Temporal coherence** after the time-series inversion (MintPy's ``temporalCoherence``); low
   values mean the interferograms disagree with each other, often from unwrapping errors.

Water bodies and pixels outside the unwrapping's main connected component can also be removed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_MIN_COHERENCE = 0.4
DEFAULT_MIN_FRACTION = 0.7
DEFAULT_MIN_TEMPORAL_COHERENCE = 0.7  # MintPy's networkInversion.minTempCoh default


@dataclass
class MaskReport:
    total: int
    kept: int
    reasons: dict[str, int]

    @property
    def kept_fraction(self) -> float:
        return self.kept / self.total if self.total else 0.0

    def describe(self) -> str:
        parts = ", ".join(f"{k}: {v}" for k, v in self.reasons.items())
        return (
            f"kept {self.kept}/{self.total} pixels ({self.kept_fraction:.0%}); removed by {parts}"
        )


def coherent_fraction(coherence_stack: np.ndarray, min_coherence: float) -> np.ndarray:
    """Fraction of interferograms (axis 0) where each pixel is coherent; NaN counts as incoherent."""
    coh = np.asarray(coherence_stack, dtype=float)
    good = np.nan_to_num(coh, nan=0.0) >= min_coherence
    return good.mean(axis=0)


def main_component(conncomp: np.ndarray) -> np.ndarray:
    """Pixels in the largest non-zero connected component (0 = not unwrapped)."""
    labels, counts = np.unique(conncomp[conncomp > 0], return_counts=True)
    if labels.size == 0:
        return np.zeros(conncomp.shape, dtype=bool)
    return conncomp == labels[np.argmax(counts)]


def quality_mask(
    coherence_stack: np.ndarray,
    min_coherence: float = DEFAULT_MIN_COHERENCE,
    min_fraction: float = DEFAULT_MIN_FRACTION,
    temporal_coherence: np.ndarray | None = None,
    min_temporal_coherence: float = DEFAULT_MIN_TEMPORAL_COHERENCE,
    water_mask: np.ndarray | None = None,
    conncomp_stack: np.ndarray | None = None,
) -> tuple[np.ndarray, MaskReport]:
    """Combine the checks into one boolean mask (True = keep) and report why pixels were removed.

    ``water_mask`` follows the HyP3 convention: 1 = land (keep), 0 = water.
    ``conncomp_stack`` (n_ifg, rows, cols): a pixel must be in each pair's main component in at
    least ``min_fraction`` of pairs.
    """
    coh = np.asarray(coherence_stack, dtype=float)
    if coh.ndim != 3:
        raise ValueError("coherence_stack must be (n_interferograms, rows, cols)")
    shape = coh.shape[1:]
    keep = np.ones(shape, dtype=bool)
    reasons: dict[str, int] = {}

    def apply(name: str, ok: np.ndarray) -> None:
        nonlocal keep
        removed = keep & ~ok
        reasons[name] = int(removed.sum())
        keep &= ok

    if water_mask is not None:
        apply("water", np.asarray(water_mask).astype(bool))
    apply("low coherence", coherent_fraction(coh, min_coherence) >= min_fraction)
    if conncomp_stack is not None:
        in_main = np.stack([main_component(c) for c in np.asarray(conncomp_stack)])
        apply("unwrapping component", in_main.mean(axis=0) >= min_fraction)
    if temporal_coherence is not None:
        tc = np.nan_to_num(np.asarray(temporal_coherence, dtype=float), nan=0.0)
        apply("temporal coherence", tc >= min_temporal_coherence)

    return keep, MaskReport(total=int(np.prod(shape)), kept=int(keep.sum()), reasons=reasons)


def apply_mask(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return a float copy of ``values`` with masked pixels set to NaN (works on stacks too)."""
    out = np.array(values, dtype=float, copy=True)
    out[..., ~mask] = np.nan
    return out
