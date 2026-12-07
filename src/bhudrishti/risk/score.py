"""Turn stretch and hexagon metrics into a transparent screening score and a ranked list.

This is a **screening index**, not an engineering assessment: it says where to look first. Every
threshold lives in ``configs/risk.yaml`` and is printed with the results.

Score (0-1) for a stretch::

    rate_score = clip(-p10_rate / rate_full_cm, 0, 1)        # how fast the worst tenth is sinking
    grad_score = clip(gradient / gradient_full_mm, 0, 1)     # how unevenly (differential settlement)
    score      = w_rate * rate_score + w_gradient * grad_score

Uneven sinking matters for rails and roads because it bends the line; uniform sinking of a whole
district matters less. Hexagons have no "along the line" direction, so they use the spread inside
the cell (p10 vs median) in place of the gradient.

Classes: "insufficient data" when coverage or pixel count is too low (never "safe"); otherwise
High / Medium / Low by score. ``confidence`` is "low" when the worst-tenth rate is within
``snr_min`` standard deviations of zero.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from bhudrishti.config import REPO_ROOT

INSUFFICIENT = "Insufficient data"


@dataclass(frozen=True)
class RiskConfig:
    rate_full_cm: float = 5.0
    gradient_full_mm: float = 10.0
    w_rate: float = 0.6
    w_gradient: float = 0.4
    min_coverage: float = 0.3
    min_pixels: int = 3
    high: float = 0.6
    medium: float = 0.3
    snr_min: float = 2.0
    hex_spread_full_cm: float = 3.0

    @classmethod
    def load(cls, path: Path | None = None) -> RiskConfig:
        path = path or REPO_ROOT / "configs" / "risk.yaml"
        if not path.exists():
            return cls()
        return cls(**(yaml.safe_load(path.read_text(encoding="utf-8")) or {}))

    def describe(self) -> str:
        return ", ".join(f"{k}={v}" for k, v in asdict(self).items())


def _classify(score: pd.Series, enough: pd.Series, cfg: RiskConfig) -> pd.Series:
    cls = np.where(score >= cfg.high, "High", np.where(score >= cfg.medium, "Medium", "Low"))
    return pd.Series(np.where(enough, cls, INSUFFICIENT), index=score.index)


def _confidence(p10: pd.Series, std: pd.Series, cfg: RiskConfig) -> pd.Series:
    known = std.notna() & (std > 0)
    strong = p10.abs() >= cfg.snr_min * std
    return pd.Series(np.where(~known, "unknown", np.where(strong, "high", "low")), index=p10.index)


def _rank(df: pd.DataFrame) -> pd.Series:
    scored = df["risk_class"] != INSUFFICIENT
    rank = df["score"].where(scored).rank(ascending=False, method="min")
    return rank.astype("Int64")


def score_stretches(metrics: pd.DataFrame, cfg: RiskConfig | None = None) -> pd.DataFrame:
    cfg = cfg or RiskConfig()
    df = metrics.copy()
    df["rate_score"] = np.clip(-df.p10_rate / cfg.rate_full_cm, 0, 1).fillna(0.0)
    df["gradient_score"] = np.clip(df.gradient / cfg.gradient_full_mm, 0, 1).fillna(0.0)
    df["score"] = cfg.w_rate * df.rate_score + cfg.w_gradient * df.gradient_score
    enough = (df.coverage >= cfg.min_coverage) & (df.n_pixels >= cfg.min_pixels)
    df["risk_class"] = _classify(df.score, enough, cfg)
    df["confidence"] = _confidence(df.p10_rate, df.mean_std, cfg)
    df["rank"] = _rank(df)
    return df.sort_values(["rank", "stretch_id"], na_position="last")


def score_hexagons(metrics: pd.DataFrame, cfg: RiskConfig | None = None) -> pd.DataFrame:
    cfg = cfg or RiskConfig()
    df = metrics.copy()
    df["rate_score"] = np.clip(-df.p10_rate / cfg.rate_full_cm, 0, 1).fillna(0.0)
    spread = (df.median_rate - df.p10_rate).clip(lower=0)
    df["spread_score"] = np.clip(spread / cfg.hex_spread_full_cm, 0, 1).fillna(0.0)
    df["score"] = cfg.w_rate * df.rate_score + cfg.w_gradient * df.spread_score
    enough = (df.coverage >= cfg.min_coverage) & (df.n_pixels >= cfg.min_pixels)
    df["risk_class"] = _classify(df.score, enough, cfg)
    df["confidence"] = _confidence(df.p10_rate, df.mean_std, cfg)
    df["rank"] = _rank(df)
    return df.sort_values(["rank", "hex_id"], na_position="last")
